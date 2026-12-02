"""
Training loop with:
  • Configurable cross-entropy and focal losses
  • Mixed-precision (CUDA only via torch.amp)
  • Gradient clipping
  • ReduceLROnPlateau scheduler
  • Early stopping (val accuracy)
  • Best-checkpoint saving

Model B uses a two-phase procedure:
  Phase 1 — backbone frozen, only FC head trained at lr_head
  Phase 2 — all layers unfrozen, fine-tuned at lr_finetune
"""

import time
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Focal Loss
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017): focuses on hard examples and down-weights easy ones.
    
    For class imbalance, focal loss reduces the influence of easy negatives
    (the majority class "Mild") and focuses training on hard positives
    (minority classes "Moderate" and "Severe").
    
    Args:
        alpha: Weighting factor for each class. If 1D tensor, shape (num_classes,).
        gamma: Focusing parameter (default 2). Higher = more focus on hard examples.
        reduction: 'mean' or 'none'.
    """
    
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.register_buffer(
            "alpha",
            alpha.detach().clone() if alpha is not None else None,
        )
        self.reduction = reduction
    
    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C) raw outputs from model
            labels: (B,) class indices
        
        Returns:
            Focal loss (scalar or shape (B,) if reduction='none')
        """
        p = torch.softmax(logits, dim=1)
        alpha = self.alpha.to(logits.device) if self.alpha is not None else None
        ce = nn.functional.cross_entropy(logits, labels, weight=alpha, reduction='none')
        p_t = p.gather(1, labels.view(-1, 1)).squeeze(1)
        
        focal_weight = (1 - p_t) ** self.gamma
        focal_loss = focal_weight * ce
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'none':
            return focal_loss
        else:
            return focal_loss.sum()


def _class_balanced_weights(class_counts: torch.Tensor, beta: float) -> torch.Tensor:
    """Return normalized effective-number class weights."""
    if not 0.0 <= beta < 1.0:
        raise ValueError("class-balanced focal beta must be in [0, 1).")
    if torch.any(class_counts <= 0):
        raise ValueError("Class-balanced focal loss requires examples from every class.")

    counts = class_counts.to(dtype=torch.float32)
    if beta == 0.0:
        weights = torch.ones_like(counts)
    else:
        beta_tensor = torch.full_like(counts, beta)
        weights = (1.0 - beta) / (1.0 - torch.pow(beta_tensor, counts))
    return weights / weights.mean()


def build_criterion(
    loss_config: dict,
    class_weights: torch.Tensor,
    class_counts: torch.Tensor,
) -> nn.Module:
    """Create the configured classification loss."""
    loss_type = loss_config.get("type", "focal")

    if loss_type == "weighted_cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights)
    if loss_type == "focal":
        alpha_mode = loss_config.get("alpha", "none")
        if alpha_mode == "inverse_frequency":
            alpha = class_weights
        elif alpha_mode == "none":
            alpha = None
        else:
            raise ValueError(f"Unsupported focal alpha mode: {alpha_mode!r}")
        return FocalLoss(alpha=alpha, gamma=loss_config.get("gamma", 2.0))
    if loss_type == "class_balanced_focal":
        alpha = _class_balanced_weights(
            class_counts, loss_config.get("beta", 0.999)
        )
        return FocalLoss(alpha=alpha, gamma=loss_config.get("gamma", 2.0))

    raise ValueError(
        f"Unknown loss type {loss_type!r}. Choose from: "
        "weighted_cross_entropy, focal, class_balanced_focal"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Early stopping
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """Triggers when validation accuracy fails to improve for *patience* epochs."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best      = None

    def __call__(self, val_acc: float) -> bool:
        if self.best is None or val_acc > self.best + self.min_delta:
            self.best    = val_acc
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


# ─────────────────────────────────────────────────────────────────────────────
# Single-epoch helpers
# ─────────────────────────────────────────────────────────────────────────────

def _train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    """Train for one epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = correct = total = 0

    for X, y in tqdm(loader, desc="  train", leave=False):
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()

        if scaler is not None:
            with torch.amp.autocast(device_type=device.type):
                logits = model(X)
                loss   = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(X)
            loss   = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item() * X.size(0)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += X.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def _eval_epoch(model, loader, criterion, device):
    """Evaluate on a DataLoader. Returns (avg_loss, accuracy)."""
    model.eval()
    total_loss = correct = total = 0

    for X, y in loader:
        X, y   = X.to(device), y.to(device)
        logits = model(X)
        loss   = criterion(logits, y)

        total_loss += loss.item() * X.size(0)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += X.size(0)

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# LR config helper
# ─────────────────────────────────────────────────────────────────────────────

def _lr_config(cfg: dict, model_name: str) -> dict:
    """
    Pull learning-rate and weight-decay settings from full_mode.
    Always use full_mode values so that test mode (fewer epochs) still uses
    the same LRs as the full run.
    """
    full = cfg.get("full_mode", {})
    if model_name == "B":
        m = full.get("model_b", {})
        return dict(
            lr_head     = m.get("lr_head", 1e-4),
            lr_finetune = m.get("lr_finetune", 1e-5),
            head_epochs = m.get("head_epochs", 10),
            weight_decay = m.get("weight_decay", 1e-4),
        )
    elif model_name == "A_prime":
        m = full.get("model_a_prime", {})
        return dict(lr_head=m.get("lr", 1e-4), lr_finetune=m.get("lr", 1e-4),
                    head_epochs=0, weight_decay=m.get("weight_decay", 1e-4))
    else:  # A
        m = full.get("model_a", {})
        return dict(lr_head=m.get("lr", 1e-4), lr_finetune=m.get("lr", 1e-4),
                    head_epochs=0, weight_decay=m.get("weight_decay", 1e-4))


# ─────────────────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────────────────

def train_model(
    model,
    train_loader,
    val_loader,
    cfg: dict,
    mode_cfg: dict,
    model_name: str,
    class_weights: torch.Tensor,
    device: torch.device,
    output_dir: str,
    two_phase: bool = False,
    loss_config: dict | None = None,
    class_counts: torch.Tensor | None = None,
) -> dict:
    """
    Train *model* and return a history dict.

    For Model B (two_phase=True):
      Phase 1 — backbone frozen; trains only the FC head for head_epochs
      Phase 2 — all layers unfrozen; fine-tunes at lr_finetune

    For Models A and A′ (two_phase=False):
      Single phase; all layers trained from epoch 1.

    Returns:
        dict with keys "train_loss", "train_acc", "val_loss", "val_acc", "phase"
        (one entry per epoch).
    """
    model = model.to(device)
    out_dir = Path(output_dir) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best_model.pt"

    max_epochs = mode_cfg["max_epochs"]
    early_stopping = mode_cfg.get("early_stopping", False)
    patience   = mode_cfg.get("patience", 999)
    lr_cfg     = _lr_config(cfg, model_name)

    # In test mode cap head_epochs so we don't overshoot max_epochs
    head_epochs = lr_cfg["head_epochs"] if two_phase else 0
    head_epochs = min(head_epochs, max(1, max_epochs // 2)) if two_phase else 0

    class_weights = class_weights.to(device)
    class_counts = (
        class_counts
        if class_counts is not None
        else torch.ones_like(class_weights, dtype=torch.long)
    )
    criterion = build_criterion(
        loss_config or {"type": "focal", "alpha": "inverse_frequency"},
        class_weights,
        class_counts,
    )
    scaler        = torch.amp.GradScaler() if device.type == "cuda" else None

    history = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[], phase=[])
    best_val_acc = 0.0
    stopper      = EarlyStopping(patience=patience)

    # ── Phase 1 (Model B only): head-only ──────────────────────────────────
    if two_phase and head_epochs > 0:
        from src.models.medicalnet import freeze_backbone, unfreeze_all
        freeze_backbone(model)

        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_cfg["lr_head"], weight_decay=lr_cfg["weight_decay"],
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

        logger.info(f"\n── {model_name}: Phase 1 — head-only ({head_epochs} epochs) ──")
        for epoch in range(1, head_epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = _train_epoch(model, train_loader, optimizer, criterion, device, scaler)
            vl_loss, vl_acc = _eval_epoch(model, val_loader, criterion, device)
            scheduler.step(vl_loss)
            _record(history, tr_loss, tr_acc, vl_loss, vl_acc, "head")
            if vl_acc > best_val_acc:
                best_val_acc = vl_acc
                torch.save(model.state_dict(), best_ckpt)
            _log_epoch(epoch, head_epochs, tr_loss, tr_acc, vl_loss, vl_acc, t0)

        unfreeze_all(model)
        logger.info(f"\n── {model_name}: Phase 2 — full fine-tune ──")

        optimizer = optim.Adam(
            model.parameters(),
            lr=lr_cfg["lr_finetune"], weight_decay=lr_cfg["weight_decay"],
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
        remaining = max_epochs - head_epochs
        phase_tag = "finetune"

    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr_cfg["lr_head"], weight_decay=lr_cfg["weight_decay"],
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
        remaining = max_epochs
        phase_tag = "train"

    # ── Main training phase ────────────────────────────────────────────────
    for epoch in range(1, remaining + 1):
        t0 = time.time()
        tr_loss, tr_acc = _train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        vl_loss, vl_acc = _eval_epoch(model, val_loader, criterion, device)
        scheduler.step(vl_loss)
        _record(history, tr_loss, tr_acc, vl_loss, vl_acc, phase_tag)

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), best_ckpt)

        _log_epoch(epoch, remaining, tr_loss, tr_acc, vl_loss, vl_acc, t0)

        if early_stopping and stopper(vl_acc):
            logger.info(f"  Early stopping at epoch {epoch}.")
            break

    # Restore best checkpoint
    model.load_state_dict(
        torch.load(best_ckpt, map_location=device, weights_only=True)
    )
    logger.info(f"  Best val accuracy: {best_val_acc:.4f}  (checkpoint: {best_ckpt})")

    return history


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _record(history, tr_loss, tr_acc, vl_loss, vl_acc, phase):
    history["train_loss"].append(tr_loss)
    history["train_acc"].append(tr_acc)
    history["val_loss"].append(vl_loss)
    history["val_acc"].append(vl_acc)
    history["phase"].append(phase)


def _log_epoch(epoch, total, tr_loss, tr_acc, vl_loss, vl_acc, t0):
    logger.info(
        f"  [{epoch:3d}/{total}] "
        f"train  loss {tr_loss:.4f}  acc {tr_acc:.4f} │ "
        f"val  loss {vl_loss:.4f}  acc {vl_acc:.4f} │ "
        f"{time.time() - t0:.1f}s"
    )
