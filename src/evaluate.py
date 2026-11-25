"""
Evaluation: inference, metrics, plots, and results persistence.

Outputs per model (saved to results/<model_name>/):
  • metrics.json          — accuracy, macro P/R/F1, per-class breakdown
  • confusion_matrix.png  — annotated heatmap
  • training_curve.png    — loss and accuracy over epochs

A combined results summary is printed to the console and saved as
results/combined_results.json.
"""

import json
import logging
import numpy as np
import torch
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on headless servers
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on a DataLoader.

    Returns:
        preds  — (N,) predicted class indices
        labels — (N,) ground-truth class indices
        probs  — (N, C) softmax probabilities
    """
    model.eval()
    model.to(device)

    all_preds, all_labels, all_probs = [], [], []

    for X, y in loader:
        logits = model(X.to(device))
        probs  = torch.softmax(logits, dim=1)
        preds  = probs.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.numpy())
        all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    preds: np.ndarray,
    labels: np.ndarray,
    class_names: list,
) -> dict:
    """
    Compute classification metrics.

    Returns a dict with:
      accuracy, macro_precision, macro_recall, macro_f1,
      per_class: {class_name: {precision, recall, f1}}
    """
    n = len(class_names)
    acc      = accuracy_score(labels, preds)
    prec_arr = precision_score(labels, preds, average=None, zero_division=0, labels=range(n))
    rec_arr  = recall_score(labels, preds,    average=None, zero_division=0, labels=range(n))
    f1_arr   = f1_score(labels, preds,        average=None, zero_division=0, labels=range(n))

    return {
        "accuracy":        float(acc),
        "macro_precision": float(precision_score(labels, preds, average="macro",  zero_division=0)),
        "macro_recall":    float(recall_score(labels,    preds, average="macro",  zero_division=0)),
        "macro_f1":        float(f1_score(labels,        preds, average="macro",  zero_division=0)),
        "per_class": {
            class_names[i]: {
                "precision": float(prec_arr[i]),
                "recall":    float(rec_arr[i]),
                "f1":        float(f1_arr[i]),
            }
            for i in range(n)
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def _save_confusion_matrix(preds, labels, class_names, path):
    n  = len(class_names)
    cm = confusion_matrix(labels, preds, labels=list(range(n)))

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im)
    ax.set(
        xticks=np.arange(n), yticks=np.arange(n),
        xticklabels=class_names, yticklabels=class_names,
        xlabel="Predicted", ylabel="True", title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=10)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info(f"Saved confusion matrix → {path}")


def _save_training_curve(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

    ax_loss.plot(epochs, history["train_loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"],   label="val")
    ax_loss.set(xlabel="Epoch", ylabel="Loss",     title="Loss")
    ax_loss.legend()

    ax_acc.plot(epochs, history["train_acc"], label="train")
    ax_acc.plot(epochs, history["val_acc"],   label="val")
    ax_acc.set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy")
    ax_acc.legend()

    # Shade the head-only phase for Model B
    if "phase" in history:
        n_head = sum(1 for p in history["phase"] if p == "head")
        if n_head > 0:
            for ax in (ax_loss, ax_acc):
                ax.axvspan(0.5, n_head + 0.5, alpha=0.1, color="orange",
                           label="head-only")
                ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    logger.info(f"Saved training curve → {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Save everything for one model
# ─────────────────────────────────────────────────────────────────────────────

def save_results(
    model_name: str,
    metrics: dict,
    history: dict,
    preds: np.ndarray,
    labels: np.ndarray,
    class_names: list,
    output_dir: str,
):
    """Persist metrics, confusion matrix, and training curves to disk."""
    out = Path(output_dir) / model_name
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved metrics → {out / 'metrics.json'}")

    _save_confusion_matrix(preds, labels, class_names, out / "confusion_matrix.png")
    _save_training_curve(history, out / "training_curve.png")


# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison_table(all_results: dict):
    """Print a formatted side-by-side comparison of all models."""
    headers = ["Model", "Accuracy", "Macro P", "Macro R", "Macro F1"]
    rows = [
        [
            name,
            f"{m['accuracy']:.4f}",
            f"{m['macro_precision']:.4f}",
            f"{m['macro_recall']:.4f}",
            f"{m['macro_f1']:.4f}",
        ]
        for name, m in all_results.items()
    ]

    col_w = [
        max(len(h), max((len(r[i]) for r in rows), default=0))
        for i, h in enumerate(headers)
    ]
    sep = "─" * (sum(col_w) + 3 * len(headers) + 1)

    print(f"\n{sep}")
    print("  RESULTS COMPARISON")
    print(sep)
    print("  " + "   ".join(h.ljust(w) for h, w in zip(headers, col_w)))
    print(sep)
    for row in rows:
        print("  " + "   ".join(v.ljust(w) for v, w in zip(row, col_w)))
    print(sep)
    print("  Majority-class baseline (always 'Mild'): ~0.6160")
    print(sep + "\n")
