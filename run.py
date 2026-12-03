"""
ENSF 519 — Pneumonia Severity Classification Pipeline
======================================================

Entry point for data acquisition, training, and evaluation.

Usage
-----
Quick test (CPU-friendly, ~5–15 min):
    python run.py

Full training run (GPU recommended):
    python run.py --mode full

Compare configured loss and sampling strategies:
    python run.py --mode experiment

Train specific models only:
    python run.py --mode full --models A A_prime

Custom config file:
    python run.py --config my_config.yaml --mode full
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

# ── Load .env before anything else ───────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass   # python-dotenv is optional; credentials can be set manually

from src.utils import load_config, get_mode_cfg, get_device, set_seed, setup_logging
from src.data.download import download_dataset, discover_files
from src.data.dataset import get_dataloaders
from src.models import get_model
from src.train import train_model
from src.evaluate import predict, compute_metrics, save_results, print_comparison_table


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        description="Pneumonia Severity Classification Pipeline"
    )
    p.add_argument(
        "--config", default="config.yaml",
        help="Path to YAML config file (default: config.yaml)",
    )
    p.add_argument(
        "--mode", choices=["test", "full", "experiment"], default=None,
        help="Run a quick test, full training, or configured loss experiments",
    )
    p.add_argument(
        "--models", nargs="+", choices=["A", "A_prime", "B"],
        default=None,
        help="Override which models to train, e.g. --models A A_prime",
    )
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = _parse_args()

    # ── Config ──────────────────────────────────────────────────────────────
    cfg = load_config(args.config)
    if args.mode:
        cfg["mode"] = args.mode
    if args.models:
        cfg["models"]["run"] = args.models

    mode     = cfg["mode"]
    mode_cfg = get_mode_cfg(cfg)

    # ── Setup ────────────────────────────────────────────────────────────────
    output_dir = cfg["output_dir"]
    logger     = setup_logging(output_dir, name=f"run_{mode}")
    set_seed(cfg.get("seed", 42))
    device     = get_device(cfg)

    logger.info("=" * 60)
    logger.info("  ENSF 519 — Pneumonia Severity Classification")
    logger.info(f"  Mode   : {mode.upper()}")
    logger.info(f"  Device : {device}")
    logger.info(f"  Models : {cfg['models']['run']}")
    logger.info("=" * 60)

    # ── 1. Data acquisition ──────────────────────────────────────────────────
    logger.info("\n[1/4] Downloading dataset …")
    data_root = download_dataset(cfg)

    # ── 2. File discovery ───────────────────────────────────────────────────
    logger.info("\n[2/4] Discovering NIfTI files …")
    records = discover_files(data_root, cfg)

    models_to_run = cfg["models"]["run"]
    class_names   = cfg["data"]["class_names"]
    num_classes   = cfg["data"]["num_classes"]
    all_results   = {}

    experiment_mode = mode == "experiment"
    if experiment_mode:
        loss_configs = cfg.get("experiment", {}).get("losses", [])
        if not loss_configs:
            raise ValueError("experiment.losses must define at least one loss.")
    else:
        training_cfg = cfg.get("training", {})
        loss_configs = [{
            "name": training_cfg.get("loss_name", "focal_inverse_frequency"),
            **training_cfg.get(
                "loss",
                {"type": "focal", "alpha": "inverse_frequency", "gamma": 2.0},
            ),
            "balanced_sampling": training_cfg.get("balanced_sampling", False),
        }]

    # ── 3/4. Build loaders; experiment conditions can use different samplers ──
    logger.info("\n[3/4] Building DataLoaders …")
    # ── 4. Train + evaluate each model for each configured loss ─────────────
    logger.info("\n[4/4] Training models …\n")
    for loss_config in loss_configs:
        loss_name = loss_config.get("name", loss_config.get("type", "loss"))
        balanced_sampling = loss_config.get("balanced_sampling", False)
        logger.info(
            f"Loss experiment: {loss_name} "
            f"(balanced sampling: {balanced_sampling})"
        )
        train_loader, val_loader, test_loader, class_weights, class_counts = (
            get_dataloaders(
                cfg, records, mode_cfg, balanced_sampling=balanced_sampling
            )
        )
        logger.info(
            f"  Batches → train: {len(train_loader)}, "
            f"val: {len(val_loader)}, test: {len(test_loader)}"
        )

        for model_name in models_to_run:
            logger.info("─" * 60)
            if experiment_mode:
                set_seed(cfg.get("seed", 42))

            model, two_phase = get_model(model_name, cfg, num_classes)
            if model is None:
                logger.warning(f"Skipping {model_name} (model unavailable).")
                continue

            display = getattr(model, "display_name", model_name)
            logger.info(f"  Training: {display}")

            total_p     = sum(p.numel() for p in model.parameters())
            trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"  Parameters: {total_p:,} total, {trainable_p:,} trainable")

            condition_dir = (
                str(Path(output_dir) / loss_name) if experiment_mode else output_dir
            )
            history = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                cfg=cfg,
                mode_cfg=mode_cfg,
                model_name=model_name,
                class_weights=class_weights,
                device=device,
                output_dir=condition_dir,
                two_phase=two_phase,
                loss_config=loss_config,
                class_counts=class_counts,
            )

            logger.info("  Evaluating on held-out test set …")
            preds, labels, _ = predict(model, test_loader, device)
            metrics = compute_metrics(preds, labels, class_names)
            metrics["loss"] = loss_name
            metrics["balanced_sampling"] = balanced_sampling

            logger.info(
                f"  Test → accuracy: {metrics['accuracy']:.4f}, "
                f"macro F1: {metrics['macro_f1']:.4f}"
            )
            save_results(
                model_name=model_name,
                metrics=metrics,
                history=history,
                preds=preds,
                labels=labels,
                class_names=class_names,
                output_dir=condition_dir,
            )
            all_results[f"{loss_name} / {display}"] = metrics

    # ── Summary ──────────────────────────────────────────────────────────────
    if all_results:
        print_comparison_table(all_results)

        result_filename = (
            "experiment_results.json" if experiment_mode else "combined_results.json"
        )
        combined = Path(output_dir) / result_filename
        combined.write_text(json.dumps(all_results, indent=2))
        logger.info(f"Combined results → {combined}")

        # Copy best-model checkpoints to checkpoints/ for submission.
        # This directory is tracked by git so trained weights can be shared.
        if not experiment_mode:
            ckpt_root = Path("checkpoints")
            ckpt_root.mkdir(exist_ok=True)
            for model_name in models_to_run:
                src = Path(output_dir) / model_name / "best_model.pt"
                if src.exists():
                    dst = ckpt_root / f"{model_name}_best.pt"
                    shutil.copy2(src, dst)
                    logger.info(f"Checkpoint saved → {dst}")
    else:
        logger.warning("No models completed successfully.")

    logger.info("Done.")


if __name__ == "__main__":
    main()
