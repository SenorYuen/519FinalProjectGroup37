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

Train specific models only:
    python run.py --mode full --models A A_prime

Custom config file:
    python run.py --config my_config.yaml --mode full
"""

import argparse
import json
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
        "--mode", choices=["test", "full"], default=None,
        help="Override mode: 'test' (quick CPU check) or 'full' (complete training)",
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

    # ── 3. DataLoaders ──────────────────────────────────────────────────────
    logger.info("\n[3/4] Building DataLoaders …")
    train_loader, val_loader, test_loader, class_weights = get_dataloaders(
        cfg, records, mode_cfg
    )
    logger.info(
        f"  Batches → train: {len(train_loader)}, "
        f"val: {len(val_loader)}, test: {len(test_loader)}"
    )

    # ── 4. Train + evaluate each model ──────────────────────────────────────
    logger.info("\n[4/4] Training models …\n")

    models_to_run = cfg["models"]["run"]
    class_names   = cfg["data"]["class_names"]
    num_classes   = cfg["data"]["num_classes"]
    all_results   = {}

    for model_name in models_to_run:
        logger.info("─" * 60)

        # Build model (None → weights unavailable, skip)
        model, two_phase = get_model(model_name, cfg, num_classes)
        if model is None:
            logger.warning(f"Skipping {model_name} (model unavailable).")
            continue

        display = getattr(model, "display_name", model_name)
        logger.info(f"  Training: {display}")

        total_p     = sum(p.numel() for p in model.parameters())
        trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"  Parameters: {total_p:,} total, {trainable_p:,} trainable")

        # Train
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            mode_cfg=mode_cfg,
            model_name=model_name,
            class_weights=class_weights,
            device=device,
            output_dir=output_dir,
            two_phase=two_phase,
        )

        # Evaluate on held-out test set
        logger.info("  Evaluating on test set …")
        preds, labels, _ = predict(model, test_loader, device)
        metrics = compute_metrics(preds, labels, class_names)

        logger.info(
            f"  Test → accuracy: {metrics['accuracy']:.4f}, "
            f"macro F1: {metrics['macro_f1']:.4f}"
        )

        # Save results
        save_results(
            model_name=model_name,
            metrics=metrics,
            history=history,
            preds=preds,
            labels=labels,
            class_names=class_names,
            output_dir=output_dir,
        )

        all_results[display] = metrics

    # ── Summary ──────────────────────────────────────────────────────────────
    if all_results:
        print_comparison_table(all_results)

        combined = Path(output_dir) / "combined_results.json"
        combined.write_text(json.dumps(all_results, indent=2))
        logger.info(f"Combined results → {combined}")
    else:
        logger.warning("No models completed successfully.")

    logger.info("Done.")


if __name__ == "__main__":
    main()
