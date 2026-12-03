"""Pooled fine-tuning of Chronos, following the paper's training setup.

Every household and variable becomes one training series (27 months in the
paper, 24 here because the public archive is three years long). The script
exports a GluonTS Arrow file, writes a training config, and calls the official
Chronos training script.

Setup on a GPU machine:

    git clone https://github.com/amazon-science/chronos-forecasting
    pip install -e "./chronos-forecasting[training]"
    python -m src.train_chronos --chronos-repo ./chronos-forecasting

Then generate forecasts from the checkpoint:

    python -m src.pipeline --backend chronos --model checkpoints/chronos-ft/final-checkpoint

Config key names change between Chronos releases. Compare ``configs/ft.yaml``
with ``chronos-forecasting/scripts/training/configs/chronos-t5-small.yaml``
before a long run. ``--dry-run`` writes the Arrow file and config without
calling the trainer, which is the quickest way to check the inputs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .utils import ROOT, load_config, load_households, project_path


def export_series(frame: pd.DataFrame, train_months: int) -> list[dict]:
    series = []
    for household, group in frame.groupby("household_id", sort=True):
        group = group.sort_values("month").iloc[:train_months]
        for variable in ("pv", "elec", "gas"):
            values = group[variable].to_numpy(dtype=float)
            if variable == "gas" and np.ptp(values) < 1e-9:
                continue
            series.append(
                {
                    "start": np.datetime64(group["month"].iloc[0], "s"),
                    "target": values,
                }
            )
    return series


def build_config(args, train_months: int) -> dict:
    return {
        "training_data_paths": [str(project_path(args.arrow).resolve())],
        "probability": [1.0],
        "context_length": args.context_length,
        "prediction_length": args.horizon,
        "min_past": max(1, min(train_months // 2, args.context_length)),
        "max_steps": args.steps,
        "save_steps": max(args.steps // 2, 50),
        "log_steps": 50,
        "per_device_train_batch_size": args.batch_size,
        "learning_rate": args.lr,
        "optim": "adamw_torch_fused",
        "num_samples": 20,
        "shuffle_buffer_length": 10000,
        "gradient_accumulation_steps": 1,
        "model_id": args.model,
        "model_type": "seq2seq",
        "random_init": False,
        "tie_embeddings": True,
        "output_dir": str(project_path(args.out)),
        "tf32": True,
        "torch_compile": False,
        "tokenizer_class": "MeanScaleUniformBins",
        "tokenizer_kwargs": {"low_limit": -15.0, "high_limit": 15.0},
        "n_tokens": 4096,
        "n_special_tokens": 2,
        "pad_token_id": 0,
        "eos_token_id": 1,
        "use_eos_token": True,
        "lr_scheduler_type": "linear",
        "warmup_ratio": 0.0,
        "dataloader_num_workers": 1,
        "max_missing_prop": 0.9,
        "seed": args.seed,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chronos-repo", help="path to a clone of amazon-science/chronos-forecasting")
    parser.add_argument("--data", help="override data_path from config.yaml")
    parser.add_argument("--train-months", type=int)
    parser.add_argument("--model", default="amazon/chronos-t5-small")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context-length", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--out", default="checkpoints/chronos-ft")
    parser.add_argument("--arrow", default="data/arrow/train.arrow")
    parser.add_argument("--config-out", default="configs/ft.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="write Arrow and config, do not train")
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.data:
        cfg["data_path"] = args.data
    train_months = int(args.train_months or cfg["train_months"])
    args.horizon = int(args.horizon or cfg["horizon"])

    frame = load_households(cfg)
    series = export_series(frame, train_months)
    print(f"training series: {len(series)} ({frame['household_id'].nunique()} households x up to 3 variables)")

    try:
        from gluonts.dataset.arrow import ArrowWriter
    except ImportError:
        print(
            "error: gluonts is not installed. Run `pip install -r requirements-gpu.txt` on the "
            "machine that will fine-tune.",
            file=sys.stderr,
        )
        return 1

    arrow_path = project_path(args.arrow)
    arrow_path.parent.mkdir(parents=True, exist_ok=True)
    ArrowWriter(compression="lz4").write_to_file(series, path=str(arrow_path))
    print(f"wrote {arrow_path.relative_to(ROOT)}")

    config = build_config(args, train_months)
    config_path = project_path(args.config_out)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    print(f"wrote {config_path.relative_to(ROOT)} (context {args.context_length}, horizon {args.horizon}, {args.steps} steps)")

    if args.dry_run:
        print("dry run: skipping the trainer")
        return 0

    if not args.chronos_repo:
        print(
            "error: --chronos-repo is required for training. Clone "
            "https://github.com/amazon-science/chronos-forecasting first.",
            file=sys.stderr,
        )
        return 1

    trainer = Path(args.chronos_repo) / "scripts" / "training" / "train.py"
    if not trainer.exists():
        print(f"error: {trainer} not found. Is --chronos-repo the repository root?", file=sys.stderr)
        return 1

    import subprocess

    command = [sys.executable, str(trainer), "--config", str(config_path.resolve())]
    print("running:", " ".join(command))
    subprocess.check_call(command)
    print(f"checkpoint written under {project_path(args.out)} (use final-checkpoint/ or the latest checkpoint-*)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
