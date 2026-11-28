#!/usr/bin/env python3
"""Train SPARK and evaluate its validation-selected models out of fold."""

import argparse
from dataclasses import fields, replace
import json
from pathlib import Path

from spark.data import DataSpec
from spark.model import SSRNetConfig
from spark.training import TrainConfig, train


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().with_name("config.json"))
    for name in ("data_dir", "output_dir", "target_column", "device", "run_name"):
        parser.add_argument(f"--{name}")
    for name in ("seed", "epochs", "batch_size", "test_batch_size", "num_folds", "val_folds",
                 "one_checkpoint_epoch", "rank_warmup_epochs", "warmup_epochs", "num_workers",
                 "log_interval", "max_folds", "scheduler_patience", "scheduler_cooldown"):
        parser.add_argument(f"--{name}", type=int)
    for name in ("lr", "weight_decay", "gradient_clip", "huber_beta", "rank_weight", "rank_margin", "rank_label_gap"):
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--dropout", type=float)
    for item in fields(DataSpec):
        if item.name == "xrf_preprocessing":
            continue
        parser.add_argument(f"--{item.name}", type=int if item.name in {"nir_start_index", "nir_feature_count"} else str)
    args = parser.parse_args(argv)
    path = args.config.expanduser().resolve()
    values = json.loads(path.read_text(encoding="utf-8"))
    values["data_spec"] = DataSpec(**values.get("data_spec", {}))
    values["model"] = SSRNetConfig(**values.get("model", {}))
    config = TrainConfig(**values)
    for item in fields(TrainConfig):
        value = getattr(args, item.name, None)
        if value is not None:
            setattr(config, item.name, value)
    for name in ("data_dir", "output_dir"):
        value = Path(getattr(config, name)).expanduser()
        base = Path.cwd() if getattr(args, name) is not None else path.parent
        setattr(config, name, str((base / value).resolve()))
    for group, cls in (("data_spec", DataSpec), ("model", SSRNetConfig)):
        overrides = {item.name: getattr(args, item.name) for item in fields(cls)
                     if getattr(args, item.name, None) is not None}
        setattr(config, group, replace(getattr(config, group), **overrides))
    return config


if __name__ == "__main__":
    print(json.dumps(train(parse_config()), ensure_ascii=False, indent=2))
