from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import logging
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch
from torch.utils.data import DataLoader, TensorDataset

from .checkpoints import read_checkpoint, save_checkpoint
from .data import DataSpec, load_paired_spectra
from .losses import RegressionOrderingLoss
from .model import SSRNet, SSRNetConfig
from .utils import metrics, resolve_device, set_seed, write_json


@dataclass
class TrainConfig:
    data_dir: str = "data"
    output_dir: str = "outputs"
    target_column: str = "Qgr,ad"
    device: str = "cuda:0"
    seed: int = 42
    epochs: int = 150
    batch_size: int = 16
    test_batch_size: int = 64
    lr: float = 0.00025
    weight_decay: float = 0.001
    num_folds: int = 5
    val_folds: int = 10
    gradient_clip: float = 5.0
    warmup_epochs: int = 0
    scheduler_patience: int = 10
    scheduler_cooldown: int = 5
    one_checkpoint_epoch: int = 100
    huber_beta: float = 1.0
    rank_weight: float = 0.005
    rank_warmup_epochs: int = 20
    rank_margin: float = 0.05
    rank_label_gap: float = 0.1
    num_workers: int = 0
    log_interval: int = 25
    max_folds: int = 0
    run_name: str = "spark"
    data_spec: DataSpec = field(default_factory=DataSpec)
    model: SSRNetConfig = field(default_factory=SSRNetConfig)

    def validate(self):
        if self.batch_size < 2:
            raise ValueError("Training batch_size must be at least 2.")
        if not 1 <= self.one_checkpoint_epoch <= self.epochs:
            raise ValueError("one_checkpoint_epoch must be between 1 and epochs, inclusive.")
        if self.lr <= 0 or min(self.gradient_clip, self.warmup_epochs,
                               self.scheduler_patience, self.scheduler_cooldown) < 0:
            raise ValueError("Invalid optimizer or scheduler settings.")
        if self.log_interval < 1 or not 0 <= self.max_folds <= self.num_folds:
            raise ValueError("log_interval must be positive and max_folds must be between 0 and num_folds.")
        if not self.run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in self.run_name):
            raise ValueError("run_name must contain only ASCII letters, digits, underscores, or hyphens.")


def make_splits(sample_count, num_folds=5, val_folds=10, seed=42):
    result = []
    outer = KFold(num_folds, shuffle=True, random_state=seed)
    for fold, (train_val, test) in enumerate(outer.split(np.arange(sample_count)), 1):
        inner = KFold(min(val_folds, len(train_val)), shuffle=True, random_state=seed)
        train_local, val_local = next(inner.split(train_val))
        train, validation = train_val[train_local], train_val[val_local]
        if len(train) < 2:
            raise ValueError("The batch-normalized head needs at least two fitting samples per fold.")
        result.append({"fold": fold, "initialization_seed": seed, "train": train.tolist(),
                       "validation": validation.tolist(), "test": test.tolist()})
    return result


def make_loader(nir, xrf, target, batch_size, shuffle, num_workers=0):
    dataset = TensorDataset(torch.from_numpy(nir.astype(np.float32)),
                            torch.from_numpy(xrf.astype(np.float32)),
                            torch.from_numpy(target.astype(np.float32)).reshape(-1, 1))
    # Drop only a final singleton training batch, which BatchNorm cannot use.
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=shuffle and len(dataset) % batch_size == 1,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())


def run_epoch(model, loader, objective, device, epoch, optimizer=None, gradient_clip=5.0):
    training = optimizer is not None
    model.train(training)
    totals, truths, predictions, count = {"loss": 0.0}, [], [], 0
    with torch.enable_grad() if training else torch.no_grad():
        for nir, xrf, target in loader:
            nir, xrf, target = (x.to(device, non_blocking=True) for x in (nir, xrf, target))
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(nir, xrf, return_features=True)
            loss, components = objective(outputs, target, epoch, collect_gradients=training)
            if not torch.isfinite(loss):
                raise RuntimeError("Stopping on non-finite loss to avoid saving an invalid checkpoint.")
            if training:
                loss.backward()
                if gradient_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            size = target.shape[0]
            count += size
            totals["loss"] += float(loss.detach().cpu()) * size
            for name, value in components.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach().cpu()) * size
            truths.append(target.detach().cpu().numpy())
            predictions.append(outputs["prediction"].detach().cpu().numpy())
    return ({key: value / count for key, value in totals.items()},
            np.concatenate(truths).reshape(-1), np.concatenate(predictions).reshape(-1))


def _setup_run(config):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    directory = Path(config.output_dir) / f"{stamp}-{config.run_name}-seed{config.seed}-pid{os.getpid()}"
    directory.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(str(directory))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    for handler in (logging.FileHandler(directory / "training.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return directory, logger


def _rows(ids, fold, checkpoint, target_column, truth, prediction):
    return [{"SampleID": sid, "fold": fold, "checkpoint": checkpoint, target_column: float(y),
             "prediction": float(p), "absolute_error": abs(float(y) - float(p))}
            for sid, y, p in zip(ids, truth, prediction)]


def train(config):
    config.validate()
    set_seed(config.seed)
    device = resolve_device(config.device)
    data = load_paired_spectra(config.data_dir, config.data_spec, config.target_column)
    model_config = replace(config.model, nir_dim=data.nir.shape[1], xrf_dim=data.xrf.shape[1])
    splits = make_splits(len(data.sample_ids), config.num_folds, config.val_folds, config.seed)
    active_splits = splits[:config.max_folds] if config.max_folds else splits
    directory, logger = _setup_run(config)
    try:
        write_json(directory / "run_config.json", asdict(config))
        write_json(directory / "model_config.json", asdict(model_config))
        write_json(directory / "data_audit.json", data.audit)
        write_json(directory / "splits.json", {"sample_ids": data.sample_ids.tolist(), "folds": splits})
        source_root = Path(__file__).resolve().parents[1]
        hashes = {}
        for path in [*sorted((source_root / "spark").glob("*.py")), *sorted(source_root.glob("*.py"))]:
            relative = path.relative_to(source_root)
            hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
            destination = directory / "source_snapshot" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        write_json(directory / "provenance.json", {"source_sha256": hashes,
                   "data_sha256": hashlib.sha256(data.nir.tobytes() + data.xrf.tobytes() + data.target.tobytes()).hexdigest()})
        logger.info("SPARK target=%s device=%s samples=%d; training seed for every fold=%d",
                    config.target_column, device, len(data.sample_ids), config.seed)
        logger.info("Checkpoint selection uses validation regression loss only.")
        objective = RegressionOrderingLoss(config.huber_beta, config.rank_weight,
                                           config.rank_warmup_epochs, config.rank_margin, config.rank_label_gap)
        formal_rows, checkpoint_rows, history = [], [], []
        parameter_count = 0
        for split in active_splits:
            # Reset to the same seed before every fold.
            set_seed(config.seed)
            fold = split["fold"]
            ti, vi, ei = (np.asarray(split[key], dtype=int) for key in ("train", "validation", "test"))
            mean, std = float(data.target[ti].mean()), float(data.target[ti].std())
            if std < 1e-8:
                std = 1.0
            normalized_target = (data.target - mean) / std
            loaders = [make_loader(data.nir[index], data.xrf[index], normalized_target[index], batch,
                                   shuffle, config.num_workers)
                       for index, batch, shuffle in ((ti, config.batch_size, True),
                                                    (vi, config.test_batch_size, False),
                                                    (ei, config.test_batch_size, False))]
            model = SSRNet(model_config).to(device)
            parameter_count = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=config.scheduler_patience, cooldown=config.scheduler_cooldown)
            paths = {name: directory / f"{name}_fold_{fold}.pt" for name in ("best_result", "one_result", "last_result")}
            best_loss, best_epoch = float("inf"), 0
            logger.info("Fold %d seed=%d parameters=%d train=%d validation=%d test=%d", fold, config.seed, parameter_count, len(ti), len(vi), len(ei))
            for epoch in range(1, config.epochs + 1):
                if config.warmup_epochs and epoch <= config.warmup_epochs:
                    for group in optimizer.param_groups:
                        group["lr"] = config.lr * min(epoch / config.warmup_epochs, 1.0)
                train_losses, train_y, train_p = run_epoch(model, loaders[0], objective, device, epoch, optimizer, config.gradient_clip)
                val_losses, val_y, val_p = run_epoch(model, loaders[1], objective, device, epoch)
                val_loss = val_losses["regression_loss"]
                if epoch > config.warmup_epochs:
                    scheduler.step(val_loss)
                if val_loss < best_loss:
                    best_loss, best_epoch = val_loss, epoch
                    save_checkpoint(paths["best_result"], model, mean, std, data.audit, config.target_column, fold, epoch, val_loss)
                if epoch == config.one_checkpoint_epoch:
                    save_checkpoint(paths["one_result"], model, mean, std, data.audit, config.target_column, fold, epoch, val_loss)
                row = {"fold": fold, "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                       **{f"train_{k}": v for k, v in train_losses.items()}, **{f"val_{k}": v for k, v in val_losses.items()}}
                history.append(row)
                if epoch == 1 or epoch % config.log_interval == 0 or epoch == config.epochs:
                    logger.info("Fold %d epoch %d/%d lr=%.8g train_loss=%.6f train_r2=%s val_reg=%.6f val_r2=%s",
                                fold, epoch, config.epochs, row["lr"], train_losses["loss"],
                                metrics(train_y * std + mean, train_p * std + mean)["r2"], val_loss,
                                metrics(val_y * std + mean, val_p * std + mean)["r2"])
            save_checkpoint(paths["last_result"], model, mean, std, data.audit, config.target_column, fold, config.epochs, val_loss)
            bundle = read_checkpoint(paths["best_result"], device)
            model.load_state_dict(bundle["state_dict"], strict=True)
            losses, yn, pn = run_epoch(model, loaders[2], objective, device, config.epochs)
            truth, prediction = yn * std + mean, pn * std + mean
            formal_rows.extend(_rows(data.sample_ids[ei], fold, "best_result", config.target_column, truth, prediction))
            checkpoint_rows.append({"fold": fold, "checkpoint": "best_result", "checkpoint_epoch": bundle["epoch"],
                                    "best_epoch": best_epoch, "best_validation_loss": best_loss,
                                    "test_loss": losses["regression_loss"], "selected_by_validation": True,
                                    **metrics(truth, prediction)})
            logger.info("Fold %d complete: validation-best epoch=%d", fold, best_epoch)
            pd.DataFrame(history).to_csv(directory / "training_history.csv", index=False)
            del model, optimizer, scheduler, bundle
            if device.type == "cuda":
                torch.cuda.empty_cache()
        formal = pd.DataFrame(formal_rows)
        assert formal["SampleID"].nunique() == len(formal)
        if len(active_splits) == config.num_folds:
            assert len(formal) == len(data.sample_ids)
        formal.to_csv(directory / "predictions_validation_selected.csv", index=False)
        pd.DataFrame(checkpoint_rows).to_csv(directory / "checkpoint_metrics.csv", index=False)
        summary = {"target": config.target_column, "seed": config.seed, "every_fold_seed": config.seed,
                   "samples_in_dataset": len(data.sample_ids), "oof_samples": len(formal),
                   "completed_folds": len(active_splits), "full_oof": len(active_splits) == config.num_folds,
                   "parameters": parameter_count, "result_dir": str(directory),
                   "validation_selected": metrics(formal[config.target_column], formal["prediction"])}
        write_json(directory / "summary.json", summary)
        logger.info("Summary: %s", summary)
        return summary
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
