

from dataclasses import asdict

import torch

from .model import SSRNet, SSRNetConfig


def save_checkpoint(path, model, target_mean, target_std, data_audit, target_column, fold, epoch, validation_loss):
    torch.save({"format_version": 1, "state_dict": model.state_dict(),
                "model_config": asdict(model.config), "target_mean": float(target_mean),
                "target_std": float(target_std), "target_column": target_column,
                "data_spec": data_audit["data_spec"], "nir_columns": data_audit["nir_columns"],
                "xrf_columns": data_audit["xrf_columns"], "fold": int(fold), "epoch": int(epoch),
                "validation_loss": float(validation_loss), "preprocessing": "both_snv"}, path)


def read_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def load_model(path, device="cpu"):
    checkpoint = read_checkpoint(path, device)
    model = SSRNet(SSRNetConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint
