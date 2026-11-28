import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if name == "auto":
        name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        torch.cuda.get_device_properties(device)
    return device


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def metrics(truth, prediction):
    truth, prediction = np.asarray(truth, dtype=float).reshape(-1), np.asarray(prediction, dtype=float).reshape(-1)
    return {"rmse": math.sqrt(mean_squared_error(truth, prediction)),
            "mae": float(mean_absolute_error(truth, prediction)),
            "r2": float(r2_score(truth, prediction)) if len(truth) >= 2 else None}
