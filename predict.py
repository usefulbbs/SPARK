#!/usr/bin/env python3
"""Predict from paired spectra using one checkpoint or an explicit ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spark.checkpoints import load_model
from spark.data import DataSpec, load_paired_spectra
from spark.utils import metrics, resolve_device


def predict(checkpoints, data_dir, device="cpu", batch_size=64, target_column=None):
    device = resolve_device(device)
    data, schema, predictions = None, None, []
    for path in checkpoints:
        model, metadata = load_model(path, device)
        current = {key: metadata[key] for key in ("target_column", "data_spec", "nir_columns", "xrf_columns")}
        if schema is None:
            schema = current
            data = load_paired_spectra(data_dir, DataSpec(**metadata["data_spec"]), target_column)
        elif schema != current:
            raise ValueError("Cannot average predictions from checkpoints with different target or spectral columns.")
        chunks = []
        with torch.no_grad():
            for start in range(0, len(data.sample_ids), batch_size):
                nir = torch.from_numpy(data.nir[start:start + batch_size]).to(device)
                xrf = torch.from_numpy(data.xrf[start:start + batch_size]).to(device)
                chunks.append(model(nir, xrf).cpu().numpy().reshape(-1))
        normalized = np.concatenate(chunks)
        predictions.append(normalized * metadata["target_std"] + metadata["target_mean"])
        del model
    prediction = np.stack(predictions).mean(axis=0)
    frame = pd.DataFrame({"SampleID": data.sample_ids, "prediction": prediction})
    report = {"target": schema["target_column"], "samples": len(frame), "checkpoints": [str(p) for p in checkpoints],
              "warning": "Inference on new samples is not cross-validation; ensemble predictions do not replace OOF metrics."}
    if target_column:
        frame[target_column] = data.target
        frame["absolute_error"] = np.abs(frame["prediction"] - data.target)
        report["metrics"] = metrics(data.target, frame["prediction"])
    return frame, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--target_column", default=None, help="Supply only to evaluate labelled CSVs.")
    args = parser.parse_args()
    frame, report = predict(args.checkpoint, args.data_dir, args.device, args.batch_size, args.target_column)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
