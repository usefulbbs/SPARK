
from dataclasses import asdict, dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DataSpec:
    nir_file: str = "NIR.csv"
    xrf_file: str = "XRF.csv"
    id_column: str = "SampleID"
    nir_start_index: int = 4
    nir_feature_count: int = 125
    xrf_start_column: str = "0.0003"
    xrf_end_column: str = "15.34644"
    xrf_preprocessing: str = "snv"


@dataclass
class PairedSpectra:
    sample_ids: np.ndarray
    nir: np.ndarray
    xrf: np.ndarray
    target: object
    audit: dict


def snv(values):
    values = np.asarray(values, dtype=np.float32)
    mean = values.mean(axis=1, keepdims=True)
    std = values.std(axis=1, keepdims=True)
    std[std < 1e-8] = 1.0
    return (values - mean) / std


def load_paired_spectra(data_dir, spec=None, target_column="Qgr,ad"):
    spec = spec or DataSpec()
    if spec.xrf_preprocessing != "snv":
        raise ValueError("The SPARK reference protocol requires SNV for XRF.")
    directory = Path(data_dir)
    frames, raw_counts, duplicate_counts = [], [], []
    for filename in (spec.nir_file, spec.xrf_file):
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing input CSV: {path}. See data/README.md for the expected format.")
        frame = pd.read_csv(path, low_memory=False)
        raw_counts.append(len(frame))
        duplicates = int(frame.duplicated(spec.id_column).sum())
        duplicate_counts.append(duplicates)
        frames.append(frame.drop_duplicates(spec.id_column, keep="first"))
    nf, xf = frames
    nir_stop = spec.nir_start_index + spec.nir_feature_count
    if not 0 <= spec.nir_start_index < nir_stop <= nf.shape[1]:
        raise ValueError("NIR spectral column range is out of bounds.")
    nir_columns = list(nf.columns[spec.nir_start_index:nir_stop])
    start, end = xf.columns.get_loc(spec.xrf_start_column), xf.columns.get_loc(spec.xrf_end_column)
    if start > end:
        raise ValueError("The first XRF energy column must not follow the last one.")
    xrf_columns = list(xf.columns[start:end + 1])
    if spec.id_column in nir_columns + xrf_columns or (target_column and target_column in nir_columns + xrf_columns):
        raise ValueError("Spectral input columns must not include the ID or target column.")
    ni = nf.loc[:, nir_columns].apply(pd.to_numeric, errors="coerce")
    xi = xf.loc[:, xrf_columns].apply(pd.to_numeric, errors="coerce")
    ni.index, xi.index = nf[spec.id_column], xf[spec.id_column]
    common = ni.index.intersection(xi.index, sort=False)
    # Select rows before converting to arrays to preserve the reference SNV reduction order.
    nir_features, xrf_features = ni.loc[common], xi.loc[common]
    nir = nir_features.to_numpy(dtype=np.float32)
    xrf = xrf_features.to_numpy(dtype=np.float32)
    valid = np.isfinite(nir).all(axis=1) & np.isfinite(xrf).all(axis=1) & common.notna()
    target = None
    if target_column:
        nt_series = pd.to_numeric(nf[target_column], errors="coerce")
        xt_series = pd.to_numeric(xf[target_column], errors="coerce")
        nt_series.index, xt_series.index = nf[spec.id_column], xf[spec.id_column]
        nt = nt_series.loc[common].to_numpy(dtype=np.float64)
        xt = xt_series.loc[common].to_numpy(dtype=np.float64)
        valid &= np.isfinite(nt) & np.isfinite(xt)
        if np.any(np.abs(nt[valid] - xt[valid]) > 1e-6):
            raise ValueError(f"NIR and XRF labels differ for {target_column}.")
        target = nt[valid].astype(np.float32)
    ids = common[valid].to_numpy()
    audit = {"data_spec": asdict(spec), "target_column": target_column,
             "raw_rows": {"nir": raw_counts[0], "xrf": raw_counts[1]},
             "duplicate_rows": {"nir": duplicate_counts[0], "xrf": duplicate_counts[1]},
             "common_ids": len(common), "retained_samples": len(ids),
             "unpaired_nir_ids": ni.index.difference(xi.index).tolist(),
             "unpaired_xrf_ids": xi.index.difference(ni.index).tolist(),
             "excluded_invalid_ids": common[~valid].tolist(),
             "nir_columns": nir_columns, "xrf_columns": xrf_columns,
             "preprocessing": {"nir": "spectrum-wise SNV (ddof=0)", "xrf": "spectrum-wise SNV (ddof=0)"}}
    nir = nir_features.loc[ids].to_numpy(dtype=np.float32)
    xrf = xrf_features.loc[ids].to_numpy(dtype=np.float32)
    return PairedSpectra(ids, snv(nir), snv(xrf), target, audit)
