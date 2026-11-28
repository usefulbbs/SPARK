

import ast
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from spark.checkpoints import load_model
from spark.data import DataSpec, load_paired_spectra, snv
from spark.losses import RegressionOrderingLoss, ordinal_triplet_loss
from spark import SPARK, SPARKConfig
from spark.model import SelectiveSpectralBackbone
from spark.training import TrainConfig, make_loader, make_splits, train
from spark.utils import set_seed
from predict import predict
from train import parse_config


torch.set_num_threads(1)


def synthetic_csv(directory, count=30):
    rng = np.random.default_rng(42)
    labels = np.linspace(20, 29, count).astype(np.float32)
    nir = pd.DataFrame(rng.normal(size=(count, 16)), columns=[f"n{i}" for i in range(16)])
    xrf = pd.DataFrame(rng.normal(size=(count, 24)), columns=[f"{i / 100:.2f}" for i in range(24)])
    for frame in (nir, xrf):
        frame.insert(0, "SampleID", np.arange(count))
        frame["Qgr,ad"] = labels
    nir.to_csv(directory / "nir.csv", index=False)
    xrf.to_csv(directory / "xrf.csv", index=False)
    return DataSpec("nir.csv", "xrf.csv", "SampleID", 1, 16, "0.00", "0.23")


class ModelTests(unittest.TestCase):
    def test_dimensions_gates_and_parameter_count(self):
        set_seed(42)
        model = SPARK().eval()
        with torch.no_grad():
            out = model(torch.randn(2, 125), torch.randn(2, 768), return_features=True)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 286579)
        self.assertEqual(tuple(out["nir_tokens"].shape), (2, 15, 16))
        self.assertEqual(tuple(out["xrf_tokens"].shape), (2, 96, 16))
        self.assertEqual(tuple(out["nir_interaction"]["attention"].shape), (2, 4, 15, 96))
        self.assertEqual(tuple(out["xrf_interaction"]["attention"].shape), (2, 4, 96, 15))
        self.assertEqual(tuple(out["joint_descriptor"].shape), (2, 256))
        self.assertEqual(tuple(out["order_projection"].shape), (2, 16))
        for direction in ("nir_interaction", "xrf_interaction"):
            stats = out[direction]
            self.assertTrue(torch.equal(stats["query_gate"], torch.ones_like(stats["query_gate"])))
            self.assertTrue(torch.equal(stats["key_gate"], torch.ones_like(stats["key_gate"])))
            self.assertTrue(torch.equal(stats["context_gate"], torch.full_like(stats["context_gate"], 0.5)))
        self.assertIsNot(model.backbone.nir_encoder, model.backbone.xrf_encoder)
        self.assertIsNot(model.backbone.nir_relation_encoder, model.backbone.xrf_relation_encoder)

    def test_auxiliary_initialization_does_not_change_rng(self):
        cfg = SPARKConfig()
        torch.manual_seed(42)
        core = SelectiveSpectralBackbone(cfg)
        expected = torch.get_rng_state().clone()
        torch.manual_seed(42)
        full = SPARK(cfg)
        self.assertTrue(torch.equal(expected, torch.get_rng_state()))
        for key, value in core.state_dict().items():
            self.assertTrue(torch.equal(value, full.backbone.state_dict()[key]), key)

    def test_bad_input_and_config(self):
        with self.assertRaises(ValueError):
            SPARKConfig(num_heads=3)
        with self.assertRaises(ValueError):
            SPARKConfig(relation_kernels=(2, 4))
        with self.assertRaises(ValueError):
            SPARK().eval()(torch.zeros(2, 124), torch.zeros(2, 768))


class LossTests(unittest.TestCase):
    def test_zero_weight_is_exactly_regression(self):
        prediction = torch.randn(4, 1, requires_grad=True)
        projection = torch.randn(4, 16, requires_grad=True)
        target = torch.arange(4.0).reshape(-1, 1)
        objective = RegressionOrderingLoss(rank_weight=0.0)
        loss, details = objective({"prediction": prediction, "order_projection": projection}, target)
        self.assertTrue(torch.equal(loss, F.smooth_l1_loss(prediction, target, beta=1.0)))
        loss.backward()
        self.assertEqual(float(details["rank_weight"]), 0.0)
        self.assertTrue(torch.equal(projection.grad, torch.zeros_like(projection)))

    def test_empty_relations_remain_differentiable(self):
        projection = torch.randn(4, 16, requires_grad=True)
        loss, count = ordinal_triplet_loss(projection, torch.ones(4, 1))
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(float(count), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(projection.grad).all())

    def test_ramp_and_shared_gradient(self):
        model = SPARK().train()
        objective = RegressionOrderingLoss()
        n, x, y = torch.randn(4, 125), torch.randn(4, 768), torch.arange(4.0).view(-1, 1)
        out = model(n, x, return_features=True)
        loss, details = objective(out, y, epoch=1, collect_gradients=True)
        self.assertAlmostEqual(float(details["rank_weight"]), 0.005 / 20, places=8)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))


class DataTests(unittest.TestCase):
    def test_snv_and_constant_spectra(self):
        raw = np.array([[1, 2, 3], [4, 4, 4]], dtype=np.float32)
        processed = snv(raw)
        np.testing.assert_allclose(processed.mean(axis=1), 0, atol=1e-6)
        self.assertTrue(np.isfinite(processed).all())
        np.testing.assert_array_equal(processed[1], 0)

    def test_pairing_preprocessing_and_explicit_target(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            spec = synthetic_csv(directory)
            xf = pd.read_csv(directory / "xrf.csv").iloc[::-1]
            xf.to_csv(directory / "xrf.csv", index=False)
            with patch.dict(os.environ, {"MM_TARGET_COLUMN": "Qgr,d"}):
                data = load_paired_spectra(directory, spec, "Qgr,ad")
            np.testing.assert_array_equal(data.sample_ids, np.arange(30))
            self.assertEqual(data.nir.shape, (30, 16))
            self.assertEqual(data.xrf.shape, (30, 24))
            np.testing.assert_allclose(data.nir.mean(axis=1), 0, atol=1e-6)
            raw_frame = pd.read_csv(directory / "nir.csv")
            features = raw_frame.loc[:, [f"n{i}" for i in range(16)]].apply(pd.to_numeric)
            features.index = raw_frame.SampleID
            expected = snv(features.loc[data.sample_ids].to_numpy(dtype=np.float32))
            np.testing.assert_array_equal(data.nir, expected)
            self.assertEqual(data.audit["retained_samples"], 30)

    def test_mismatched_labels_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            spec = synthetic_csv(directory)
            xf = pd.read_csv(directory / "xrf.csv")
            xf.loc[0, "Qgr,ad"] += 1
            xf.to_csv(directory / "xrf.csv", index=False)
            with self.assertRaises(ValueError):
                load_paired_spectra(directory, spec)

    def test_invalid_samples_recorded_and_unlabelled_prediction_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            spec = synthetic_csv(directory)
            nf = pd.read_csv(directory / "nir.csv")
            nf.loc[0, "n0"] = np.nan
            nf.to_csv(directory / "nir.csv", index=False)
            data = load_paired_spectra(directory, spec)
            self.assertEqual(data.audit["excluded_invalid_ids"], [0])
            nf = nf.drop(columns=["Qgr,ad"])
            xf = pd.read_csv(directory / "xrf.csv").drop(columns=["Qgr,ad"])
            nf.to_csv(directory / "nir.csv", index=False)
            xf.to_csv(directory / "xrf.csv", index=False)
            self.assertIsNone(load_paired_spectra(directory, spec, None).target)


class TrainingTests(unittest.TestCase):
    def test_fold_disjointness_coverage_and_constant_seed(self):
        splits = make_splits(428)
        seen = []
        for split in splits:
            self.assertEqual(split["initialization_seed"], 42)
            train_ids, val_ids, test_ids = (set(split[k]) for k in ("train", "validation", "test"))
            self.assertFalse(train_ids & val_ids or train_ids & test_ids or val_ids & test_ids)
            self.assertEqual(len(train_ids | val_ids | test_ids), 428)
            seen += list(test_ids)
        self.assertEqual(sorted(seen), list(range(428)))

    def test_singleton_training_batch_dropped(self):
        loader = make_loader(np.zeros((5, 16), np.float32), np.zeros((5, 24), np.float32),
                             np.zeros(5, np.float32), 4, True)
        self.assertEqual([len(batch[0]) for batch in loader], [4])

    def test_cli_main_defaults(self):
        reference = parse_config([])
        self.assertEqual(Path(reference.data_dir), Path(__file__).resolve().parents[1] / "data")
        self.assertEqual((reference.seed, reference.num_folds, reference.val_folds), (42, 5, 10))
        self.assertEqual((reference.epochs, reference.batch_size, reference.test_batch_size), (150, 16, 64))
        self.assertEqual((reference.gradient_clip, reference.lr, reference.weight_decay), (5.0, 0.00025, 0.001))
        self.assertEqual((reference.rank_weight, reference.rank_warmup_epochs), (0.005, 20))
        self.assertEqual((reference.model.relation_blocks, reference.model.pooling), (2, "triple"))
        cfg = parse_config(["--device", "cpu", "--epochs", "2", "--one_checkpoint_epoch", "1"])
        self.assertEqual(cfg.seed, 42)
        self.assertEqual(cfg.target_column, "Qgr,ad")
        self.assertEqual(cfg.lr, 0.00025)
        self.assertEqual(cfg.model.dropout, 0.05)

    def test_complete_synthetic_training_checkpoint_and_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            spec = synthetic_csv(directory)
            cfg = TrainConfig(data_dir=str(directory), output_dir=str(directory / "out"),
                              device="cpu", epochs=2, one_checkpoint_epoch=1, batch_size=4,
                              num_folds=3, val_folds=3, data_spec=spec,
                              model=SPARKConfig(token_dim=8, hidden_dim=8, rank_projection_dim=4))
            result = train(cfg)
            output = Path(result["result_dir"])
            self.assertTrue(result["full_oof"])
            self.assertEqual(result["oof_samples"], 30)
            frame = pd.read_csv(output / "predictions_validation_selected.csv")
            self.assertEqual(frame.SampleID.nunique(), 30)
            self.assertFalse((output / "predictions_test_selected_diagnostic.csv").exists())
            evaluation = pd.read_csv(output / "checkpoint_metrics.csv")
            self.assertEqual(evaluation.checkpoint.tolist(), ["best_result"] * 3)
            history = pd.read_csv(output / "training_history.csv")
            best_rows = history.groupby("fold").val_regression_loss.idxmin()
            self.assertEqual(evaluation.checkpoint_epoch.tolist(), history.loc[best_rows, "epoch"].tolist())
            self.assertTrue((history.train_rank_weight > 0).all())
            self.assertEqual(len(list(output.glob("*.pt"))), 9)
            checkpoint = output / "best_result_fold_1.pt"
            model, metadata = load_model(checkpoint)
            data = load_paired_spectra(directory, spec)
            with torch.no_grad():
                expected = model(torch.from_numpy(data.nir), torch.from_numpy(data.xrf)).numpy().reshape(-1)
            expected = expected * metadata["target_std"] + metadata["target_mean"]
            predicted, report = predict([checkpoint], directory, batch_size=64)
            np.testing.assert_array_equal(predicted.prediction.to_numpy(), expected)
            self.assertEqual(report["samples"], 30)
            with self.assertRaises(KeyError):
                predict([checkpoint], directory, target_column="Qgr,d")
            broken = output / "only_weights.pt"
            torch.save(model.state_dict(), broken)
            with self.assertRaises(KeyError):
                load_model(broken)

    def test_imports_stay_inside_standalone_package(self):
        root = Path(__file__).resolve().parents[1]
        banned = {"model", "training_core", "data_utils"}
        for path in [*sorted((root / "spark").glob("*.py")), *sorted(root.glob("*.py"))]:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    self.assertFalse({alias.name.split(".")[0] for alias in node.names} & banned, path)
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    self.assertNotIn((node.module or "").split(".")[0], banned, path)


if __name__ == "__main__":
    unittest.main()
