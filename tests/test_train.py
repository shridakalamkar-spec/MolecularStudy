import json

from amflm.aggregate import collect, summarize
from amflm.baselines import run_random_forest
from amflm.config import load_config, validate_config
from amflm.data import FingerprintScaler
from amflm.evaluate import load_checkpoint
from amflm.train import resolve_device, run_training
import numpy as np


def _demo_config(tmp_path, epochs=1):
    cfg = load_config("configs/amflm.yaml")
    cfg.dataset = "demo"
    cfg.device = "cpu"
    cfg.output_dir = str(tmp_path / "runs")
    cfg.data_dir = str(tmp_path / "data")
    cfg.model.smiles_encoder = "tiny"
    cfg.model.fusion_dim = 32
    cfg.model.gnn_hidden = 32
    cfg.model.gnn_layers = 1
    cfg.model.descriptor_hidden = 32
    cfg.model.tiny_hidden = 32
    cfg.model.tiny_layers = 1
    cfg.model.tiny_heads = 4
    cfg.model.cross_attention_heads = 4
    cfg.model.dropout = 0.0
    cfg.model.max_smiles_length = 64
    cfg.train.batch_size = 8
    cfg.train.epochs = epochs
    cfg.train.patience = 1
    cfg.train.lr = 1e-3
    cfg.seed = 42
    validate_config(cfg)
    return cfg


def test_reference_config_loads():
    cfg = load_config("configs/amflm.yaml")
    validate_config(cfg)
    assert cfg.model.chemberta_checkpoint == "DeepChem/ChemBERTa-77M-MLM"
    assert cfg.model.gnn_layers == 3
    assert cfg.model.fusion_dim == 256
    assert cfg.train.lr == 1e-4
    assert cfg.model.fingerprint_bits == 2048
    smoke = load_config("configs/smoke.yaml")
    validate_config(smoke)
    assert smoke.model.smiles_encoder == "tiny"


def test_unknown_config_field_is_rejected():
    try:
        from amflm.config import config_from_dict

        config_from_dict({"not_a_field": 1})
    except ValueError as exc:
        assert "not_a_field" in str(exc)
    else:
        raise AssertionError("unknown field was accepted")


def test_scaler_uses_training_rows_only():
    fingerprints = np.array([[0.0, 1.0], [0.0, 3.0], [0.0, 5.0]], dtype=np.float32)
    scaler = FingerprintScaler.fit(fingerprints)
    assert scaler.mean.shape == (2,)
    assert abs(float(scaler.mean[0])) < 1e-6
    transformed = scaler.transform(fingerprints[0])
    assert abs(float(transformed[0])) < 1e-6
    assert transformed.shape == (2,)


def test_demo_training_writes_a_test_metric(tmp_path):
    cfg = _demo_config(tmp_path)
    summary = run_training(cfg)
    assert summary["test"]["primary_metric"] == "rmse"
    assert summary["test"]["rmse"] is not None
    assert summary["test"]["rmse"] > 0
    run_dir = tmp_path / "runs" / "demo" / "full" / "seed_42"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["split_sizes"]["train"] > 0
    assert (run_dir / "checkpoint.pt").exists()
    assert (run_dir / "test_predictions.csv").exists()
    assert (run_dir / "test_modality_weights.csv").exists()
    assert (run_dir / "split.json").exists()
    device = resolve_device("cpu")
    checkpoint, _, prepared, _, model = load_checkpoint(run_dir / "checkpoint.pt", device)
    assert checkpoint["smiles_sha256"] == prepared.smiles_hash
    assert any(parameter.requires_grad for parameter in model.parameters())


def test_random_forest_demo(tmp_path):
    cfg = _demo_config(tmp_path)
    summary = run_random_forest(cfg, n_estimators=15)
    assert summary["test"]["rmse"] is not None
    assert summary["ablation"] == "random_forest"
    rows = collect(tmp_path / "runs")
    assert any(row["ablation"] == "random_forest" for row in rows)


def test_aggregate_reports_sample_standard_deviation(tmp_path):
    for seed, value in ((13, 1.0), (21, 3.0)):
        directory = tmp_path / "esol" / "full" / f"seed_{seed}"
        directory.mkdir(parents=True)
        (directory / "metrics.json").write_text(
            json.dumps(
                {
                    "dataset": "esol",
                    "ablation": "full",
                    "seed": seed,
                    "test": {"primary_metric": "rmse", "primary": value, "rmse": value},
                }
            )
        )
    row = summarize(collect(tmp_path))[0]
    assert row["n"] == 2
    assert row["mean"] == 2.0
    assert abs(row["std"] - float(np.std([1.0, 3.0], ddof=1))) < 1e-9
