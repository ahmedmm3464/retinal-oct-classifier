import csv
from pathlib import Path

import pytest

import experiments.runner as runner
from experiments.runner import LOG_FIELDS, append_run, build_run_plan
from src.models import build_simple_cnn


SETTINGS = {
    "reference": {
        "learning_rate": 0.001,
        "batch_size": 32,
        "optimizer": "adam",
        "filters": [32, 64, 128],
    },
    "reference_seed": 42,
    "sweeps": {
        "learning_rate": [0.0001, 0.001, 0.01],
        "batch_size": [16, 32, 64],
        "optimizer": ["sgd", "sgd_momentum", "adam"],
        "architecture": [
            {"name": "compact", "filters": [16, 32, 64]},
            {"name": "reference", "filters": [32, 64, 128]},
            {"name": "wide", "filters": [64, 128, 256]},
        ],
    },
    "final_seeds": [42, 43, 44],
}


def test_sweep_plans_change_only_the_studied_factor():
    factors = {
        "learning-rate": "learning_rate",
        "batch-size": "batch_size",
        "optimizer": "optimizer",
        "architecture": "filters",
    }
    for study, factor in factors.items():
        runs = build_run_plan(SETTINGS, study)
        assert len(runs) == 3
        for run in runs:
            assert run["seed"] == 42
            for key, value in SETTINGS["reference"].items():
                if key != factor:
                    assert run["hyperparameters"][key] == value


def test_final_seed_plan_uses_three_seeds_and_reference_parameters():
    runs = build_run_plan(SETTINGS, "final-seeds")
    assert [run["seed"] for run in runs] == [42, 43, 44]
    assert all(
        run["hyperparameters"] == SETTINGS["reference"] for run in runs
    )


def test_final_seed_plan_requires_at_least_three_unique_seeds():
    settings = {**SETTINGS, "final_seeds": [42, 42]}
    with pytest.raises(ValueError, match="three seeds"):
        build_run_plan(settings, "final-seeds")


def test_simple_cnn_uses_configured_filter_widths():
    model = build_simple_cnn(
        input_shape=(32, 32, 3),
        num_classes=4,
        filters=(8, 16, 32),
    )
    convolution_filters = [
        layer.filters
        for layer in model.layers
        if layer.__class__.__name__ == "Conv2D"
    ]
    assert convolution_filters == [8, 16, 32]


def test_append_run_writes_the_full_log_schema(tmp_path):
    log_path = tmp_path / "runs.csv"
    record = {field: field for field in LOG_FIELDS}
    append_run(record, log_path)

    with log_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == LOG_FIELDS
        assert next(reader) == record


def test_colab_data_overrides_use_mounted_paths(monkeypatch, tmp_path):
    image_dir = tmp_path / "drive" / "OCT2017"
    image_dir.mkdir(parents=True)
    splits_path = tmp_path / "data" / "splits.csv"
    splits_path.parent.mkdir()
    splits_path.write_text("filepath,label,patient_id,split\n")
    data_config = {
        "dataset": {
            "image_dir": "local-images",
            "image_dir_colab": "/content/OCT2017",
        },
        "split": {"splits_csv": "data/splits.csv"},
    }
    model_config = {
        key: {}
        for key in (
            "preprocessing",
            "subset",
            "imbalance",
            "pipeline",
            "augmentation",
            "model",
            "training",
        )
    }

    def fake_read_yaml(path):
        if path.name == "data.yaml":
            return data_config
        if path.name == "SimpleCNN.yaml":
            return model_config
        raise AssertionError(f"Unexpected config path: {path}")

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "read_yaml", fake_read_yaml)
    config = runner.load_data_config(
        environment="colab",
        image_dir_override=str(image_dir),
        splits_csv_override="data/splits.csv",
    )

    assert config["dataset"]["environment"] == "Colab"
    assert config["dataset"]["image_dir_colab"] == str(image_dir)
    assert Path(config["split"]["splits_csv"]) == splits_path
