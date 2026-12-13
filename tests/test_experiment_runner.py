import csv
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import experiments.runner as runner
from experiments.runner import LOG_FIELDS, append_run, build_run_plan
from src.models import build_mlp_classifier, build_simple_cnn


SETTINGS = {
    "reference": {
        "learning_rate": 0.001,
        "batch_size": 32,
        "optimizer": "adam",
    },
    "model_references": {
        "majority": {},
        "logistic_regression": {"l2_reg": 0.0001},
        "mlp": {"hidden_units": 128},
        "simple_cnn": {"filters": [32, 64, 128]},
        "resnet50": {"dropout_rate": 0.3},
        "resnet50_finetune": {"dropout_rate": 0.3, "unfreeze_layers": 1},
    },
    "reference_seed": 42,
    "sweeps": {
        "learning_rate": [0.0001, 0.001, 0.01],
        "batch_size": [16, 32, 64],
        "optimizer": ["sgd", "sgd_momentum", "adam"],
        "architecture": {
            "logistic_regression": {
                "parameter": "l2_reg",
                "candidates": [0.00001, 0.0001, 0.001],
            },
            "mlp": {
                "parameter": "hidden_units",
                "candidates": [64, 128, 256],
            },
            "simple_cnn": {
                "parameter": "filters",
                "candidates": [
                    {"name": "compact", "value": [16, 32, 64]},
                    {"name": "reference", "value": [32, 64, 128]},
                    {"name": "wide", "value": [64, 128, 256]},
                ],
            },
            "resnet50": {
                "parameter": "dropout_rate",
                "candidates": [0.1, 0.3, 0.5],
            },
            "resnet50_finetune": {
                "parameter": "unfreeze_layers",
                "candidates": [1, 5, 10],
            },
        },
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
        runs = build_run_plan(SETTINGS, study, model_name="simple_cnn")
        assert len(runs) == 3
        for run in runs:
            assert run["seed"] == 42
            reference = {
                **SETTINGS["reference"],
                **SETTINGS["model_references"]["simple_cnn"],
            }
            for key, value in reference.items():
                if key != factor:
                    assert run["hyperparameters"][key] == value


def test_model_specific_batch_size_sweep_preserves_other_models():
    settings = {
        **SETTINGS,
        "model_sweeps": {
            "resnet50": {"batch_size": [4, 8, 16]},
        },
    }

    resnet_runs = build_run_plan(
        settings, "batch-size", model_name="resnet50"
    )
    cnn_runs = build_run_plan(
        settings, "batch-size", model_name="simple_cnn"
    )

    assert [
        run["hyperparameters"]["batch_size"] for run in resnet_runs
    ] == [4, 8, 16]
    assert [
        run["hyperparameters"]["batch_size"] for run in cnn_runs
    ] == [16, 32, 64]


def test_final_seed_plan_uses_three_seeds_and_reference_parameters():
    runs = build_run_plan(
        SETTINGS, "final-seeds", model_name="simple_cnn"
    )
    assert [run["seed"] for run in runs] == [42, 43, 44]
    assert all(
        run["hyperparameters"]
        == {
            **SETTINGS["reference"],
            **SETTINGS["model_references"]["simple_cnn"],
        }
        for run in runs
    )


def test_final_seed_plan_requires_at_least_three_unique_seeds():
    settings = {**SETTINGS, "final_seeds": [42, 42]}
    with pytest.raises(ValueError, match="three seeds"):
        build_run_plan(settings, "final-seeds", model_name="simple_cnn")


def test_majority_reference_has_no_training_hyperparameters():
    runs = build_run_plan(SETTINGS, "reference", model_name="majority")
    assert runs[0]["hyperparameters"] == {}


def test_architecture_sweep_uses_model_specific_factor():
    runs = build_run_plan(
        SETTINGS, "architecture", model_name="logistic_regression"
    )
    assert [run["hyperparameters"]["l2_reg"] for run in runs] == [
        0.00001,
        0.0001,
        0.001,
    ]


def test_plot_title_identifies_study_and_hyperparameter_values():
    run = build_run_plan(
        SETTINGS, "learning-rate", model_name="simple_cnn"
    )[0]

    title = runner.plot_title("simple_cnn", run)

    assert "simple_cnn | learning-rate | seed=42" in title
    assert "seed=42" in title
    assert "learning_rate=0.0001" in title
    assert "batch_size=32" in title


def test_plot_title_lists_optimizer_and_parameters_on_separate_lines():
    run = build_run_plan(
        SETTINGS, "optimizer", model_name="simple_cnn"
    )[0]
    run["hyperparameters"].update(
        {
            "model_config": {"name": "simple_cnn"},
            "epochs_requested": 10,
            "accelerator": "CPU",
        }
    )

    title = runner.plot_title("simple_cnn", run)

    assert 'optimizer="sgd"' in title
    assert "learning_rate=0.001" in title
    assert "epochs_requested=10" in title
    assert 'model_config={"name": "simple_cnn"}' in title
    assert len(title.splitlines()) > 2


def test_plot_filename_uses_safe_experiment_name():
    assert runner.plot_filename("run123", "batch-size-32") == (
        "batch-size-32_run123.png"
    )
    assert runner.plot_filename("run123", "architecture/wide") == (
        "architecture-wide_run123.png"
    )


def test_learning_curve_image_saves_experiment_title(tmp_path):
    title = "simple_cnn | batch-size | seed=42\nbatch_size=16"
    image_path = tmp_path / "learning-curve.png"
    history = SimpleNamespace(
        history={
            "loss": [1.0, 0.5],
            "accuracy": [0.5, 0.8],
            "val_loss": [1.1, 0.6],
            "val_accuracy": [0.4, 0.7],
        }
    )

    runner.plot_learning_curves(history, image_path, title)

    with Image.open(image_path) as image:
        assert image.info["Title"] == title


def test_all_models_are_limited_to_reference_runs():
    assert runner.selected_models("all", "reference") == runner.MODEL_NAMES
    with pytest.raises(ValueError, match="reference"):
        runner.selected_models("all", "architecture")
    with pytest.raises(ValueError, match="majority"):
        runner.selected_models("majority", "learning-rate")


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


def test_mlp_resizes_inputs_and_uses_configured_hidden_units():
    model = build_mlp_classifier(
        input_shape=(32, 32, 3),
        num_classes=4,
        hidden_units=24,
        downscale_size=8,
    )
    assert model.output_shape == (None, 4)
    assert model.get_layer(index=3).units == 24


def test_append_run_writes_the_full_log_schema(tmp_path):
    log_path = tmp_path / "runs.csv"
    record = {field: field for field in LOG_FIELDS}
    append_run(record, log_path)

    with log_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == LOG_FIELDS
        assert next(reader) == record


def test_resume_reuses_matching_completed_run_without_training(
    tmp_path, monkeypatch
):
    log_path = tmp_path / "runs.csv"
    runs = build_run_plan(
        SETTINGS, "optimizer", model_name="simple_cnn"
    )
    run = runs[0]
    hyperparameters = {
        **run["hyperparameters"],
        "environment": "local",
        "epochs_requested": 10,
    }
    record = {
        "run_id": "completed-run",
        "date": "2026-12-11T00:00:00+00:00",
        "author": "test",
        "model": "simple_cnn",
        "study": run["study"],
        "hyperparameters": runner.json.dumps(hyperparameters),
        "seed": run["seed"],
        "training_time_seconds": 1,
        "parameter_count": 1,
        "training_metrics": "{}",
        "validation_metrics": '{"macro_f1":0.8,"accuracy":0.9}',
        "learning_curve_path": "plot.png",
    }
    append_run(record, log_path)
    records = runner.read_run_log(log_path)
    newly_trained = []

    def fake_run_one(run, *args, **kwargs):
        newly_trained.append(run["name"])
        return {
            **run,
            "model": "simple_cnn",
            "validation_metrics": {"macro_f1": 0.7, "accuracy": 0.8},
            "record": {"run_id": run["name"]},
        }

    monkeypatch.setattr(runner, "run_one", fake_run_one)

    results = runner.run_planned_runs(
        runs,
        {**SETTINGS, "max_epochs": 10},
        "simple_cnn",
        "local",
        None,
        None,
        True,
        records,
    )

    assert results[0]["record"]["run_id"] == "completed-run"
    assert results[0]["validation_metrics"]["macro_f1"] == 0.8
    assert newly_trained == ["optimizer-sgd_momentum", "optimizer-adam"]


def test_resume_does_not_reuse_runs_with_different_environment(tmp_path):
    run = build_run_plan(
        SETTINGS, "optimizer", model_name="simple_cnn"
    )[0]
    record = {
        "model": "simple_cnn",
        "study": run["study"],
        "seed": str(run["seed"]),
        "hyperparameters": runner.json.dumps(
            {
                **run["hyperparameters"],
                "environment": "local",
                "epochs_requested": 10,
            }
        ),
    }

    assert runner.find_completed_result(
        run, [record], "simple_cnn", "colab", 10
    ) is None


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
        "class_names": ["CNV", "DME", "DRUSEN", "NORMAL"],
    }
    model_config = {
        "preprocessing": {"image_size": [32, 32, 3], "mode": "rescale"},
        "subset": {},
        "imbalance": {},
        "pipeline": {},
        "augmentation": {},
        "model": {},
        "training": {},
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


def test_cli_reference_batch_size_overrides_optimizer_plan(
    monkeypatch, capsys
):
    monkeypatch.setattr(
        runner,
        "load_experiment_settings",
        lambda: deepcopy(SETTINGS),
    )

    runner.main(
        [
            "--model",
            "simple_cnn",
            "--study",
            "optimizer",
            "--reference-batch-size",
            "16",
            "--dry-run",
        ]
    )

    plans = capsys.readouterr().out.splitlines()
    assert len(plans) == 3
    assert all("'batch_size': 16" in plan for plan in plans)
    assert all(
        optimizer in "\n".join(plans)
        for optimizer in ("'sgd'", "'sgd_momentum'", "'adam'")
    )
