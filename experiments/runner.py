"""Controlled hyperparameter studies for the retinal OCT classifier."""

import argparse
import csv
import getpass
import json
import os
import time
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import yaml

from src.data import get_datasets
from src.evaluate import evaluate_tf_model
from src.models import build_simple_cnn


ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "experiments" / "experiment_log.csv"
PLOT_DIR = ROOT / "experiments" / "plots"
LOG_FIELDS = [
    "run_id",
    "date",
    "author",
    "model",
    "study",
    "hyperparameters",
    "seed",
    "training_time_seconds",
    "parameter_count",
    "training_metrics",
    "validation_metrics",
    "learning_curve_path",
]
STUDY_FACTORS = {
    "learning-rate": "learning_rate",
    "batch-size": "batch_size",
    "optimizer": "optimizer",
    "architecture": "filters",
}
STUDIES = tuple(STUDY_FACTORS)


def read_yaml(path):
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_experiment_settings():
    return read_yaml(ROOT / "configs" / "experiments.yaml")


def load_data_config(
    environment="local", image_dir_override=None, splits_csv_override=None
):
    environment = environment.lower()
    if environment not in ("local", "colab"):
        raise ValueError(f"Unknown environment: {environment}")

    data_config = read_yaml(ROOT / "configs" / "data.yaml")
    model_config = read_yaml(ROOT / "configs" / "SimpleCNN.yaml")

    for key in (
        "preprocessing",
        "subset",
        "imbalance",
        "pipeline",
        "augmentation",
        "model",
        "training",
    ):
        data_config[key] = model_config[key]

    dataset = data_config["dataset"]
    dataset["environment"] = environment.capitalize()
    image_dir = image_dir_override
    if image_dir is None:
        image_dir = (
            dataset["image_dir_colab"]
            if environment == "colab"
            else dataset["image_dir"]
        )
    if isinstance(image_dir, dict):
        image_dir = {key.lower(): value for key, value in image_dir.items()}[
            environment
        ]
    image_dir = Path(image_dir)
    if not image_dir.is_absolute():
        image_dir = ROOT / image_dir
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {image_dir}")
    dataset["image_dir"] = str(image_dir)
    if environment == "colab":
        dataset["image_dir_colab"] = str(image_dir)

    splits_path = splits_csv_override
    if splits_path is None:
        splits_path = data_config["split"]["splits_csv"]
    if isinstance(splits_path, dict):
        splits_path = {key.lower(): value for key, value in splits_path.items()}[
            environment
        ]
    splits_path = Path(splits_path)
    if not splits_path.is_absolute():
        splits_path = ROOT / splits_path
    if not splits_path.is_file():
        raise FileNotFoundError(f"Split file not found: {splits_path}")
    data_config["split"]["splits_csv"] = str(splits_path)
    return data_config


def build_run_plan(settings, study, reference=None):
    """Create one-factor-at-a-time runs from the same reference settings."""
    reference = deepcopy(reference or settings["reference"])
    if study == "final-seeds":
        seeds = settings["final_seeds"]
        if len(set(seeds)) < 3:
            raise ValueError("Final evaluation requires at least three seeds")
        return [
            {
                "name": f"final-seed-{seed}",
                "study": study,
                "seed": seed,
                "hyperparameters": deepcopy(reference),
            }
            for seed in seeds
        ]
    if study not in STUDY_FACTORS:
        raise ValueError(f"Unknown study: {study}")

    factor = STUDY_FACTORS[study]
    candidates = settings["sweeps"][study.replace("-", "_")]
    runs = []
    for candidate in candidates:
        hyperparameters = deepcopy(reference)
        if study == "architecture":
            value = candidate["filters"]
            hyperparameters[factor] = value
            name = candidate["name"]
        else:
            value = candidate
            hyperparameters[factor] = value
            name = str(value).replace(".", "p")
        runs.append(
            {
                "name": f"{study}-{name}",
                "study": study,
                "seed": settings["reference_seed"],
                "hyperparameters": hyperparameters,
            }
        )
    return runs


def make_optimizer(name, learning_rate):
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=learning_rate)
    if name == "sgd_momentum":
        return tf.keras.optimizers.SGD(
            learning_rate=learning_rate, momentum=0.9
        )
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    raise ValueError(f"Unknown optimizer: {name}")


def plot_learning_curves(history, path):
    history_values = history.history
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, title in zip(
        axes,
        ("loss", "accuracy"),
        ("Loss", "Accuracy"),
    ):
        if metric in history_values:
            axis.plot(history_values[metric], label="train")
        validation_metric = f"val_{metric}"
        if validation_metric in history_values:
            axis.plot(history_values[validation_metric], label="validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def append_run(record, path=LOG_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            existing_fields = next(csv.reader(file), [])
        if existing_fields != LOG_FIELDS:
            raise ValueError(
                f"Unexpected experiment log columns in {path}; "
                "migrate the existing CSV before appending."
            )
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(record)


def run_one(run, settings, environment="local", image_dir=None, splits_csv=None):
    config = load_data_config(
        environment=environment,
        image_dir_override=image_dir,
        splits_csv_override=splits_csv,
    )
    hyperparameters = run["hyperparameters"]
    seed = run["seed"]
    config["seed"] = seed
    config["pipeline"]["batch_size"] = hyperparameters["batch_size"]
    config["training"]["learning_rate"] = hyperparameters["learning_rate"]
    config["training"]["epochs"] = settings["max_epochs"]

    train_ds, validation_ds, _, class_names, class_weights = get_datasets(
        config
    )
    tf.keras.utils.set_random_seed(seed)
    model = build_simple_cnn(
        input_shape=tuple(config["preprocessing"]["image_size"]),
        num_classes=len(class_names),
        dropout_rate=config["model"]["dropout_rate"],
        filters=tuple(hyperparameters["filters"]),
    )
    model.compile(
        optimizer=make_optimizer(
            hyperparameters["optimizer"],
            hyperparameters["learning_rate"],
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=settings["early_stopping_patience"],
        restore_best_weights=True,
    )
    fit_kwargs = {
        "validation_data": validation_ds,
        "epochs": settings["max_epochs"],
        "callbacks": [early_stopping],
        "shuffle": False,
        "verbose": 2,
    }
    if class_weights is not None:
        fit_kwargs["class_weight"] = class_weights

    started = time.perf_counter()
    history = model.fit(train_ds, **fit_kwargs)
    training_time = time.perf_counter() - started

    validation_metrics = evaluate_tf_model(model, validation_ds, class_names)
    best_epoch = int(np.argmin(history.history["val_loss"]))
    validation_metrics["loss"] = float(
        history.history["val_loss"][best_epoch]
    )
    training_metrics = {
        metric: float(history.history[metric][-1])
        for metric in ("loss", "accuracy")
        if metric in history.history
    }

    run_id = uuid.uuid4().hex[:12]
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_path = PLOT_DIR / f"{run_id}.png"
    plot_learning_curves(history, plot_path)

    logged_hyperparameters = {
        **hyperparameters,
        "epochs_requested": settings["max_epochs"],
        "dropout_rate": config["model"]["dropout_rate"],
        "preprocessing": config["preprocessing"]["mode"],
        "imbalance": config["imbalance"]["method"],
        "environment": environment,
        "accelerator": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
    }
    record = {
        "run_id": run_id,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "author": os.environ.get("GIT_AUTHOR_NAME") or getpass.getuser(),
        "model": "simple_cnn",
        "study": run["study"],
        "hyperparameters": json.dumps(logged_hyperparameters, sort_keys=True),
        "seed": seed,
        "training_time_seconds": round(training_time, 3),
        "parameter_count": model.count_params(),
        "training_metrics": json.dumps(training_metrics, sort_keys=True),
        "validation_metrics": json.dumps(validation_metrics, sort_keys=True),
        "learning_curve_path": plot_path.relative_to(ROOT).as_posix(),
    }
    append_run(record)
    result = {
        **run,
        "validation_metrics": validation_metrics,
        "record": record,
    }
    del model, train_ds, validation_ds
    tf.keras.backend.clear_session()
    return result


def best_validation_run(results):
    if not results:
        raise ValueError("Cannot select a best run from an empty study")
    return max(
        results,
        key=lambda result: (
            result["validation_metrics"]["macro_f1"],
            result["validation_metrics"]["accuracy"],
        ),
    )


def print_seed_summary(results):
    if len(results) < 2:
        raise ValueError("At least two seed runs are required for a summary")
    for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
        values = [
            result["validation_metrics"][metric] for result in results
        ]
        print(
            f"Validation {metric}: "
            f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}"
        )


def run_study(study, settings, environment, image_dir, splits_csv):
    if study == "all":
        selected = deepcopy(settings["reference"])
        for one_factor_study in STUDIES:
            results = [
                run_one(run, settings, environment, image_dir, splits_csv)
                for run in build_run_plan(settings, one_factor_study)
            ]
            best = best_validation_run(results)
            factor = STUDY_FACTORS[one_factor_study]
            selected[factor] = best["hyperparameters"][factor]
            print(
                f"Selected {factor}={selected[factor]} "
                f"from validation macro-F1 "
                f"{best['validation_metrics']['macro_f1']:.4f}"
            )
        final_results = [
            run_one(run, settings, environment, image_dir, splits_csv)
            for run in build_run_plan(settings, "final-seeds", selected)
        ]
        print_seed_summary(final_results)
        return

    results = [
        run_one(run, settings, environment, image_dir, splits_csv)
        for run in build_run_plan(settings, study)
    ]
    if study == "final-seeds":
        print_seed_summary(results)
    else:
        best = best_validation_run(results)
        print(
            f"Best validation macro-F1: "
            f"{best['validation_metrics']['macro_f1']:.4f}; "
            f"hyperparameters: {best['hyperparameters']}"
        )


def print_plan(study, settings):
    if study == "all":
        for one_factor_study in STUDIES:
            for run in build_run_plan(settings, one_factor_study):
                print(run)
        print("Then: three final-seed runs using per-factor validation winners.")
        return
    for run in build_run_plan(settings, study):
        print(run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study",
        required=True,
        choices=(*STUDIES, "final-seeds", "all"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show planned runs without training",
    )
    parser.add_argument(
        "--environment",
        choices=("local", "colab"),
        default="local",
        help="dataset environment",
    )
    parser.add_argument(
        "--image-dir",
        help="override the dataset root (useful for a mounted Drive folder)",
    )
    parser.add_argument(
        "--splits-csv",
        help="override the split CSV path",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="stop if TensorFlow cannot see a GPU",
    )
    args = parser.parse_args(argv)
    settings = load_experiment_settings()
    if args.dry_run:
        print_plan(args.study, settings)
        return

    gpu_devices = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not gpu_devices:
        raise RuntimeError(
            "A GPU was requested, but TensorFlow cannot see one. "
            "Enable GPU hardware in the hosted runtime."
        )
    for device in gpu_devices:
        tf.config.experimental.set_memory_growth(device, True)
    print(
        "TensorFlow accelerator:",
        ", ".join(device.name for device in gpu_devices) or "CPU",
    )
    run_study(
        args.study,
        settings,
        args.environment,
        args.image_dir,
        args.splits_csv,
    )


if __name__ == "__main__":
    main()
