"""Controlled hyperparameter studies for the retinal OCT classifier."""

import argparse
import csv
import getpass
import json
import os
import re
import textwrap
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

from src.data import get_datasets, load_splits
from src.evaluate import evaluate_predictions, evaluate_tf_model
from src.models import (
    build_ResNet50_finetune,
    build_logistic_regression,
    build_mlp_classifier,
    build_resnet50_classifier,
    build_simple_cnn,
    find_majority_class,
    get_class_idx,
    predict_constant,
)


ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "experiments" / "experiment_log.csv"
PLOT_DIR = ROOT / "experiments" / "plots"
MODEL_CONFIG_FILES = {
    "majority": "baseline_majority.yaml",
    "logistic_regression": "Baseline.yaml",
    "mlp": "baseline_mlp.yaml",
    "simple_cnn": "SimpleCNN.yaml",
    "resnet50": "_Resnet50.yaml",
    "resnet50_finetune": "resnet50_finetune.yaml",
}
MODEL_NAMES = tuple(MODEL_CONFIG_FILES)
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
}
STUDIES = (*STUDY_FACTORS, "architecture")


def read_yaml(path):
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_experiment_settings():
    return read_yaml(ROOT / "configs" / "experiments.yaml")


def image_shape(value):
    if isinstance(value, int):
        return [value, value, 3]
    if len(value) == 2:
        return [*value, 3]
    return value


def load_data_config(
    model_name="simple_cnn",
    environment="local",
    image_dir_override=None,
    splits_csv_override=None,
):
    environment = environment.lower()
    if environment not in ("local", "colab"):
        raise ValueError(f"Unknown environment: {environment}")
    if model_name not in MODEL_CONFIG_FILES:
        raise ValueError(f"Unknown model: {model_name}")

    data_config = read_yaml(ROOT / "configs" / "data.yaml")
    model_config = read_yaml(
        ROOT / "configs" / MODEL_CONFIG_FILES[model_name]
    )

    if model_name == "logistic_regression":
        logistic_config = model_config["models"]["logistic_regression"]
        data_settings = model_config["data"]
        downscale = logistic_config["downscale_size"]
        data_config["model"] = {
            "name": model_name,
            "l2_reg": 0.0001,
        }
        data_config["preprocessing"] = {
            "image_size": [downscale, downscale, 3],
            "mode": data_settings["preprocessing"],
        }
        data_config["subset"] = {
            "train_fraction": data_settings["train_fraction"],
            "val_fraction": data_settings["val_fraction"],
        }
        data_config["pipeline"].update({
            "batch_size": logistic_config["batch_size"],
            "cache": data_settings["cache"],
            "shuffle_buffer": data_settings["shuffle_buffer"],
        })
        data_config["imbalance"]["method"] = logistic_config["imbalance"]
        data_config["augmentation"]["enabled"] = (
            data_settings["augmentation"]["enabled"]
        )
        data_config["training"] = logistic_config["training"]
    elif model_name == "majority":
        data_config["model"] = model_config["model"]
        data_config["preprocessing"] = model_config["preprocessing"]
        data_config["imbalance"] = model_config["imbalance"]
    elif model_name == "mlp":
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
    elif model_name == "simple_cnn":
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
    elif model_name in ("resnet50", "resnet50_finetune"):
        data_config["model"] = model_config["model"]
        data_config["training"] = model_config["training"]
        data_config["imbalance"] = model_config.get(
            "imbalance", data_config["imbalance"]
        )

    data_config["preprocessing"]["image_size"] = image_shape(
        data_config["preprocessing"]["image_size"]
    )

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


def model_reference(settings, model_name):
    if model_name == "majority":
        return {}
    reference = deepcopy(settings["reference"])
    reference.update(settings["model_references"].get(model_name, {}))
    return reference


def build_run_plan(settings, study, reference=None, model_name="simple_cnn"):
    """Create one-factor-at-a-time runs from the same reference settings."""
    if model_name not in MODEL_CONFIG_FILES:
        raise ValueError(f"Unknown model: {model_name}")
    if reference is None:
        reference = model_reference(settings, model_name)
    else:
        reference = deepcopy(reference)

    if study == "reference":
        return [
            {
                "name": f"{model_name}-reference",
                "study": study,
                "seed": settings["reference_seed"],
                "hyperparameters": reference,
            }
        ]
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
    if study not in STUDIES:
        raise ValueError(f"Unknown study: {study}")

    if study == "architecture":
        architecture = settings["sweeps"]["architecture"].get(model_name)
        if architecture is None:
            raise ValueError(
                f"Architecture sweep is not configured for {model_name}"
            )
        factor = architecture["parameter"]
        candidates = architecture["candidates"]
    else:
        factor = STUDY_FACTORS[study]
        candidates = settings["sweeps"][study.replace("-", "_")]
        model_sweeps = settings.get("model_sweeps", {}).get(model_name, {})
        candidates = model_sweeps.get(factor, candidates)

    runs = []
    for candidate in candidates:
        hyperparameters = deepcopy(reference)
        if study == "architecture" and isinstance(candidate, dict):
            value = candidate["value"]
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


def plot_title(model_name, run):
    hyperparameters = [
        f"{key}={json.dumps(value, sort_keys=True)}"
        for key, value in run["hyperparameters"].items()
    ]
    title = f"{model_name} | {run['study']} | seed={run['seed']}"
    wrapped_hyperparameters = [
        wrapped_line
        for hyperparameter in hyperparameters
        for wrapped_line in (
            textwrap.wrap(
                hyperparameter,
                width=88,
                subsequent_indent="  ",
            )
            or [""]
        )
    ]
    return "\n".join([title, *wrapped_hyperparameters])


def plot_filename(run_id, run_name):
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", run_name).strip("-")
    return f"{slug or 'run'}_{run_id}.png"


def plot_learning_curves(history, path, title):
    history_values = history.history
    title_lines = title.count("\n") + 1
    title_area = 0.2 + title_lines * 0.17
    plot_area = 4
    figure = plt.figure(figsize=(12, title_area + plot_area))
    grid = figure.add_gridspec(
        2,
        2,
        height_ratios=(title_area, plot_area),
        hspace=0.12,
        wspace=0.16,
    )
    title_axis = figure.add_subplot(grid[0, :])
    title_axis.axis("off")
    title_axis.text(
        0.5,
        1,
        title,
        ha="center",
        va="top",
        fontsize=9,
        linespacing=1.2,
    )
    axes = (
        figure.add_subplot(grid[1, 0]),
        figure.add_subplot(grid[1, 1]),
    )
    for axis, metric, axis_title in zip(
        axes,
        ("loss", "accuracy"),
        ("Loss", "Accuracy"),
    ):
        if metric in history_values:
            axis.plot(history_values[metric], label="train")
        validation_metric = f"val_{metric}"
        if validation_metric in history_values:
            axis.plot(history_values[validation_metric], label="validation")
        axis.set_title(axis_title)
        axis.set_xlabel("Epoch")
        axis.legend()
    figure.subplots_adjust(left=0.07, right=0.98, bottom=0.1, top=0.98)
    figure.savefig(path, metadata={"Title": title})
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


def read_run_log(path=LOG_PATH):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != LOG_FIELDS:
            raise ValueError(
                f"Unexpected experiment log columns in {path}; "
                "migrate the existing CSV before resuming."
            )
        return list(reader)


def find_completed_result(
    run, records, model_name, environment, max_epochs
):
    for record in reversed(records):
        if (
            record["model"] != model_name
            or record["study"] != run["study"]
            or record["seed"] != str(run["seed"])
        ):
            continue
        logged_hyperparameters = json.loads(record["hyperparameters"])
        if (
            logged_hyperparameters.get("environment") != environment
            or logged_hyperparameters.get("epochs_requested") != max_epochs
            or any(
                logged_hyperparameters.get(key) != value
                for key, value in run["hyperparameters"].items()
            )
        ):
            continue
        return {
            **run,
            "model": model_name,
            "validation_metrics": json.loads(record["validation_metrics"]),
            "record": record,
        }
    return None


def run_planned_runs(
    runs,
    settings,
    model_name,
    environment,
    image_dir,
    splits_csv,
    resume,
    completed_records,
):
    results = []
    for run in runs:
        result = (
            find_completed_result(
                run,
                completed_records,
                model_name,
                environment,
                settings["max_epochs"],
            )
            if resume
            else None
        )
        if result is None:
            result = run_one(
                run,
                settings,
                model_name=model_name,
                environment=environment,
                image_dir=image_dir,
                splits_csv=splits_csv,
            )
        else:
            print(f"Reusing completed run: {run['name']}")
        results.append(result)
    return results


def build_experiment_model(model_name, config, hyperparameters):
    input_shape = tuple(config["preprocessing"]["image_size"])
    num_classes = len(config["class_names"])
    model_config = config["model"]

    if model_name == "logistic_regression":
        return build_logistic_regression(
            input_shape,
            num_classes,
            l2_reg=hyperparameters["l2_reg"],
        )
    if model_name == "mlp":
        return build_mlp_classifier(
            input_shape,
            num_classes,
            hidden_units=hyperparameters["hidden_units"],
            dropout_rate=model_config["dropout"],
            downscale_size=model_config["downscale_size"],
        )
    if model_name == "simple_cnn":
        return build_simple_cnn(
            input_shape,
            num_classes,
            dropout_rate=model_config["dropout_rate"],
            filters=tuple(hyperparameters["filters"]),
        )
    if model_name == "resnet50":
        return build_resnet50_classifier(
            input_shape,
            num_classes,
            dropout_rate=hyperparameters["dropout_rate"],
        )
    if model_name == "resnet50_finetune":
        base_model = tf.keras.applications.ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape,
        )
        return build_ResNet50_finetune(
            base_model,
            input_shape,
            num_classes,
            num_unfreez_layer=hyperparameters["unfreeze_layers"],
            dropout_rate=hyperparameters["dropout_rate"],
        )
    raise ValueError(f"{model_name} does not have a trainable model")


def run_one(
    run,
    settings,
    model_name="simple_cnn",
    environment="local",
    image_dir=None,
    splits_csv=None,
):
    config = load_data_config(
        model_name=model_name,
        environment=environment,
        image_dir_override=image_dir,
        splits_csv_override=splits_csv,
    )
    hyperparameters = run["hyperparameters"]
    seed = run["seed"]
    config["seed"] = seed

    model = None
    train_ds = None
    validation_ds = None
    history = None
    plot_path = ""
    started = time.perf_counter()

    if model_name == "majority":
        split_table = load_splits(config["split"]["splits_csv"])
        train_labels = split_table.loc[
            split_table["split"] == "train", "label"
        ]
        validation_labels = split_table.loc[
            split_table["split"] == "val", "label"
        ]
        majority_class = find_majority_class(train_labels)
        majority_index = get_class_idx(majority_class, config["class_names"])
        predictions = predict_constant(majority_index, len(validation_labels))
        validation_metrics = evaluate_predictions(
            validation_labels, predictions, config["class_names"]
        )
        training_metrics = {
            "majority_class": majority_class,
            "training_samples": int(len(train_labels)),
        }
        parameter_count = 0
    else:
        config["pipeline"]["batch_size"] = hyperparameters["batch_size"]
        config["training"]["learning_rate"] = hyperparameters["learning_rate"]
        config["training"]["epochs"] = settings["max_epochs"]
        train_ds, validation_ds, _, class_names, class_weights = (
            get_datasets(config)
        )
        tf.keras.utils.set_random_seed(seed)
        model = build_experiment_model(
            model_name, config, hyperparameters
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

        history = model.fit(train_ds, **fit_kwargs)
        validation_metrics = evaluate_tf_model(
            model, validation_ds, class_names
        )
        best_epoch = int(np.argmin(history.history["val_loss"]))
        validation_metrics["loss"] = float(
            history.history["val_loss"][best_epoch]
        )
        training_metrics = {
            metric: float(history.history[metric][-1])
            for metric in ("loss", "accuracy")
            if metric in history.history
        }
        parameter_count = model.count_params()

    training_time = time.perf_counter() - started
    run_id = uuid.uuid4().hex[:12]
    logged_hyperparameters = {
        **hyperparameters,
        "model_config": config["model"],
        "preprocessing": config["preprocessing"]["mode"],
        "imbalance": config["imbalance"]["method"],
        "pipeline_cache": config["pipeline"]["cache"],
        "environment": environment,
        "accelerator": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
    }
    if model_name != "majority":
        logged_hyperparameters["epochs_requested"] = settings["max_epochs"]
    if history is not None:
        PLOT_DIR.mkdir(parents=True, exist_ok=True)
        plot_path = PLOT_DIR / plot_filename(run_id, run["name"])
        plot_run = {**run, "hyperparameters": logged_hyperparameters}
        plot_learning_curves(
            history,
            plot_path,
            plot_title(model_name, plot_run),
        )

    record = {
        "run_id": run_id,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "author": os.environ.get("GIT_AUTHOR_NAME") or getpass.getuser(),
        "model": model_name,
        "study": run["study"],
        "hyperparameters": json.dumps(logged_hyperparameters, sort_keys=True),
        "seed": seed,
        "training_time_seconds": round(training_time, 3),
        "parameter_count": parameter_count,
        "training_metrics": json.dumps(training_metrics, sort_keys=True),
        "validation_metrics": json.dumps(validation_metrics, sort_keys=True),
        "learning_curve_path": (
            plot_path.relative_to(ROOT).as_posix() if plot_path else ""
        ),
    }
    append_run(record)
    result = {
        **run,
        "model": model_name,
        "validation_metrics": validation_metrics,
        "record": record,
    }
    if model is not None:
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


def selected_models(model_name, study):
    if model_name == "all":
        if study != "reference":
            raise ValueError("--model all is only supported with --study reference")
        return MODEL_NAMES
    if model_name not in MODEL_CONFIG_FILES:
        raise ValueError(f"Unknown model: {model_name}")
    if model_name == "majority" and study != "reference":
        raise ValueError("The majority baseline supports only --study reference")
    return (model_name,)


def study_factor(settings, study, model_name):
    if study == "architecture":
        return settings["sweeps"]["architecture"][model_name]["parameter"]
    return STUDY_FACTORS[study]


def run_study(
    study,
    settings,
    environment,
    image_dir,
    splits_csv,
    model_name,
    resume=False,
):
    models = selected_models(model_name, study)
    if len(models) > 1:
        for selected_model in models:
            run_study(
                study,
                settings,
                environment,
                image_dir,
                splits_csv,
                selected_model,
                resume=resume,
            )
        return

    model_name = models[0]
    completed_records = read_run_log() if resume else []
    if study == "all":
        selected = model_reference(settings, model_name)
        for one_factor_study in STUDIES:
            results = run_planned_runs(
                build_run_plan(
                    settings, one_factor_study, model_name=model_name
                ),
                settings,
                model_name,
                environment,
                image_dir,
                splits_csv,
                resume,
                completed_records,
            )
            best = best_validation_run(results)
            factor = study_factor(settings, one_factor_study, model_name)
            selected[factor] = best["hyperparameters"][factor]
            print(
                f"Selected {factor}={selected[factor]} "
                f"from validation macro-F1 "
                f"{best['validation_metrics']['macro_f1']:.4f}"
            )
        final_results = run_planned_runs(
            build_run_plan(
                settings,
                "final-seeds",
                selected,
                model_name=model_name,
            ),
            settings,
            model_name,
            environment,
            image_dir,
            splits_csv,
            resume,
            completed_records,
        )
        print_seed_summary(final_results)
        return

    results = run_planned_runs(
        build_run_plan(settings, study, model_name=model_name),
        settings,
        model_name,
        environment,
        image_dir,
        splits_csv,
        resume,
        completed_records,
    )
    if study == "final-seeds":
        print_seed_summary(results)
    elif study == "reference":
        print(
            f"Validation macro-F1: "
            f"{results[0]['validation_metrics']['macro_f1']:.4f}"
        )
    else:
        best = best_validation_run(results)
        print(
            f"Best validation macro-F1: "
            f"{best['validation_metrics']['macro_f1']:.4f}; "
            f"hyperparameters: {best['hyperparameters']}"
        )


def print_plan(study, settings, model_name):
    models = selected_models(model_name, study)
    for selected_model in models:
        if len(models) > 1:
            print(f"Model: {selected_model}")
        if study == "all":
            for one_factor_study in STUDIES:
                for run in build_run_plan(
                    settings, one_factor_study, model_name=selected_model
                ):
                    print(run)
            print(
                "Then: three final-seed runs using per-factor "
                "validation winners."
            )
            continue
        for run in build_run_plan(
            settings, study, model_name=selected_model
        ):
            print(run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="simple_cnn",
        choices=(*MODEL_NAMES, "all"),
        help="model to run; all is supported for reference runs only",
    )
    parser.add_argument(
        "--study",
        required=True,
        choices=(*STUDIES, "reference", "final-seeds", "all"),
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
        "--reference-batch-size",
        type=int,
        help="override the reference batch size for this study",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="stop if TensorFlow cannot see a GPU",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed matching runs in an all-study",
    )
    args = parser.parse_args(argv)
    if args.resume and args.study != "all":
        parser.error("--resume is supported only with --study all")
    settings = load_experiment_settings()
    if args.reference_batch_size is not None:
        if args.reference_batch_size < 1:
            parser.error("--reference-batch-size must be positive")
        settings["reference"]["batch_size"] = args.reference_batch_size
    if args.dry_run:
        print_plan(args.study, settings, args.model)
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
        args.model,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
