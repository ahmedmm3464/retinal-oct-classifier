"""Runner for controlled ablation studies, Model C block-5 fine-tuning, and saving final .keras checkpoints."""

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

import numpy as np
import tensorflow as tf
import yaml

from experiments.runner import (
    LOG_PATH,
    PLOT_DIR,
    append_run,
    image_shape,
    make_optimizer,
    plot_filename,
    plot_learning_curves,
    plot_title,
)
from src.data import get_datasets
from src.evaluate import evaluate_tf_model
from src.models import (
    build_ResNet50_finetune,
    build_logistic_regression,
    build_mlp_classifier,
    build_resnet50_classifier,
    build_simple_cnn,
)


ROOT = Path(__file__).resolve().parents[1]
ABLATION_SUMMARY_PATH = ROOT / "experiments" / "ablation_summary.csv"

ABLATION_CONFIGS = (
    "configs/ablation_01_no_dropout.yaml",
    "configs/ablation_01_with_dropout.yaml",
    "configs/ablation_02_no_augmentation.yaml",
    "configs/ablation_02_with_augmentation.yaml",
    "configs/ablation_03_imbalance_none.yaml",
    "configs/ablation_03_imbalance_class_weights.yaml",
    "configs/ablation_03_imbalance_oversample.yaml",
    "configs/ablation_04_resnet50_frozen.yaml",
    "configs/ablation_04_resnet50_finetune_block5.yaml",
)
FINAL_3SEEDS_CONFIG = "configs/final_model_3seeds.yaml"

ABLATION_SUMMARY_FIELDS = [
    "run_id",
    "date",
    "experiment_name",
    "ablation_group",
    "ablation_variant",
    "model",
    "seed",
    "parameter_count",
    "training_time_seconds",
    "val_accuracy",
    "val_balanced_accuracy",
    "val_macro_f1",
    "val_macro_roc_auc",
    "recall_CNV",
    "recall_DME",
    "recall_DRUSEN",
    "recall_NORMAL",
    "saved_model_path",
]


def load_yaml_config(path):
    """Read a YAML configuration file into a dictionary."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_runtime_config(
    raw_config,
    environment="local",
    image_dir_override=None,
    splits_csv_override=None,
    epochs_override=None,
    train_fraction_override=None,
    val_fraction_override=None,
):
    """Normalize paths and apply CLI overrides without mutating the input dict."""
    cfg = deepcopy(raw_config)
    env = environment.lower()
    if env not in ("local", "colab"):
        raise ValueError(f"Unknown environment: {environment}")

    cfg["preprocessing"]["image_size"] = image_shape(cfg["preprocessing"]["image_size"])
    dataset = cfg["dataset"]
    dataset["environment"] = env.capitalize()

    image_dir = image_dir_override
    if image_dir is None:
        image_dir = dataset["image_dir_colab"] if env == "colab" else dataset["image_dir"]
    if isinstance(image_dir, dict):
        image_dir = {k.lower(): v for k, v in image_dir.items()}[env]
    img_path = Path(image_dir)
    if not img_path.is_absolute():
        img_path = ROOT / img_path
    dataset["image_dir"] = str(img_path)
    if env == "colab":
        dataset["image_dir_colab"] = str(img_path)

    splits_csv = splits_csv_override or cfg["split"]["splits_csv"]
    if isinstance(splits_csv, dict):
        splits_csv = {k.lower(): v for k, v in splits_csv.items()}[env]
    splits_path = Path(splits_csv)
    if not splits_path.is_absolute():
        splits_path = ROOT / splits_path
    cfg["split"]["splits_csv"] = str(splits_path)

    if epochs_override is not None:
        cfg["training"]["epochs"] = int(epochs_override)
    if train_fraction_override is not None:
        cfg["subset"]["train_fraction"] = float(train_fraction_override)
    if val_fraction_override is not None:
        cfg["subset"]["val_fraction"] = float(val_fraction_override)

    return cfg


def _warm_start_classifier_head(target_model, warm_start_path):
    """Copy trained Dense head weights from a saved frozen ResNet-50 model if available."""
    src_path = Path(warm_start_path)
    if not src_path.is_absolute():
        src_path = ROOT / src_path
    if not src_path.exists():
        return False

    prior_model = tf.keras.models.load_model(src_path, compile=False)
    prior_dense = [l for l in prior_model.layers if isinstance(l, tf.keras.layers.Dense)]
    target_dense = [l for l in target_model.layers if isinstance(l, tf.keras.layers.Dense)]
    copied = False
    if len(prior_dense) == len(target_dense) and prior_dense:
        for src_l, dst_l in zip(prior_dense, target_dense):
            if [w.shape for w in src_l.get_weights()] == [w.shape for w in dst_l.get_weights()]:
                dst_l.set_weights(src_l.get_weights())
                copied = True
    del prior_model
    return copied


def build_model_from_config(cfg, imagenet_weights="imagenet"):
    """Instantiate a Keras model matching the YAML configuration."""
    input_shape = tuple(cfg["preprocessing"]["image_size"])
    num_classes = len(cfg["class_names"])
    m_cfg = cfg["model"]
    raw_name = m_cfg["name"].lower()

    if raw_name == "logistic_regression":
        return build_logistic_regression(
            input_shape=input_shape,
            num_classes=num_classes,
            l2_reg=float(m_cfg.get("l2_reg", 1e-4)),
        ), "logistic_regression"

    if raw_name == "mlp":
        return build_mlp_classifier(
            input_shape=input_shape,
            num_classes=num_classes,
            hidden_units=int(m_cfg.get("hidden_units", 128)),
            dropout_rate=float(m_cfg.get("dropout", m_cfg.get("dropout_rate", 0.3))),
            downscale_size=int(m_cfg.get("downscale_size", 64)),
        ), "mlp"

    if raw_name == "simple_cnn":
        return build_simple_cnn(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=float(m_cfg.get("dropout_rate", 0.3)),
            filters=tuple(m_cfg.get("filters", [32, 64, 128])),
        ), "simple_cnn"

    if raw_name == "resnet50":
        unfreeze = int(m_cfg.get("unfreeze_layers", 0))
        dropout_rate = float(m_cfg.get("dropout_rate", 0.3))
        if unfreeze <= 0:
            if imagenet_weights == "imagenet":
                model = build_resnet50_classifier(
                    input_shape=input_shape,
                    num_classes=num_classes,
                    dropout_rate=dropout_rate,
                )
            else:
                base = tf.keras.applications.ResNet50(
                    weights=imagenet_weights,
                    include_top=False,
                    input_shape=input_shape,
                )
                base.trainable = False
                from src.models import build_classifier_head
                model = build_classifier_head(base, input_shape, num_classes, dropout_rate=dropout_rate)
            return model, "resnet50"

        base = tf.keras.applications.ResNet50(
            weights=imagenet_weights,
            include_top=False,
            input_shape=input_shape,
        )
        model = build_ResNet50_finetune(
            base_model=base,
            input_shape=input_shape,
            num_classes=num_classes,
            num_unfreez_layer=unfreeze,
            dropout_rate=dropout_rate,
        )
        warm_start = m_cfg.get("warm_start_model_path")
        if warm_start:
            if _warm_start_classifier_head(model, warm_start):
                print(f"Warm-started classifier head weights from {warm_start}")
        return model, "resnet50_finetune"

    raise ValueError(f"Unsupported model name: {m_cfg['name']!r}")


def save_model_with_sidecar(model, model_path, cfg, validation_metrics, run_id):
    """Save Keras .keras checkpoint and Role-6 compatible .meta.json sidecar."""
    out_path = Path(model_path)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)

    img_size = cfg["preprocessing"]["image_size"][:2]
    sidecar_payload = {
        "run_id": run_id,
        "experiment_name": cfg.get("experiment_name", out_path.stem),
        "model_name": cfg["model"]["name"],
        "seed": int(cfg["seed"]),
        "image_size": [int(img_size[0]), int(img_size[1])],
        "mode": str(cfg["preprocessing"]["mode"]),
        "class_names": list(cfg["class_names"]),
        "parameter_count": int(model.count_params()),
        "validation_macro_f1": float(validation_metrics["macro_f1"]),
        "validation_accuracy": float(validation_metrics["accuracy"]),
    }
    sidecar_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(sidecar_payload, f, indent=2)
    return out_path, sidecar_path


def append_ablation_summary(row, summary_path=ABLATION_SUMMARY_PATH):
    """Append one completed ablation or final-model run to experiments/ablation_summary.csv."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not summary_path.exists() or summary_path.stat().st_size == 0
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATION_SUMMARY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def build_baseline_logistic_config():
    """Return a clean config for the validation-winning Logistic Regression baseline (64x64, lr=1e-4, Adam)."""
    return {
        "experiment_name": "logistic_regression_baseline",
        "ablation_group": "baseline",
        "ablation_variant": "logistic_regression_64x64",
        "seed": 42,
        "class_names": ["CNV", "DME", "DRUSEN", "NORMAL"],
        "dataset": {
            "kaggle_id": "paultimothymooney/kermany2018",
            "raw_dir": "data/raw",
            "image_dir": "data/raw/OCT2017",
            "image_dir_colab": "/content/OCT2017 ",
            "environment": "local",
        },
        "split": {
            "seed": 42,
            "n_folds": 20,
            "val_folds": 3,
            "test_folds": 3,
            "splits_csv": "data/splits.csv",
        },
        "preprocessing": {
            "image_size": [64, 64, 3],
            "mode": "rescale",
        },
        "subset": {"train_fraction": 1.0, "val_fraction": 1.0},
        "imbalance": {"method": "class_weights"},
        "pipeline": {"batch_size": 32, "cache": True, "shuffle_buffer": 2048},
        "augmentation": {
            "enabled": False,
            "horizontal_flip": False,
            "rotation": 0.0,
            "zoom": 0.0,
        },
        "model": {"name": "logistic_regression", "l2_reg": 0.0001},
        "training": {
            "optimizer": "adam",
            "learning_rate": 0.0001,
            "epochs": 10,
            "early_stopping": {
                "enabled": True,
                "monitor": "val_loss",
                "patience": 3,
                "restore_best_weights": True,
            },
        },
        "outputs": {
            "model_path": "models/logistic_regression_baseline.keras",
            "log_csv": "experiments/experiment_log.csv",
        },
    }


def expand_suite_jobs(suite=None, config_paths=None):
    """Expand CLI --suite and/or --config flags into an ordered list of job dicts."""
    jobs = []

    def _add_single_cfg(raw_cfg, source_label):
        if "seeds" in raw_cfg and isinstance(raw_cfg["seeds"], list):
            template = raw_cfg.get("outputs", {}).get(
                "seed_model_template", "models/final_simple_cnn_seed{seed}.keras"
            )
            for s in raw_cfg["seeds"]:
                c_copy = deepcopy(raw_cfg)
                c_copy["seed"] = int(s)
                c_copy["experiment_name"] = f"{raw_cfg['experiment_name']}_seed{s}"
                c_copy["ablation_group"] = "final_3seeds"
                c_copy["ablation_variant"] = f"seed_{s}"
                c_copy.setdefault("outputs", {})["model_path"] = template.format(seed=s)
                jobs.append({"source": source_label, "study": "final-seeds", "config": c_copy})
        else:
            study_tag = (
                f"ablation-{raw_cfg['ablation_group']}"
                if "ablation_group" in raw_cfg
                else raw_cfg.get("experiment_name", "custom")
            )
            jobs.append({"source": source_label, "study": study_tag, "config": raw_cfg})

    if suite in ("baseline-logistic", "all"):
        _add_single_cfg(build_baseline_logistic_config(), "builtin:logistic_regression_baseline")

    if suite in ("ablations", "all"):
        for rel_path in ABLATION_CONFIGS:
            _add_single_cfg(load_yaml_config(rel_path), rel_path)

    if suite in ("final-3seeds", "all"):
        _add_single_cfg(load_yaml_config(FINAL_3SEEDS_CONFIG), FINAL_3SEEDS_CONFIG)

    for custom_path in config_paths or ():
        _add_single_cfg(load_yaml_config(custom_path), custom_path)

    return jobs


def execute_job(
    job,
    environment="local",
    image_dir=None,
    splits_csv=None,
    epochs_override=None,
    train_fraction_override=None,
    val_fraction_override=None,
    resume=False,
    log_path=LOG_PATH,
    plot_dir=PLOT_DIR,
    summary_path=ABLATION_SUMMARY_PATH,
    imagenet_weights="imagenet",
):
    """Train one configured model, save .keras + .meta.json, and log validation metrics."""
    cfg = resolve_runtime_config(
        job["config"],
        environment=environment,
        image_dir_override=image_dir,
        splits_csv_override=splits_csv,
        epochs_override=epochs_override,
        train_fraction_override=train_fraction_override,
        val_fraction_override=val_fraction_override,
    )
    out_model_rel = cfg.get("outputs", {}).get(
        "model_path", f"models/{cfg['experiment_name']}.keras"
    )
    out_model_abs = Path(out_model_rel) if Path(out_model_rel).is_absolute() else ROOT / out_model_rel
    sidecar_abs = out_model_abs.with_suffix(out_model_abs.suffix + ".meta.json")

    if resume and out_model_abs.exists() and sidecar_abs.is_file():
        with open(sidecar_abs, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print(
            f"[RESUME] Skipping {cfg['experiment_name']} (existing checkpoint {out_model_rel}, "
            f"val_macro_f1={meta.get('validation_macro_f1')})"
        )
        return {"skipped": True, "model_path": str(out_model_abs), "metadata": meta}

    img_dir_check = Path(cfg["dataset"]["image_dir"])
    if not img_dir_check.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {img_dir_check}")

    seed = int(cfg["seed"])
    tf.keras.utils.set_random_seed(seed)
    train_ds, val_ds, _, class_names, class_weights = get_datasets(cfg)

    tf.keras.utils.set_random_seed(seed)
    model, canonical_model_name = build_model_from_config(cfg, imagenet_weights=imagenet_weights)

    t_cfg = cfg["training"]
    opt_name = t_cfg.get("optimizer", "adam")
    lr = float(t_cfg["learning_rate"])
    epochs = int(t_cfg["epochs"])

    model.compile(
        optimizer=make_optimizer(opt_name, lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = []
    es_cfg = t_cfg.get("early_stopping", cfg.get("early_stopping", {"enabled": True, "patience": 3}))
    if es_cfg.get("enabled", True):
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor=es_cfg.get("monitor", "val_loss"),
                patience=int(es_cfg.get("patience", 3)),
                restore_best_weights=bool(es_cfg.get("restore_best_weights", True)),
            )
        )

    fit_kwargs = {
        "validation_data": val_ds,
        "epochs": epochs,
        "callbacks": callbacks,
        "shuffle": False,
        "verbose": 2,
    }
    if class_weights is not None:
        fit_kwargs["class_weight"] = class_weights

    print(f"=== Running {cfg['experiment_name']} (seed={seed}, epochs={epochs}) ===")
    started = time.perf_counter()
    history = model.fit(train_ds, **fit_kwargs)
    training_time = time.perf_counter() - started

    val_metrics = evaluate_tf_model(model, val_ds, class_names)
    best_epoch = int(np.argmin(history.history["val_loss"]))
    val_metrics["loss"] = float(history.history["val_loss"][best_epoch])
    train_metrics = {
        m: float(history.history[m][-1])
        for m in ("loss", "accuracy")
        if m in history.history
    }
    param_count = int(model.count_params())

    run_id = uuid.uuid4().hex[:12]
    saved_path, sidecar_path = save_model_with_sidecar(
        model=model,
        model_path=out_model_abs,
        cfg=cfg,
        validation_metrics=val_metrics,
        run_id=run_id,
    )

    logged_hyperparameters = {
        "experiment_name": cfg["experiment_name"],
        "ablation_group": cfg.get("ablation_group", ""),
        "ablation_variant": cfg.get("ablation_variant", ""),
        "learning_rate": lr,
        "batch_size": cfg["pipeline"]["batch_size"],
        "optimizer": opt_name,
        "epochs_requested": epochs,
        "augmentation_enabled": bool(cfg["augmentation"]["enabled"]),
        "imbalance": cfg["imbalance"]["method"],
        "preprocessing": cfg["preprocessing"]["mode"],
        "model_config": cfg["model"],
        "saved_model_path": saved_path.relative_to(ROOT).as_posix() if saved_path.is_relative_to(ROOT) else str(saved_path),
        "environment": environment.lower(),
        "accelerator": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
    }

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    curve_file = plot_dir / plot_filename(run_id, cfg["experiment_name"])
    plot_run = {
        "study": job["study"],
        "seed": seed,
        "hyperparameters": logged_hyperparameters,
    }
    plot_learning_curves(history, curve_file, plot_title(canonical_model_name, plot_run))

    record = {
        "run_id": run_id,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "author": os.environ.get("GIT_AUTHOR_NAME") or getpass.getuser(),
        "model": canonical_model_name,
        "study": job["study"],
        "hyperparameters": json.dumps(logged_hyperparameters, sort_keys=True),
        "seed": seed,
        "training_time_seconds": round(training_time, 3),
        "parameter_count": param_count,
        "training_metrics": json.dumps(train_metrics, sort_keys=True),
        "validation_metrics": json.dumps(val_metrics, sort_keys=True),
        "learning_curve_path": (
            curve_file.relative_to(ROOT).as_posix()
            if curve_file.is_relative_to(ROOT)
            else str(curve_file)
        ),
    }
    log_file = Path(log_path)
    if log_file.is_file() and log_file.stat().st_size > 0:
        with open(log_file, "rb+") as lf:
            lf.seek(-1, os.SEEK_END)
            if lf.read(1) != b"\n":
                lf.write(b"\n")
    append_run(record, log_file)

    summary_row = {
        "run_id": run_id,
        "date": record["date"],
        "experiment_name": cfg["experiment_name"],
        "ablation_group": cfg.get("ablation_group", job["study"]),
        "ablation_variant": cfg.get("ablation_variant", cfg["experiment_name"]),
        "model": canonical_model_name,
        "seed": seed,
        "parameter_count": param_count,
        "training_time_seconds": record["training_time_seconds"],
        "val_accuracy": round(val_metrics["accuracy"], 6),
        "val_balanced_accuracy": round(val_metrics["balanced_accuracy"], 6),
        "val_macro_f1": round(val_metrics["macro_f1"], 6),
        "val_macro_roc_auc": (
            round(val_metrics["macro_roc_auc"], 6)
            if val_metrics.get("macro_roc_auc") is not None
            else ""
        ),
        "recall_CNV": round(val_metrics["per_class"]["CNV"]["recall"], 6),
        "recall_DME": round(val_metrics["per_class"]["DME"]["recall"], 6),
        "recall_DRUSEN": round(val_metrics["per_class"]["DRUSEN"]["recall"], 6),
        "recall_NORMAL": round(val_metrics["per_class"]["NORMAL"]["recall"], 6),
        "saved_model_path": logged_hyperparameters["saved_model_path"],
    }
    append_ablation_summary(summary_row, Path(summary_path))

    print(
        f"Completed {cfg['experiment_name']} -> Val Acc: {val_metrics['accuracy']:.4f} | "
        f"Val Macro-F1: {val_metrics['macro_f1']:.4f} | Saved: {saved_path}"
    )

    del model, train_ds, val_ds
    tf.keras.backend.clear_session()
    return {
        "skipped": False,
        "run_id": run_id,
        "experiment_name": cfg["experiment_name"],
        "study": job["study"],
        "seed": seed,
        "model_path": str(saved_path),
        "sidecar_path": str(sidecar_path),
        "validation_metrics": val_metrics,
    }


def print_three_seed_summary(results):
    """Print Mean ± Std across completed 3-seed final model runs."""
    seed_runs = [
        r for r in results
        if not r.get("skipped") and r.get("study") == "final-seeds"
    ]
    if len(seed_runs) >= 2:
        print("\n=== 3-Seed Final Model Validation Summary (Mean ± Std) ===")
        for metric in ("accuracy", "balanced_accuracy", "macro_f1", "macro_roc_auc"):
            vals = [
                r["validation_metrics"][metric]
                for r in seed_runs
                if r["validation_metrics"].get(metric) is not None
            ]
            if len(vals) >= 2:
                print(f"  {metric}: {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}")


def main(argv=None):
    """CLI entry point for controlled ablations, Model C fine-tuning, and 3-seed checkpoint saving."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("baseline-logistic", "ablations", "final-3seeds", "all"),
        help="Predefined experiment suite to run.",
    )
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help="Path to one or more YAML config files to run.",
    )
    parser.add_argument(
        "--environment",
        choices=("local", "colab"),
        default="local",
        help="Runtime dataset environment.",
    )
    parser.add_argument("--image-dir", help="Override dataset image root directory.")
    parser.add_argument("--splits-csv", help="Override splits.csv path.")
    parser.add_argument("--epochs", type=int, help="Override training epochs.")
    parser.add_argument("--train-fraction", type=float, help="Override subset.train_fraction.")
    parser.add_argument("--val-fraction", type=float, help="Override subset.val_fraction.")
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Abort if TensorFlow cannot detect a GPU accelerator.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip runs whose target .keras and .meta.json checkpoint already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List planned jobs and target checkpoints without training.",
    )
    args = parser.parse_args(argv)

    if not args.suite and not args.config:
        parser.error("Provide --suite and/or at least one --config YAML file.")

    jobs = expand_suite_jobs(suite=args.suite, config_paths=args.config)
    if args.dry_run:
        for idx, job in enumerate(jobs, start=1):
            c = job["config"]
            out_m = c.get("outputs", {}).get("model_path", f"models/{c['experiment_name']}.keras")
            print(
                f"[{idx}/{len(jobs)}] {c['experiment_name']} | study={job['study']} | "
                f"model={c['model']['name']} | seed={c['seed']} | out={out_m}"
            )
        return jobs

    gpus = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not gpus:
        raise RuntimeError("GPU requested via --require-gpu, but TensorFlow sees no GPU.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("TensorFlow accelerator:", ", ".join(d.name for d in gpus) or "CPU")

    results = []
    for job in jobs:
        res = execute_job(
            job,
            environment=args.environment,
            image_dir=args.image_dir,
            splits_csv=args.splits_csv,
            epochs_override=args.epochs,
            train_fraction_override=args.train_fraction,
            val_fraction_override=args.val_fraction,
            resume=args.resume,
        )
        results.append(res)

    print_three_seed_summary(results)
    return results


if __name__ == "__main__":
    main()
