"""Evaluation, plotting, error analysis, and test-set CLI for the retinal OCT classifier."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from PIL import Image
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

from src.data import load_image, load_splits, prepare_image


DEFAULT_CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]
DEFAULT_IMAGE_SIZE = (224, 224)
DEFAULT_PREPROCESSING_MODE = "rescale"


def _normalize_image_size(image_size):
    """Convert int, (H, W), or (H, W, C) image size into an (H, W) int tuple."""
    if isinstance(image_size, int):
        return (int(image_size), int(image_size))
    if isinstance(image_size, (list, tuple)) and len(image_size) >= 2:
        return (int(image_size[0]), int(image_size[1]))
    raise ValueError(f"Invalid image_size: {image_size!r}")


def _to_class_indices(y, class_names=None):
    """Convert 1D integer/string labels or 2D one-hot/prob arrays to 1D class indices."""
    arr = np.asarray(y)
    if arr.ndim == 2:
        return np.argmax(arr, axis=1).astype(np.int64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D labels, got shape {arr.shape}")
    if arr.dtype.kind in {"U", "O", "S"}:
        if class_names is None:
            raise ValueError("class_names is required when passing string labels")
        name_to_idx = {name: idx for idx, name in enumerate(class_names)}
        try:
            return np.array([name_to_idx[val] for val in arr], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(
                f"Unknown label {exc.args[0]!r} not in {class_names}"
            ) from exc
    return arr.astype(np.int64)


def _extract_probabilities(y_pred, y_prob, num_classes):
    """Extract a validated (N, num_classes) float64 probability matrix or return None."""
    if y_prob is not None:
        prob_arr = np.asarray(y_prob, dtype=np.float64)
        if prob_arr.ndim != 2 or prob_arr.shape[1] != num_classes:
            raise ValueError(
                f"Expected y_prob shape (N, {num_classes}), got {prob_arr.shape}"
            )
        return prob_arr

    pred_arr = np.asarray(y_pred)
    if (
        pred_arr.ndim == 2
        and pred_arr.shape[1] == num_classes
        and np.issubdtype(pred_arr.dtype, np.floating)
    ):
        return pred_arr.astype(np.float64)
    return None


def _normalize_probabilities(y_prob):
    """Ensure rows of y_prob are finite probabilities summing to 1."""
    probs = np.asarray(y_prob, dtype=np.float64)
    if np.any(probs < 0.0) or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        probs = tf.nn.softmax(probs, axis=-1).numpy().astype(np.float64)
    return probs


def compute_roc_auc(y_true_idx, y_prob, class_names):
    """Compute one-vs-rest macro and per-class ROC-AUC scores."""
    num_classes = len(class_names)
    probs = _normalize_probabilities(y_prob)
    y_true_onehot = np.eye(num_classes, dtype=np.int64)[y_true_idx]

    per_class_auc = {}
    valid_aucs = []
    for idx, name in enumerate(class_names):
        col = y_true_onehot[:, idx]
        if len(np.unique(col)) < 2:
            per_class_auc[name] = None
        else:
            score = float(roc_auc_score(col, probs[:, idx]))
            per_class_auc[name] = score
            valid_aucs.append(score)

    if len(valid_aucs) == num_classes:
        macro_auc = float(
            roc_auc_score(
                y_true_onehot,
                probs,
                average="macro",
                multi_class="ovr",
            )
        )
    elif valid_aucs:
        macro_auc = float(np.mean(valid_aucs))
    else:
        macro_auc = None

    return {
        "macro_roc_auc": macro_auc,
        "per_class_roc_auc": per_class_auc,
    }


def evaluate_predictions(y_true, y_pred, class_names, y_prob=None):
    """Compute classification metrics (including OvR ROC-AUC when probs are given)."""
    y_true_idx = _to_class_indices(y_true, class_names)
    y_pred_idx = _to_class_indices(y_pred, class_names)

    if len(y_true_idx) == 0:
        raise ValueError("Cannot evaluate on empty labels")
    if len(y_true_idx) != len(y_pred_idx):
        raise ValueError(
            f"Length mismatch: y_true ({len(y_true_idx)}) != y_pred ({len(y_pred_idx)})"
        )

    labels = list(range(len(class_names)))
    report = classification_report(
        y_true_idx,
        y_pred_idx,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=labels).tolist()
    per_class = {
        name: {
            metric_name: float(metric_val)
            for metric_name, metric_val in report[name].items()
        }
        for name in class_names
    }

    prob_arr = _extract_probabilities(y_pred, y_prob, len(class_names))
    if prob_arr is not None:
        if len(prob_arr) != len(y_true_idx):
            raise ValueError(
                f"Length mismatch: y_true ({len(y_true_idx)}) != y_prob ({len(prob_arr)})"
            )
        roc_metrics = compute_roc_auc(y_true_idx, prob_arr, class_names)
    else:
        roc_metrics = {
            "macro_roc_auc": None,
            "per_class_roc_auc": {name: None for name in class_names},
        }

    return {
        "accuracy": float(report["accuracy"]),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_idx, y_pred_idx)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_roc_auc": roc_metrics["macro_roc_auc"],
        "per_class": per_class,
        "per_class_roc_auc": roc_metrics["per_class_roc_auc"],
        "confusion_matrix": cm,
    }


def collect_tf_predictions(model, dataset):
    """Run batched inference on a tf.data.Dataset and return (y_true, y_prob)."""
    y_true_batches = []
    y_prob_batches = []

    for images, labels in dataset:
        preds = model(images, training=False)
        y_true_batches.append(labels.numpy())
        y_prob_batches.append(preds.numpy())

    if not y_true_batches:
        raise ValueError("Cannot evaluate on an empty dataset")

    y_true = np.concatenate(y_true_batches, axis=0)
    y_prob = _normalize_probabilities(np.concatenate(y_prob_batches, axis=0))
    return y_true, y_prob


def evaluate_tf_model(model, dataset, class_names):
    """Evaluate a TensorFlow/Keras model on a dataset and return full metrics."""
    y_true, y_prob = collect_tf_predictions(model, dataset)
    return evaluate_predictions(y_true, y_prob, class_names, y_prob=y_prob)


def save_metrics(metrics, output_path):
    """Write evaluation metrics dictionary to a JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return path


def plot_confusion_matrix(
    cm,
    class_names,
    output_path,
    title="Confusion Matrix",
    normalize=False,
):
    """Plot and save a labeled confusion matrix heatmap PNG."""
    cm_arr = np.asarray(cm, dtype=np.float64)
    if cm_arr.shape != (len(class_names), len(class_names)):
        raise ValueError(
            f"Expected confusion matrix shape {(len(class_names), len(class_names))}, "
            f"got {cm_arr.shape}"
        )

    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        display_arr = np.divide(
            cm_arr,
            row_sums,
            out=np.zeros_like(cm_arr),
            where=row_sums != 0,
        )
    else:
        display_arr = cm_arr

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(display_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set(
        xticks=ticks,
        yticks=ticks,
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    threshold = display_arr.max() / 2.0 if display_arr.size else 0.0
    for i in range(display_arr.shape[0]):
        for j in range(display_arr.shape[1]):
            text = f"{display_arr[i, j]:.2f}" if normalize else f"{int(cm_arr[i, j])}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if display_arr[i, j] > threshold else "black",
                fontsize=10,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roc_curves(
    y_true,
    y_prob,
    class_names,
    output_path,
    title="Multi-Class ROC Curves (One-vs-Rest)",
):
    """Plot and save per-class One-vs-Rest ROC curves and macro AUC PNG."""
    y_true_idx = _to_class_indices(y_true, class_names)
    probs = _normalize_probabilities(y_prob)
    if probs.shape != (len(y_true_idx), len(class_names)):
        raise ValueError(
            f"Expected y_prob shape {(len(y_true_idx), len(class_names))}, "
            f"got {probs.shape}"
        )

    y_true_onehot = np.eye(len(class_names), dtype=np.int64)[y_true_idx]
    roc_metrics = compute_roc_auc(y_true_idx, probs, class_names)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    for idx, name in enumerate(class_names):
        col = y_true_onehot[:, idx]
        auc_val = roc_metrics["per_class_roc_auc"][name]
        if len(np.unique(col)) < 2 or auc_val is None:
            ax.plot([], [], label=f"{name} (AUC = N/A)")
            continue
        fpr, tpr, _ = roc_curve(col, probs[:, idx])
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance (AUC = 0.5000)")
    macro_auc = roc_metrics["macro_roc_auc"]
    macro_text = f"{macro_auc:.4f}" if macro_auc is not None else "N/A"
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title}\nMacro OvR ROC-AUC = {macro_text}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _resolve_error_image_path(filepath, image_dir=None):
    """Resolve an image path directly or relative to image_dir."""
    candidate = Path(filepath)
    if candidate.is_file():
        return candidate
    if image_dir is not None:
        joined = Path(image_dir) / filepath
        if joined.is_file():
            return joined
    return candidate


def plot_error_grid(
    errors_df,
    output_path,
    image_dir=None,
    max_images=20,
    cols=5,
    title="Top Misclassified Test Samples",
):
    """Save a visual grid PNG of top misclassified samples with true/pred labels."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if errors_df is None or len(errors_df) == 0:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.axis("off")
        ax.text(0.5, 0.5, "No misclassified samples found.", ha="center", va="center")
        ax.set_title(title)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return path

    subset = errors_df.head(max_images).reset_index(drop=True)
    n_items = len(subset)
    cols = max(1, min(cols, n_items))
    rows = int(np.ceil(n_items / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx >= n_items:
            continue
        row = subset.iloc[idx]
        img_path = _resolve_error_image_path(row["filepath"], image_dir=image_dir)
        try:
            with Image.open(img_path) as img:
                ax.imshow(img.convert("L"), cmap="gray")
        except (OSError, ValueError):
            ax.text(
                0.5,
                0.5,
                f"Image unavailable\n{Path(row['filepath']).name}",
                ha="center",
                va="center",
                fontsize=8,
            )
        ax.set_title(
            f"True: {row['true_label']} | Pred: {row['pred_label']}\n"
            f"Conf: {float(row['confidence']):.3f}",
            fontsize=9,
        )

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def analyze_errors(
    y_true,
    y_prob,
    filepaths,
    class_names,
    top_k=20,
    output_csv=None,
    output_grid_path=None,
    image_dir=None,
    grid_cols=5,
):
    """Extract highest-confidence misclassified samples, export CSV, and save image grid."""
    y_true_idx = _to_class_indices(y_true, class_names)
    probs = _normalize_probabilities(y_prob)
    filepaths = list(filepaths)

    if len(filepaths) != len(y_true_idx):
        raise ValueError(
            f"Length mismatch: filepaths ({len(filepaths)}) != y_true ({len(y_true_idx)})"
        )
    if probs.shape != (len(y_true_idx), len(class_names)):
        raise ValueError(
            f"Expected y_prob shape {(len(y_true_idx), len(class_names))}, "
            f"got {probs.shape}"
        )

    y_pred_idx = np.argmax(probs, axis=1)
    misclassified_indices = np.where(y_pred_idx != y_true_idx)[0]

    records = []
    for idx in misclassified_indices:
        row_probs = probs[idx]
        pred_i = int(y_pred_idx[idx])
        true_i = int(y_true_idx[idx])
        prob_dict = {
            name: round(float(row_probs[c_idx]), 6)
            for c_idx, name in enumerate(class_names)
        }
        records.append(
            {
                "true_label": class_names[true_i],
                "pred_label": class_names[pred_i],
                "confidence": round(float(row_probs[pred_i]), 6),
                "probabilities": json.dumps(prob_dict, sort_keys=True),
                "filepath": str(filepaths[idx]),
            }
        )

    columns = ["true_label", "pred_label", "confidence", "probabilities", "filepath"]
    errors_df = pd.DataFrame(records, columns=columns)
    if not errors_df.empty:
        errors_df = errors_df.sort_values(
            by="confidence", ascending=False
        ).reset_index(drop=True)
        if top_k is not None:
            errors_df = errors_df.head(int(top_k)).reset_index(drop=True)

    if output_csv is not None:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        errors_df.to_csv(csv_path, index=False)

    if output_grid_path is not None:
        plot_error_grid(
            errors_df,
            output_path=output_grid_path,
            image_dir=image_dir,
            max_images=top_k if top_k is not None else len(errors_df),
            cols=grid_cols,
        )

    return errors_df


def build_eval_dataset(table, image_dir, image_size, mode, class_names, batch_size=32):
    """Build an unshuffled, unaugmented tf.data.Dataset preserving table row order."""
    if table.empty:
        raise ValueError("Evaluation split table is empty")

    size = _normalize_image_size(image_size)
    root = Path(image_dir)
    paths = [str(root / fp) for fp in table["filepath"]]
    indices = [class_names.index(label) for label in table["label"]]
    labels = tf.one_hot(indices, len(class_names))

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    dataset = dataset.map(
        lambda path, label: (load_image(path, size), label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.batch(batch_size)
    dataset = dataset.map(
        lambda images, lbls: (prepare_image(images, mode), lbls),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def evaluate_majority_baseline(splits_df, class_names, eval_split="test"):
    """Evaluate a constant majority-class baseline derived strictly from the train split."""
    train_labels = splits_df.loc[splits_df["split"] == "train", "label"]
    eval_labels = splits_df.loc[splits_df["split"] == eval_split, "label"]
    if train_labels.empty or eval_labels.empty:
        raise ValueError(f"Train or {eval_split} split is empty in splits table")

    majority_label = train_labels.value_counts().idxmax()
    majority_idx = class_names.index(majority_label)
    y_pred = np.full(len(eval_labels), majority_idx, dtype=np.int64)
    return evaluate_predictions(eval_labels.to_numpy(), y_pred, class_names)


def export_comparison_table(results_by_model, output_dir):
    """Export combined model comparison CSV and JSON summary into output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_name, metrics in results_by_model.items():
        row = {
            "model": model_name,
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "macro_recall": metrics["macro_recall"],
            "macro_roc_auc": metrics.get("macro_roc_auc"),
        }
        for cls_name, cls_stats in metrics["per_class"].items():
            row[f"f1_{cls_name}"] = cls_stats["f1-score"]
        rows.append(row)

    csv_path = out_dir / "comparison_table.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    json_path = out_dir / "comparison_metrics.json"
    save_metrics(results_by_model, json_path)
    return csv_path, json_path


def _read_yaml_or_json(path):
    """Load a YAML or JSON configuration file."""
    file_path = Path(path)
    with open(file_path, "r", encoding="utf-8") as f:
        if file_path.suffix.lower() == ".json":
            return json.load(f)
        return yaml.safe_load(f)


def _resolve_model_settings(
    model_path,
    spec=None,
    cli_image_size=None,
    cli_mode=None,
    config_data=None,
    model=None,
):
    """Resolve (image_size, mode, class_names) from spec, sidecar, CLI, config, or model."""
    spec = spec or {}
    model_file = Path(model_path)

    sidecar = {}
    for candidate in (
        model_file.with_suffix(model_file.suffix + ".meta.json"),
        model_file.parent / f"{model_file.stem}_metadata.json",
    ):
        if candidate.is_file():
            with open(candidate, "r", encoding="utf-8") as f:
                sidecar = json.load(f)
            break

    cfg_prep = (config_data or {}).get("preprocessing", {})
    raw_size = (
        spec.get("image_size")
        or cli_image_size
        or sidecar.get("image_size")
        or cfg_prep.get("image_size")
    )
    if raw_size is None and model is not None and getattr(model, "input_shape", None):
        shape = model.input_shape
        if isinstance(shape, (list, tuple)) and len(shape) >= 3 and shape[1] and shape[2]:
            raw_size = (shape[1], shape[2])
    image_size = _normalize_image_size(raw_size or DEFAULT_IMAGE_SIZE)

    mode = (
        spec.get("mode")
        or cli_mode
        or sidecar.get("mode")
        or sidecar.get("preprocessing_mode")
        or cfg_prep.get("mode")
        or DEFAULT_PREPROCESSING_MODE
    )
    class_names = (
        spec.get("class_names")
        or sidecar.get("class_names")
        or (config_data or {}).get("class_names")
        or list(DEFAULT_CLASS_NAMES)
    )
    return image_size, mode, list(class_names)


def run_test_evaluation(
    model_specs,
    splits_csv,
    image_dir,
    output_dir="report/evaluation",
    split="test",
    batch_size=32,
    error_top_k=20,
    include_majority_baseline=True,
    config_path=None,
    cli_image_size=None,
    cli_mode=None,
):
    """Evaluate one or more saved Keras models on a split and export all Role 6 artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config_data = _read_yaml_or_json(config_path) if config_path else None
    splits_df = load_splits(splits_csv)
    eval_df = splits_df.loc[splits_df["split"] == split].reset_index(drop=True)
    if eval_df.empty:
        raise ValueError(f"No rows found for split={split!r} in {splits_csv}")

    default_class_names = (
        (config_data or {}).get("class_names") or list(DEFAULT_CLASS_NAMES)
    )
    results_by_model = {}

    if include_majority_baseline:
        maj_metrics = evaluate_majority_baseline(
            splits_df, default_class_names, eval_split=split
        )
        results_by_model["majority_baseline"] = maj_metrics
        save_metrics(maj_metrics, out_dir / "majority_baseline_metrics.json")
        plot_confusion_matrix(
            maj_metrics["confusion_matrix"],
            default_class_names,
            out_dir / "majority_baseline_confusion_matrix.png",
            title=f"Majority Baseline Confusion Matrix ({split})",
        )

    for spec in model_specs:
        name = spec["name"]
        model_path = Path(spec["path"])
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model = tf.keras.models.load_model(model_path, compile=False)
        image_size, mode, class_names = _resolve_model_settings(
            model_path,
            spec=spec,
            cli_image_size=cli_image_size,
            cli_mode=cli_mode,
            config_data=config_data,
            model=model,
        )

        eval_ds = build_eval_dataset(
            eval_df,
            image_dir=image_dir,
            image_size=image_size,
            mode=mode,
            class_names=class_names,
            batch_size=batch_size,
        )
        y_true, y_prob = collect_tf_predictions(model, eval_ds)
        metrics = evaluate_predictions(y_true, y_prob, class_names, y_prob=y_prob)
        results_by_model[name] = metrics

        save_metrics(metrics, out_dir / f"{name}_metrics.json")
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            class_names,
            out_dir / f"{name}_confusion_matrix.png",
            title=f"{name} Confusion Matrix ({split})",
        )
        plot_roc_curves(
            y_true,
            y_prob,
            class_names,
            out_dir / f"{name}_roc_curves.png",
            title=f"{name} ROC Curves ({split})",
        )
        analyze_errors(
            y_true=y_true,
            y_prob=y_prob,
            filepaths=eval_df["filepath"].tolist(),
            class_names=class_names,
            top_k=error_top_k,
            output_csv=out_dir / f"{name}_errors.csv",
            output_grid_path=out_dir / f"{name}_error_grid.png",
            image_dir=image_dir,
        )

    export_comparison_table(results_by_model, out_dir)
    return results_by_model


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate saved Keras models and baselines on the held-out split."
    )
    parser.add_argument(
        "--model-path",
        action="append",
        default=[],
        help="Path to a saved .keras/.h5 model (repeatable).",
    )
    parser.add_argument(
        "--model-name",
        action="append",
        default=[],
        help="Display name matching each --model-path (optional).",
    )
    parser.add_argument(
        "--models-config",
        help="JSON or YAML file listing models: [{name, path, image_size, mode}].",
    )
    parser.add_argument(
        "--splits-csv",
        default="data/splits.csv",
        help="Path to patient-level splits CSV (default: data/splits.csv).",
    )
    parser.add_argument(
        "--image-dir",
        required=True,
        help="Root directory containing the OCT image folders referenced by splits.csv.",
    )
    parser.add_argument(
        "--config",
        help="Optional YAML config providing preprocessing and class_names defaults.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        help="Override square image size (e.g. 224 or 64).",
    )
    parser.add_argument(
        "--mode",
        choices=["none", "rescale", "vgg16", "resnet50"],
        help="Override preprocessing mode.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Evaluation batch size (default: 32).",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--output-dir",
        default="report/evaluation",
        help="Directory to write metrics, comparison table, plots, and error analysis.",
    )
    parser.add_argument(
        "--error-top-k",
        type=int,
        default=20,
        help="Number of highest-confidence misclassified samples to export (default: 20).",
    )
    parser.add_argument(
        "--no-majority-baseline",
        action="store_true",
        help="Skip evaluating the train-derived majority class baseline.",
    )
    return parser


def main(argv=None):
    """CLI entry point for test-set evaluation, plotting, and error analysis."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    model_specs = []
    if args.models_config:
        loaded = _read_yaml_or_json(args.models_config)
        if isinstance(loaded, dict) and "models" in loaded:
            loaded = loaded["models"]
        if not isinstance(loaded, list):
            raise ValueError("--models-config must contain a list of model entries")
        model_specs.extend(loaded)

    if args.model_name and len(args.model_name) != len(args.model_path):
        raise ValueError("Number of --model-name flags must match --model-path flags")

    for idx, path_str in enumerate(args.model_path):
        name = args.model_name[idx] if args.model_name else Path(path_str).stem
        model_specs.append({"name": name, "path": path_str})

    if not model_specs and args.no_majority_baseline:
        parser.error("Provide at least one --model-path/--models-config or majority baseline.")

    results = run_test_evaluation(
        model_specs=model_specs,
        splits_csv=args.splits_csv,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        split=args.split,
        batch_size=args.batch_size,
        error_top_k=args.error_top_k,
        include_majority_baseline=not args.no_majority_baseline,
        config_path=args.config,
        cli_image_size=args.image_size,
        cli_mode=args.mode,
    )
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
