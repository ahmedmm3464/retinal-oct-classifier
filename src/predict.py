"""Single-image inference, latency benchmarking, and disk size utilities."""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml
from PIL import Image

from src.data import prepare_image, preprocess_single_image


DEFAULT_CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]
DEFAULT_IMAGE_SIZE = (224, 224)
DEFAULT_PREPROCESSING_MODE = "rescale"


def normalize_image_size(image_size):
    """Convert int, (H, W), or (H, W, C) image size into an (H, W) int tuple."""
    if isinstance(image_size, int):
        return (int(image_size), int(image_size))
    if isinstance(image_size, (list, tuple)) and len(image_size) >= 2:
        return (int(image_size[0]), int(image_size[1]))
    raise ValueError(f"Invalid image_size: {image_size!r}")


def load_model_metadata(model_path=None, config_path=None, model=None):
    """Resolve (image_size, mode, class_names) from sidecar JSON, YAML config, or model."""
    sidecar = {}
    if model_path is not None:
        model_file = Path(model_path)
        for candidate in (
            model_file.with_suffix(model_file.suffix + ".meta.json"),
            model_file.parent / f"{model_file.stem}_metadata.json",
        ):
            if candidate.is_file():
                with open(candidate, "r", encoding="utf-8") as f:
                    sidecar = json.load(f)
                break

    config_data = {}
    if config_path is not None:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f) or {}

    prep_cfg = config_data.get("preprocessing", {})
    raw_size = sidecar.get("image_size") or prep_cfg.get("image_size")
    if raw_size is None and model is not None and getattr(model, "input_shape", None):
        shape = model.input_shape
        if isinstance(shape, (list, tuple)) and len(shape) >= 3 and shape[1] and shape[2]:
            raw_size = (shape[1], shape[2])

    image_size = normalize_image_size(raw_size or DEFAULT_IMAGE_SIZE)
    mode = (
        sidecar.get("mode")
        or sidecar.get("preprocessing_mode")
        or prep_cfg.get("mode")
        or DEFAULT_PREPROCESSING_MODE
    )
    class_names = (
        sidecar.get("class_names")
        or config_data.get("class_names")
        or list(DEFAULT_CLASS_NAMES)
    )
    return {
        "image_size": image_size,
        "mode": mode,
        "class_names": list(class_names),
    }


def load_trained_model(model_path):
    """Load a saved Keras model (.keras, .h5, or SavedModel directory)."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model path not found: {path}")
    return tf.keras.models.load_model(path, compile=False)


def _preprocess_input(image_input, image_size, mode):
    """Preprocess a path, bytes, file-like object, or PIL image via preprocess_single_image."""
    size = normalize_image_size(image_size)
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        return preprocess_single_image(str(path), size, mode)

    tmp_path = None
    try:
        if isinstance(image_input, Image.Image):
            fd, tmp_path = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            image_input.save(tmp_path, format="PNG")
        elif isinstance(image_input, (bytes, bytearray)):
            fd, tmp_path = tempfile.mkstemp(suffix=".img")
            os.close(fd)
            Path(tmp_path).write_bytes(bytes(image_input))
        elif hasattr(image_input, "read"):
            raw = image_input.read()
            fd, tmp_path = tempfile.mkstemp(suffix=".img")
            os.close(fd)
            Path(tmp_path).write_bytes(raw)
        else:
            raise TypeError(
                "Unsupported image_input type. Expected path, bytes, file-like, or PIL.Image."
            )
        return preprocess_single_image(tmp_path, size, mode)
    finally:
        if tmp_path is not None:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass


def _to_probabilities(raw_output):
    """Convert a 1D model prediction vector into calibrated probabilities."""
    probs = np.asarray(raw_output, dtype=np.float64)
    if np.any(probs < 0.0) or not np.isclose(probs.sum(), 1.0, atol=1e-3):
        probs = tf.nn.softmax(probs).numpy().astype(np.float64)
    return probs


def predict_image(
    image_input,
    model_path=None,
    model=None,
    image_size=None,
    mode=None,
    class_names=None,
    config_path=None,
):
    """Predict OCT class, confidence, probabilities, and latency for one raw image."""
    if model is None:
        if model_path is None:
            raise ValueError("Either model or model_path must be provided")
        model = load_trained_model(model_path)

    metadata = load_model_metadata(
        model_path=model_path,
        config_path=config_path,
        model=model,
    )
    resolved_size = normalize_image_size(
        image_size if image_size is not None else metadata["image_size"]
    )
    resolved_mode = mode if mode is not None else metadata["mode"]
    resolved_classes = list(
        class_names if class_names is not None else metadata["class_names"]
    )

    batch = _preprocess_input(image_input, resolved_size, resolved_mode)

    started = time.perf_counter()
    raw_preds = model(batch, training=False).numpy()[0]
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    probs = _to_probabilities(raw_preds)
    if len(probs) != len(resolved_classes):
        raise ValueError(
            f"Model output size ({len(probs)}) does not match class_names ({len(resolved_classes)})"
        )

    pred_index = int(np.argmax(probs))
    probabilities = {
        name: float(probs[idx]) for idx, name in enumerate(resolved_classes)
    }

    return {
        "predicted_class": resolved_classes[pred_index],
        "predicted_index": pred_index,
        "confidence": float(probs[pred_index]),
        "probabilities": probabilities,
        "inference_time_ms": float(elapsed_ms),
        "image_size": [resolved_size[0], resolved_size[1]],
        "preprocessing_mode": resolved_mode,
    }


def get_model_size_mb(model_path):
    """Return total size on disk in megabytes (MB) for a model file or SavedModel dir."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model path not found: {path}")
    if path.is_file():
        total_bytes = path.stat().st_size
    else:
        total_bytes = sum(
            item.stat().st_size for item in path.rglob("*") if item.is_file()
        )
    return float(total_bytes / (1024 * 1024))


def measure_inference_time_ms(
    model,
    image_size=DEFAULT_IMAGE_SIZE,
    mode=DEFAULT_PREPROCESSING_MODE,
    num_runs=20,
    warmup_runs=3,
    sample_input=None,
):
    """Measure per-sample inference latency statistics (ms) over repeated runs."""
    if num_runs < 1:
        raise ValueError("num_runs must be at least 1")
    if warmup_runs < 0:
        raise ValueError("warmup_runs cannot be negative")

    size = normalize_image_size(image_size)
    if sample_input is not None:
        batch = _preprocess_input(sample_input, size, mode)
    else:
        blank = tf.zeros((*size, 1), dtype=tf.uint8)
        batch = tf.expand_dims(prepare_image(blank, mode), axis=0)

    for _ in range(warmup_runs):
        _ = model(batch, training=False).numpy()

    timings_ms = []
    for _ in range(num_runs):
        started = time.perf_counter()
        _ = model(batch, training=False).numpy()
        timings_ms.append((time.perf_counter() - started) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "avg_ms_per_sample": float(np.mean(arr)),
        "std_ms_per_sample": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min_ms_per_sample": float(np.min(arr)),
        "max_ms_per_sample": float(np.max(arr)),
        "num_runs": int(num_runs),
    }


def benchmark_model(
    model_path,
    image_size=None,
    mode=None,
    config_path=None,
    num_runs=20,
    warmup_runs=3,
):
    """Load a saved model and report disk size, parameter count, and latency stats."""
    model = load_trained_model(model_path)
    metadata = load_model_metadata(
        model_path=model_path,
        config_path=config_path,
        model=model,
    )
    resolved_size = normalize_image_size(
        image_size if image_size is not None else metadata["image_size"]
    )
    resolved_mode = mode if mode is not None else metadata["mode"]

    latency = measure_inference_time_ms(
        model=model,
        image_size=resolved_size,
        mode=resolved_mode,
        num_runs=num_runs,
        warmup_runs=warmup_runs,
    )
    return {
        "model_path": str(model_path),
        "model_size_mb": get_model_size_mb(model_path),
        "parameter_count": int(model.count_params()),
        "image_size": [resolved_size[0], resolved_size[1]],
        "preprocessing_mode": resolved_mode,
        **latency,
    }


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run single-image Retinal OCT inference and optional latency benchmark."
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to a saved Keras model (.keras, .h5, or SavedModel dir).",
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to an input retinal OCT image.",
    )
    parser.add_argument(
        "--config",
        help="Optional YAML config providing preprocessing and class_names.",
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
        "--benchmark",
        action="store_true",
        help="Also measure average inference latency across repeated runs.",
    )
    parser.add_argument(
        "--benchmark-runs",
        type=int,
        default=20,
        help="Number of timed runs when --benchmark is enabled (default: 20).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=3,
        help="Number of warmup runs when --benchmark is enabled (default: 3).",
    )
    return parser


def main(argv=None):
    """CLI entry point for single-image prediction and model benchmarking."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    model = load_trained_model(args.model_path)
    result = predict_image(
        image_input=args.image,
        model_path=args.model_path,
        model=model,
        image_size=args.image_size,
        mode=args.mode,
        config_path=args.config,
    )
    result["model_size_mb"] = get_model_size_mb(args.model_path)

    if args.benchmark:
        result["benchmark"] = measure_inference_time_ms(
            model=model,
            image_size=result["image_size"],
            mode=result["preprocessing_mode"],
            num_runs=args.benchmark_runs,
            warmup_runs=args.warmup_runs,
            sample_input=args.image,
        )

    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
