"""Single-image inference, latency benchmarking, and disk size utilities."""

import argparse
import json
import os
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml
from PIL import Image

from src.data import prepare_image, preprocess_single_image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROLE6_CONFIG_PATH = REPO_ROOT / "configs" / "eval_deploy.yaml"


def normalize_image_size(image_size):
    """Convert int, (H, W), or (H, W, C) image size into an (H, W) int tuple."""
    if isinstance(image_size, int):
        return (int(image_size), int(image_size))
    if isinstance(image_size, (list, tuple)) and len(image_size) >= 2:
        return (int(image_size[0]), int(image_size[1]))
    raise ValueError(f"Invalid image_size: {image_size!r}")


def load_eval_deploy_config(config_path=None):
    """Load Role 6 evaluation and deployment settings from YAML."""
    path = Path(config_path) if config_path is not None else DEFAULT_ROLE6_CONFIG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Role 6 config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")
    return deepcopy(data)


_DEFAULT_CONFIG = load_eval_deploy_config()
DEFAULT_CLASS_NAMES = list(_DEFAULT_CONFIG["class_names"])
DEFAULT_IMAGE_SIZE = normalize_image_size(_DEFAULT_CONFIG["preprocessing"]["image_size"])
DEFAULT_PREPROCESSING_MODE = str(_DEFAULT_CONFIG["preprocessing"]["mode"])


def _load_sidecar_metadata(model_path, role6_config):
    """Load optional JSON sidecar metadata stored next to a model file."""
    model_file = Path(model_path)
    suffixes = role6_config["paths"]["sidecar_suffixes"]
    candidates = [
        model_file.with_suffix(model_file.suffix + suffixes[0]),
        model_file.parent / f"{model_file.stem}{suffixes[1]}",
    ]
    for candidate in candidates:
        if candidate.is_file():
            with open(candidate, "r", encoding="utf-8") as f:
                return json.load(f)
    return {}


def load_model_metadata(
    model_path=None,
    config_path=None,
    model=None,
    role6_config=None,
):
    """Resolve (image_size, mode, class_names) from sidecar JSON, YAML config, or model."""
    r6_cfg = role6_config if role6_config is not None else load_eval_deploy_config()
    sidecar = _load_sidecar_metadata(model_path, r6_cfg) if model_path is not None else {}

    config_data = {}
    if config_path is not None:
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f) or {}

    prep_cfg = config_data.get("preprocessing", {})
    default_prep = r6_cfg["preprocessing"]

    raw_size = sidecar.get("image_size") or prep_cfg.get("image_size")
    if raw_size is None and model is not None and getattr(model, "input_shape", None):
        shape = model.input_shape
        if isinstance(shape, (list, tuple)) and len(shape) >= 3 and shape[1] and shape[2]:
            raw_size = (shape[1], shape[2])

    image_size = normalize_image_size(raw_size or default_prep["image_size"])
    mode = (
        sidecar.get("mode")
        or sidecar.get("preprocessing_mode")
        or prep_cfg.get("mode")
        or default_prep["mode"]
    )
    class_names = (
        sidecar.get("class_names")
        or config_data.get("class_names")
        or r6_cfg["class_names"]
    )
    return {
        "image_size": image_size,
        "mode": str(mode),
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
    role6_config=None,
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
        role6_config=role6_config,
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
    image_size=None,
    mode=None,
    num_runs=None,
    warmup_runs=None,
    sample_input=None,
    role6_config=None,
):
    """Measure per-sample inference latency statistics (ms) over repeated runs."""
    r6_cfg = role6_config if role6_config is not None else load_eval_deploy_config()
    resolved_runs = (
        int(r6_cfg["benchmark"]["timed_runs"]) if num_runs is None else int(num_runs)
    )
    resolved_warmup = (
        int(r6_cfg["benchmark"]["warmup_runs"])
        if warmup_runs is None
        else int(warmup_runs)
    )
    if resolved_runs < 1:
        raise ValueError("num_runs must be at least 1")
    if resolved_warmup < 0:
        raise ValueError("warmup_runs cannot be negative")

    size = normalize_image_size(
        r6_cfg["preprocessing"]["image_size"] if image_size is None else image_size
    )
    resolved_mode = r6_cfg["preprocessing"]["mode"] if mode is None else mode

    if sample_input is not None:
        batch = _preprocess_input(sample_input, size, resolved_mode)
    else:
        blank = tf.zeros((*size, 1), dtype=tf.uint8)
        batch = tf.expand_dims(prepare_image(blank, resolved_mode), axis=0)

    for _ in range(resolved_warmup):
        _ = model(batch, training=False).numpy()

    timings_ms = []
    for _ in range(resolved_runs):
        started = time.perf_counter()
        _ = model(batch, training=False).numpy()
        timings_ms.append((time.perf_counter() - started) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "avg_ms_per_sample": float(np.mean(arr)),
        "std_ms_per_sample": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min_ms_per_sample": float(np.min(arr)),
        "max_ms_per_sample": float(np.max(arr)),
        "num_runs": resolved_runs,
    }


def benchmark_model(
    model_path,
    image_size=None,
    mode=None,
    config_path=None,
    num_runs=None,
    warmup_runs=None,
    role6_config=None,
):
    """Load a saved model and report disk size, parameter count, and latency stats."""
    r6_cfg = role6_config if role6_config is not None else load_eval_deploy_config()
    model = load_trained_model(model_path)
    metadata = load_model_metadata(
        model_path=model_path,
        config_path=config_path,
        model=model,
        role6_config=r6_cfg,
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
        role6_config=r6_cfg,
    )
    return {
        "model_path": str(model_path),
        "model_size_mb": get_model_size_mb(model_path),
        "parameter_count": int(model.count_params()),
        "image_size": [resolved_size[0], resolved_size[1]],
        "preprocessing_mode": resolved_mode,
        **latency,
    }


def _build_arg_parser(role6_config):
    bench_cfg = role6_config["benchmark"]
    supported_modes = role6_config["preprocessing"]["supported_modes"]

    parser = argparse.ArgumentParser(
        description="Run single-image Retinal OCT inference and optional latency benchmark."
    )
    parser.add_argument(
        "--eval-config",
        default=str(DEFAULT_ROLE6_CONFIG_PATH),
        help="Path to Role 6 eval/deploy YAML configuration.",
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
        help="Optional model YAML config providing preprocessing and class_names.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        help="Override square image size (e.g. 224 or 64).",
    )
    parser.add_argument(
        "--mode",
        choices=supported_modes,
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
        default=None,
        help=f"Number of timed runs when --benchmark is enabled (default: {bench_cfg['timed_runs']}).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=None,
        help=f"Number of warmup runs when --benchmark is enabled (default: {bench_cfg['warmup_runs']}).",
    )
    return parser


def main(argv=None):
    """CLI entry point for single-image prediction and model benchmarking."""
    default_cfg = load_eval_deploy_config()
    parser = _build_arg_parser(default_cfg)
    args = parser.parse_args(argv)

    role6_cfg = load_eval_deploy_config(args.eval_config)
    model = load_trained_model(args.model_path)
    result = predict_image(
        image_input=args.image,
        model_path=args.model_path,
        model=model,
        image_size=args.image_size,
        mode=args.mode,
        config_path=args.config,
        role6_config=role6_cfg,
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
            role6_config=role6_cfg,
        )

    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
