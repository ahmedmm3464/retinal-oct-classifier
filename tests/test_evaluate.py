import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
import yaml
from PIL import Image

import src.evaluate as evaluate_mod
import src.predict as predict_mod
from app.app import discover_models


CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]


def _build_tiny_model(image_size=32, num_classes=4):
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(image_size, image_size, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    return model


def _write_synthetic_image(path, shade=128, size=(32, 32)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", size, color=int(shade)).save(path, format="JPEG")
    return path


def test_to_class_indices_all_formats():
    assert np.array_equal(
        evaluate_mod._to_class_indices([0, 2, 3]), np.array([0, 2, 3])
    )
    assert np.array_equal(
        evaluate_mod._to_class_indices(["CNV", "NORMAL", "DME"], CLASS_NAMES),
        np.array([0, 3, 1]),
    )
    probs = np.array([[0.1, 0.7, 0.1, 0.1], [0.8, 0.1, 0.05, 0.05]])
    assert np.array_equal(evaluate_mod._to_class_indices(probs), np.array([1, 0]))

    with pytest.raises(ValueError, match="class_names is required"):
        evaluate_mod._to_class_indices(["CNV", "DME"])

    with pytest.raises(ValueError, match="Unknown label"):
        evaluate_mod._to_class_indices(["UNKNOWN"], CLASS_NAMES)


def test_evaluate_predictions_with_probabilities_and_roc_auc():
    y_true = [0, 1, 2, 3, 0, 1, 2, 3]
    y_prob = np.array(
        [
            [0.85, 0.05, 0.05, 0.05],
            [0.10, 0.75, 0.10, 0.05],
            [0.10, 0.10, 0.70, 0.10],
            [0.05, 0.05, 0.10, 0.80],
            [0.70, 0.10, 0.10, 0.10],
            [0.20, 0.60, 0.10, 0.10],
            [0.45, 0.10, 0.35, 0.10],  # wrong: pred 0, true 2
            [0.05, 0.05, 0.05, 0.85],
        ]
    )

    metrics = evaluate_mod.evaluate_predictions(
        y_true, y_prob, CLASS_NAMES, y_prob=y_prob
    )

    assert metrics["accuracy"] == pytest.approx(7 / 8)
    assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert metrics["macro_roc_auc"] is not None
    assert 0.8 < metrics["macro_roc_auc"] <= 1.0
    assert set(metrics["per_class_roc_auc"].keys()) == set(CLASS_NAMES)
    assert len(metrics["confusion_matrix"]) == 4
    # Must remain strictly JSON-serializable for experiments/runner.py
    json.dumps(metrics)


def test_evaluate_predictions_hard_labels_backward_compatible():
    y_true = ["CNV", "DME", "DRUSEN", "NORMAL"]
    y_pred = [0, 1, 2, 0]

    metrics = evaluate_mod.evaluate_predictions(y_true, y_pred, CLASS_NAMES)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["macro_roc_auc"] is None
    assert all(val is None for val in metrics["per_class_roc_auc"].values())
    json.dumps(metrics)


def test_plot_confusion_matrix_and_roc_curves(tmp_path):
    y_true = [0, 1, 2, 3, 0, 1, 2, 3]
    y_prob = np.array(
        [
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.8, 0.05, 0.05],
            [0.1, 0.1, 0.7, 0.1],
            [0.05, 0.05, 0.1, 0.8],
            [0.6, 0.2, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.2, 0.6, 0.1],
            [0.05, 0.05, 0.1, 0.8],
        ]
    )
    metrics = evaluate_mod.evaluate_predictions(y_true, y_prob, CLASS_NAMES, y_prob=y_prob)

    cm_path = evaluate_mod.plot_confusion_matrix(
        metrics["confusion_matrix"], CLASS_NAMES, tmp_path / "cm.png"
    )
    roc_path = evaluate_mod.plot_roc_curves(
        y_true, y_prob, CLASS_NAMES, tmp_path / "roc.png"
    )

    assert cm_path.is_file()
    assert roc_path.is_file()
    with Image.open(cm_path) as img:
        assert img.size[0] > 0 and img.size[1] > 0
    with Image.open(roc_path) as img:
        assert img.size[0] > 0 and img.size[1] > 0


def test_analyze_errors_top_20_sorted_csv_and_grid(tmp_path):
    rng = np.random.default_rng(42)
    y_true = []
    y_prob = []
    filepaths = []

    # 25 misclassified samples with varying confidence, plus 10 correct samples
    for i in range(35):
        true_idx = i % 4
        rel = f"{CLASS_NAMES[true_idx]}/{CLASS_NAMES[true_idx]}-p{i}-1.jpeg"
        _write_synthetic_image(tmp_path / rel, shade=(i * 7) % 255)
        filepaths.append(rel)
        y_true.append(true_idx)

        probs = np.full(4, 0.02, dtype=np.float64)
        if i < 25:
            wrong_idx = (true_idx + 1) % 4
            wrong_conf = 0.50 + 0.015 * i  # strictly increasing with i
            remaining = 1.0 - wrong_conf
            probs[:] = remaining / 3.0
            probs[wrong_idx] = wrong_conf
        else:
            probs[:] = 0.05
            probs[true_idx] = 0.85
        y_prob.append(probs)

    y_prob = np.vstack(y_prob)
    csv_path = tmp_path / "errors.csv"
    grid_path = tmp_path / "error_grid.png"

    errors_df = evaluate_mod.analyze_errors(
        y_true=y_true,
        y_prob=y_prob,
        filepaths=filepaths,
        class_names=CLASS_NAMES,
        top_k=20,
        output_csv=csv_path,
        output_grid_path=grid_path,
        image_dir=tmp_path,
    )

    assert len(errors_df) == 20
    assert list(errors_df.columns) == [
        "true_label",
        "pred_label",
        "confidence",
        "probabilities",
        "filepath",
    ]
    assert (errors_df["true_label"] != errors_df["pred_label"]).all()
    assert errors_df["confidence"].is_monotonic_decreasing
    assert csv_path.is_file()
    assert grid_path.is_file()

    loaded_csv = pd.read_csv(csv_path)
    assert len(loaded_csv) == 20
    parsed_probs = json.loads(loaded_csv.iloc[0]["probabilities"])
    assert set(parsed_probs.keys()) == set(CLASS_NAMES)
    with Image.open(grid_path) as img:
        assert img.size[0] > 0 and img.size[1] > 0


def test_evaluate_tf_model_and_cli_end_to_end(tmp_path, capsys):
    image_dir = tmp_path / "images"
    rows = []
    # Create train rows (for majority baseline) and 30 test rows (no patient overlap)
    for idx, cls_name in enumerate(CLASS_NAMES):
        for j in range(2):
            rel = f"train/{cls_name}/{cls_name}-tr{idx}_{j}-1.jpeg"
            _write_synthetic_image(image_dir / rel, shade=40 + idx * 40)
            rows.append(
                {
                    "filepath": rel,
                    "label": cls_name,
                    "patient_id": f"train_{idx}_{j}",
                    "split": "train",
                }
            )
    # Add 1 extra CNV train sample so CNV is unambiguous majority
    extra_rel = "train/CNV/CNV-tr_extra-1.jpeg"
    _write_synthetic_image(image_dir / extra_rel, shade=20)
    rows.append(
        {
            "filepath": extra_rel,
            "label": "CNV",
            "patient_id": "train_extra",
            "split": "train",
        }
    )

    for j in range(2):
        rel = f"val/CNV/CNV-val{j}-1.jpeg"
        _write_synthetic_image(image_dir / rel, shade=80)
        rows.append(
            {
                "filepath": rel,
                "label": "CNV",
                "patient_id": f"val_{j}",
                "split": "val",
            }
        )

    for i in range(28):
        cls_name = CLASS_NAMES[i % 4]
        rel = f"test/{cls_name}/{cls_name}-te{i}-1.jpeg"
        _write_synthetic_image(image_dir / rel, shade=(i * 9) % 255)
        rows.append(
            {
                "filepath": rel,
                "label": cls_name,
                "patient_id": f"test_{i}",
                "split": "test",
            }
        )

    splits_csv = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(splits_csv, index=False)

    model = _build_tiny_model(image_size=32, num_classes=4)
    model_path = tmp_path / "tiny_cnn.keras"
    model.save(model_path)

    eval_ds = evaluate_mod.build_eval_dataset(
        pd.DataFrame(rows).query("split == 'test'"),
        image_dir=image_dir,
        image_size=(32, 32),
        mode="rescale",
        class_names=CLASS_NAMES,
        batch_size=8,
    )
    direct_metrics = evaluate_mod.evaluate_tf_model(model, eval_ds, CLASS_NAMES)
    assert direct_metrics["macro_roc_auc"] is not None

    out_dir = tmp_path / "eval_out"
    results = evaluate_mod.main(
        [
            "--model-path",
            str(model_path),
            "--model-name",
            "tiny_cnn",
            "--splits-csv",
            str(splits_csv),
            "--image-dir",
            str(image_dir),
            "--image-size",
            "32",
            "--mode",
            "rescale",
            "--batch-size",
            "8",
            "--output-dir",
            str(out_dir),
        ]
    )
    capsys.readouterr()

    assert "majority_baseline" in results
    assert "tiny_cnn" in results
    assert (out_dir / "comparison_table.csv").is_file()
    assert (out_dir / "comparison_metrics.json").is_file()
    assert (out_dir / "tiny_cnn_metrics.json").is_file()
    assert (out_dir / "tiny_cnn_confusion_matrix.png").is_file()
    assert (out_dir / "tiny_cnn_roc_curves.png").is_file()
    assert (out_dir / "tiny_cnn_errors.csv").is_file()
    assert (out_dir / "tiny_cnn_error_grid.png").is_file()


def test_predict_image_from_path_bytes_and_pil(tmp_path):
    model = _build_tiny_model(image_size=32, num_classes=4)
    model_path = tmp_path / "tiny_predict.keras"
    model.save(model_path)

    img_path = _write_synthetic_image(tmp_path / "sample.jpeg", shade=180)
    raw_bytes = img_path.read_bytes()

    res_path = predict_mod.predict_image(
        img_path, model_path=model_path, image_size=32, mode="rescale"
    )
    res_bytes = predict_mod.predict_image(
        raw_bytes, model_path=model_path, image_size=32, mode="rescale"
    )
    with Image.open(img_path) as pil_img:
        res_pil = predict_mod.predict_image(
            pil_img, model_path=model_path, image_size=32, mode="rescale"
        )

    for res in (res_path, res_bytes, res_pil):
        assert res["predicted_class"] in CLASS_NAMES
        assert 0.0 <= res["confidence"] <= 1.0
        assert set(res["probabilities"].keys()) == set(CLASS_NAMES)
        assert sum(res["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
        assert res["inference_time_ms"] > 0.0
        assert res["image_size"] == [32, 32]
        assert res["preprocessing_mode"] == "rescale"

    assert res_path["predicted_class"] == res_bytes["predicted_class"]
    assert res_path["predicted_class"] == res_pil["predicted_class"]


def test_get_model_size_and_measure_inference_time(tmp_path):
    model = _build_tiny_model(image_size=32, num_classes=4)
    model_path = tmp_path / "tiny_size.keras"
    model.save(model_path)

    size_mb = predict_mod.get_model_size_mb(model_path)
    assert size_mb > 0.0

    with pytest.raises(FileNotFoundError):
        predict_mod.get_model_size_mb(tmp_path / "nonexistent.keras")

    latency = predict_mod.measure_inference_time_ms(
        model, image_size=(32, 32), mode="rescale", num_runs=5, warmup_runs=1
    )
    assert latency["avg_ms_per_sample"] > 0.0
    assert latency["min_ms_per_sample"] <= latency["avg_ms_per_sample"] <= latency["max_ms_per_sample"]
    assert latency["num_runs"] == 5


def test_predict_cli_with_benchmark(tmp_path, capsys):
    model = _build_tiny_model(image_size=32, num_classes=4)
    model_path = tmp_path / "tiny_cli.keras"
    model.save(model_path)
    img_path = _write_synthetic_image(tmp_path / "cli_sample.jpeg", shade=90)

    predict_mod.main(
        [
            "--model-path",
            str(model_path),
            "--image",
            str(img_path),
            "--image-size",
            "32",
            "--mode",
            "rescale",
            "--benchmark",
            "--benchmark-runs",
            "3",
            "--warmup-runs",
            "1",
        ]
    )
    stdout = capsys.readouterr().out
    payload = json.loads(stdout)

    assert payload["predicted_class"] in CLASS_NAMES
    assert payload["model_size_mb"] > 0.0
    assert payload["benchmark"]["num_runs"] == 3
    assert payload["benchmark"]["avg_ms_per_sample"] > 0.0


def test_app_discover_models_empty_and_populated(tmp_path):
    empty_dir = tmp_path / "empty_models"
    empty_dir.mkdir()
    assert discover_models(empty_dir) == []
    assert discover_models(tmp_path / "missing_dir") == []

    (empty_dir / "notes.txt").write_text("ignore", encoding="utf-8")
    (empty_dir / "b_model.keras").write_bytes(b"fake")
    (empty_dir / "a_model.h5").write_bytes(b"fake")
    saved_dir = empty_dir / "c_saved_model"
    saved_dir.mkdir()
    (saved_dir / "saved_model.pb").write_bytes(b"fake")

    found = discover_models(empty_dir)
    assert [p.name for p in found] == ["a_model.h5", "b_model.keras", "c_saved_model"]


def test_load_eval_deploy_config_defaults():
    cfg = predict_mod.load_eval_deploy_config()
    for section in (
        "class_names",
        "paths",
        "preprocessing",
        "evaluation",
        "error_analysis",
        "benchmark",
        "app",
    ):
        assert section in cfg

    assert cfg["class_names"] == CLASS_NAMES
    assert predict_mod.DEFAULT_CLASS_NAMES == CLASS_NAMES
    assert evaluate_mod.DEFAULT_CLASS_NAMES == CLASS_NAMES
    assert predict_mod.DEFAULT_IMAGE_SIZE == tuple(cfg["preprocessing"]["image_size"])
    assert predict_mod.DEFAULT_PREPROCESSING_MODE == cfg["preprocessing"]["mode"]
    assert "Course project only" in cfg["app"]["disclaimer"]

    with pytest.raises(FileNotFoundError):
        predict_mod.load_eval_deploy_config("configs/does_not_exist.yaml")


def test_custom_eval_deploy_config_and_cli_overrides(tmp_path, capsys):
    custom_cfg = deepcopy(predict_mod.load_eval_deploy_config())
    custom_cfg["error_analysis"]["top_k_errors"] = 5
    custom_cfg["benchmark"]["timed_runs"] = 2
    custom_cfg["benchmark"]["warmup_runs"] = 1
    custom_cfg["preprocessing"]["mode"] = "resnet50"

    custom_yaml = tmp_path / "custom_eval_deploy.yaml"
    with open(custom_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(custom_cfg, f)

    # Verify analyze_errors uses custom YAML default (5) and respects explicit override (3)
    y_true = [0] * 10
    y_prob = np.tile([0.05, 0.85, 0.05, 0.05], (10, 1))
    filepaths = [f"img_{i}.jpeg" for i in range(10)]

    df_yaml_default = evaluate_mod.analyze_errors(
        y_true=y_true,
        y_prob=y_prob,
        filepaths=filepaths,
        class_names=CLASS_NAMES,
        role6_config=custom_cfg,
    )
    assert len(df_yaml_default) == 5

    df_override = evaluate_mod.analyze_errors(
        y_true=y_true,
        y_prob=y_prob,
        filepaths=filepaths,
        class_names=CLASS_NAMES,
        top_k=3,
        role6_config=custom_cfg,
    )
    assert len(df_override) == 3

    # Verify predict CLI loads defaults from --eval-config and lets CLI flags override them
    model = _build_tiny_model(image_size=32, num_classes=4)
    model_path = tmp_path / "cfg_cli.keras"
    model.save(model_path)
    img_path = _write_synthetic_image(tmp_path / "cfg_sample.jpeg", shade=110)

    predict_mod.main(
        [
            "--eval-config",
            str(custom_yaml),
            "--model-path",
            str(model_path),
            "--image",
            str(img_path),
            "--image-size",
            "32",
            "--benchmark",
        ]
    )
    payload_yaml = json.loads(capsys.readouterr().out)
    assert payload_yaml["preprocessing_mode"] == "resnet50"
    assert payload_yaml["benchmark"]["num_runs"] == 2

    predict_mod.main(
        [
            "--eval-config",
            str(custom_yaml),
            "--model-path",
            str(model_path),
            "--image",
            str(img_path),
            "--image-size",
            "32",
            "--mode",
            "rescale",
            "--benchmark",
            "--benchmark-runs",
            "4",
        ]
    )
    payload_override = json.loads(capsys.readouterr().out)
    assert payload_override["preprocessing_mode"] == "rescale"
    assert payload_override["benchmark"]["num_runs"] == 4
