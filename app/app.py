"""Streamlit live demo application for Retinal OCT classification."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from PIL import Image

from src.predict import (
    get_model_size_mb,
    load_eval_deploy_config,
    load_model_metadata,
    load_trained_model,
    predict_image,
)


def discover_models(models_dir, role6_config=None):
    """Return sorted paths to saved model files or SavedModel directories."""
    r6_cfg = role6_config if role6_config is not None else load_eval_deploy_config()
    paths_cfg = r6_cfg["paths"]
    supported_exts = {ext.lower() for ext in paths_cfg["supported_model_extensions"]}
    saved_model_marker = paths_cfg["saved_model_marker"]

    root = Path(models_dir)
    if not root.is_dir():
        return []

    discovered = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.suffix.lower() in supported_exts:
            discovered.append(entry)
        elif entry.is_dir() and (entry / saved_model_marker).is_file():
            discovered.append(entry)
    return discovered


@st.cache_resource(show_spinner="Loading model...")
def _cached_load_model(model_path_str):
    """Cache loaded Keras model across Streamlit reruns."""
    return load_trained_model(model_path_str)


def _select_model_from_sidebar(models_dir, role6_config):
    """Render sidebar controls for selecting a saved model and preprocessing settings."""
    prep_cfg = role6_config["preprocessing"]
    app_cfg = role6_config["app"]
    supported_modes = list(prep_cfg["supported_modes"])
    default_size = int(prep_cfg["image_size"][0])
    default_mode = str(prep_cfg["mode"])

    st.sidebar.header("Model Configuration")
    available = discover_models(models_dir, role6_config=role6_config)
    options = {str(path.relative_to(ROOT)): path for path in available}
    custom_label = "Custom model path..."
    choices = [*options.keys(), custom_label]

    selected_label = st.sidebar.selectbox(
        f"Saved model in {role6_config['paths']['models_dir']}/",
        options=choices,
        help="Place trained model checkpoints inside the configured models directory.",
    )

    if selected_label == custom_label:
        custom_input = st.sidebar.text_input(
            "Model file or SavedModel directory path",
            value="",
            placeholder=f"{role6_config['paths']['models_dir']}/final_model.keras",
        ).strip()
        model_path = Path(custom_input) if custom_input else None
    else:
        model_path = options[selected_label]

    if model_path is not None and not model_path.exists():
        st.sidebar.error(f"Model path not found: {model_path}")
        model_path = None

    model_size_mb = None
    cached_model = None

    if model_path is not None:
        cached_model = _cached_load_model(str(model_path))
        meta = load_model_metadata(
            model_path=model_path,
            model=cached_model,
            role6_config=role6_config,
        )
        default_size = int(meta["image_size"][0])
        if meta["mode"] in supported_modes:
            default_mode = meta["mode"]
        model_size_mb = get_model_size_mb(model_path)
        st.sidebar.metric("Model Size on Disk", f"{model_size_mb:.2f} MB")

    mode = st.sidebar.selectbox(
        "Preprocessing mode",
        options=supported_modes,
        index=supported_modes.index(default_mode),
    )
    image_size = st.sidebar.number_input(
        "Input image size (px)",
        min_value=int(app_cfg["image_size_min"]),
        max_value=int(app_cfg["image_size_max"]),
        value=default_size,
        step=int(app_cfg["image_size_step"]),
    )

    return model_path, cached_model, model_size_mb, int(image_size), mode


def main(config_path=None):
    """Render the Streamlit Retinal OCT Classifier web application."""
    role6_config = load_eval_deploy_config(config_path)
    app_cfg = role6_config["app"]
    paths_cfg = role6_config["paths"]
    class_names = list(role6_config["class_names"])
    class_descriptions = app_cfg["class_descriptions"]
    supported_exts = list(app_cfg["supported_image_extensions"])

    st.set_page_config(
        page_title=app_cfg["page_title"],
        layout=app_cfg["layout"],
    )
    st.title(app_cfg["title"])
    st.caption(app_cfg["caption"])
    st.warning(app_cfg["disclaimer"])

    models_dir = ROOT / paths_cfg["models_dir"]
    model_path, model, model_size_mb, image_size, mode = _select_model_from_sidebar(
        models_dir, role6_config
    )

    if model is None or model_path is None:
        exts_text = ", ".join(paths_cfg["supported_model_extensions"])
        st.info(
            f"No trained model is currently loaded. Save a trained ({exts_text}) or "
            f"SavedModel directory inside `{paths_cfg['models_dir']}/`, or enter a valid "
            "model path in the sidebar to run live predictions."
        )
        return

    uploaded_file = st.file_uploader(
        "Upload a Retinal OCT image",
        type=supported_exts,
    )

    if uploaded_file is None:
        ext_hint = ", ".join(f"`.{ext}`" for ext in supported_exts)
        st.info(f"Upload a {ext_hint} retinal OCT scan above to classify it.")
        return

    raw_bytes = uploaded_file.getvalue()
    col_img, col_pred = st.columns([1, 1.2])

    with col_img:
        with Image.open(uploaded_file) as preview:
            st.image(preview.convert("RGB"), caption=uploaded_file.name, use_container_width=True)

    result = predict_image(
        image_input=raw_bytes,
        model_path=model_path,
        model=model,
        image_size=image_size,
        mode=mode,
        class_names=class_names,
        role6_config=role6_config,
    )

    with col_pred:
        st.subheader("Prediction")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Class", result["predicted_class"])
        m2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
        m3.metric("Inference Time", f"{result['inference_time_ms']:.2f} ms")
        m4.metric("Model Size", f"{model_size_mb:.2f} MB")

        description = class_descriptions.get(result["predicted_class"], "")
        if description:
            st.write(f"**Class info:** {description}")

        prob_df = pd.DataFrame(
            {
                "Class": list(result["probabilities"].keys()),
                "Probability": list(result["probabilities"].values()),
            }
        ).set_index("Class")
        st.subheader("Class Confidence Scores")
        st.bar_chart(prob_df)

        table_df = prob_df.reset_index()
        table_df["Confidence (%)"] = (table_df["Probability"] * 100.0).map(
            lambda v: f"{v:.2f}%"
        )
        st.dataframe(table_df[["Class", "Confidence (%)"]], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
