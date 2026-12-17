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
    DEFAULT_CLASS_NAMES,
    get_model_size_mb,
    load_model_metadata,
    load_trained_model,
    predict_image,
)


CLASS_DESCRIPTIONS = {
    "CNV": "Choroidal Neovascularization — abnormal blood vessel growth beneath the retina.",
    "DME": "Diabetic Macular Edema — retinal fluid accumulation and thickening near the macula.",
    "DRUSEN": "Drusen — yellow lipid-rich deposits beneath the retinal pigment epithelium.",
    "NORMAL": "Normal Retina — intact retinal layers without CNV, DME, or Drusen pathology.",
}
PREPROCESSING_MODES = ["rescale", "resnet50", "vgg16", "none"]


def discover_models(models_dir):
    """Return sorted paths to saved .keras, .h5, or SavedModel directories."""
    root = Path(models_dir)
    if not root.is_dir():
        return []

    discovered = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.suffix.lower() in {".keras", ".h5"}:
            discovered.append(entry)
        elif entry.is_dir() and (entry / "saved_model.pb").is_file():
            discovered.append(entry)
    return discovered


@st.cache_resource(show_spinner="Loading model...")
def _cached_load_model(model_path_str):
    """Cache loaded Keras model across Streamlit reruns."""
    return load_trained_model(model_path_str)


def _select_model_from_sidebar(models_dir):
    """Render sidebar controls for selecting a saved model and preprocessing settings."""
    st.sidebar.header("Model Configuration")
    available = discover_models(models_dir)
    options = {str(path.relative_to(ROOT)): path for path in available}
    custom_label = "Custom model path..."
    choices = [*options.keys(), custom_label]

    selected_label = st.sidebar.selectbox(
        "Saved model in models/",
        options=choices,
        help="Place trained .keras, .h5, or SavedModel folders inside models/.",
    )

    if selected_label == custom_label:
        custom_input = st.sidebar.text_input(
            "Model file or SavedModel directory path",
            value="",
            placeholder="models/final_model.keras",
        ).strip()
        model_path = Path(custom_input) if custom_input else None
    else:
        model_path = options[selected_label]

    if model_path is not None and not model_path.exists():
        st.sidebar.error(f"Model path not found: {model_path}")
        model_path = None

    default_size = 224
    default_mode = "rescale"
    model_size_mb = None
    cached_model = None

    if model_path is not None:
        cached_model = _cached_load_model(str(model_path))
        meta = load_model_metadata(model_path=model_path, model=cached_model)
        default_size = int(meta["image_size"][0])
        if meta["mode"] in PREPROCESSING_MODES:
            default_mode = meta["mode"]
        model_size_mb = get_model_size_mb(model_path)
        st.sidebar.metric("Model Size on Disk", f"{model_size_mb:.2f} MB")

    mode = st.sidebar.selectbox(
        "Preprocessing mode",
        options=PREPROCESSING_MODES,
        index=PREPROCESSING_MODES.index(default_mode),
    )
    image_size = st.sidebar.number_input(
        "Input image size (px)",
        min_value=16,
        max_value=1024,
        value=default_size,
        step=16,
    )

    return model_path, cached_model, model_size_mb, int(image_size), mode


def main():
    """Render the Streamlit Retinal OCT Classifier web application."""
    st.set_page_config(
        page_title="Retinal OCT Classifier (AIE231)",
        layout="wide",
    )
    st.title("Retinal OCT Classifier")
    st.caption("AIE231 Neural Networks Project — 4-Class Retinal OCT Classification (CNV, DME, DRUSEN, NORMAL)")
    st.warning(
        "Course project only — not a clinical diagnostic tool. "
        "Do not use these predictions for medical diagnosis or treatment."
    )

    models_dir = ROOT / "models"
    model_path, model, model_size_mb, image_size, mode = _select_model_from_sidebar(
        models_dir
    )

    if model is None or model_path is None:
        st.info(
            "No trained model is currently loaded. Save a trained `.keras`, `.h5`, or "
            "SavedModel directory inside `models/`, or enter a valid model path in the sidebar "
            "to run live predictions."
        )
        return

    uploaded_file = st.file_uploader(
        "Upload a Retinal OCT image",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.info("Upload a `.jpg`, `.jpeg`, or `.png` retinal OCT scan above to classify it.")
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
        class_names=DEFAULT_CLASS_NAMES,
    )

    with col_pred:
        st.subheader("Prediction")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Class", result["predicted_class"])
        m2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
        m3.metric("Inference Time", f"{result['inference_time_ms']:.2f} ms")
        m4.metric("Model Size", f"{model_size_mb:.2f} MB")

        description = CLASS_DESCRIPTIONS.get(result["predicted_class"], "")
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
