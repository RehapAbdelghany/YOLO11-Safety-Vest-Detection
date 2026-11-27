"""
Streamlit app: upload an image and detect objects with a trained YOLO11 model.
Author: Rehap Abdelghany Mohamed
Run locally with:  streamlit run app.py
"""

import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent
WEIGHTS_PATH = BASE_DIR / "weights" / "best.pt"


@st.cache_resource(show_spinner="Loading YOLO model...")
def load_model(path: str) -> YOLO:
    return YOLO(path)


def run_detection(model: YOLO, image: Image.Image, conf: float, iou: float):
    """Run inference and return the annotated image plus a list of detections."""
    results = model.predict(np.array(image.convert("RGB")), conf=conf, iou=iou, verbose=False)
    result = results[0]

    # result.plot() returns a BGR numpy array; convert to RGB for display
    annotated = result.plot()[:, :, ::-1]

    detections = []
    for box in result.boxes:
        detections.append(
            {
                "Class": result.names[int(box.cls)],
                "Confidence": round(float(box.conf), 3),
                "Box (x1, y1, x2, y2)": tuple(round(v) for v in box.xyxy[0].tolist()),
            }
        )
    return annotated, detections


def main():
    st.set_page_config(page_title="YOLO Object Detection", page_icon="🔍", layout="wide")
    st.title("🔍 YOLO Object Detection")
    st.caption("Upload an image and the trained YOLO11 model will detect and label objects.")

    if not WEIGHTS_PATH.exists():
        st.error(
            f"Model weights not found at `{WEIGHTS_PATH}`. "
            "Run the notebook's export cell first, or place `best.pt` in the `weights/` folder."
        )
        st.stop()

    with st.sidebar:
        st.header("Settings")
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        iou = st.slider("NMS IoU threshold", 0.10, 0.90, 0.45, 0.05)
        st.markdown("---")
        st.markdown("**Author:** Rehap Abdelghany Mohamed")

    model = load_model(str(WEIGHTS_PATH))

    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        st.info("Waiting for an image...")
        return

    image = Image.open(uploaded)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.image(image, use_container_width=True)

    with st.spinner("Detecting objects..."):
        annotated, detections = run_detection(model, image, conf, iou)

    with col2:
        st.subheader(f"Detections ({len(detections)})")
        st.image(annotated, use_container_width=True)

    if detections:
        st.subheader("Detection details")
        st.dataframe(detections, use_container_width=True)
    else:
        st.warning("No objects detected. Try lowering the confidence threshold.")


if __name__ == "__main__":
    main()
