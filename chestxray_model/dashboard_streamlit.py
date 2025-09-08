import io
import os
from typing import List

import numpy as np
import PIL.Image as Image
import streamlit as st
import torch
from torchvision import transforms

from densenet_chestxray import DenseNetChestXRayModel, NIH14_CLASSES, create_default_transforms

# Streamlit app: interactive multi-label predictions with Grad-CAM visualizations
st.set_page_config(page_title="Chest X-ray Multi-label Detector", layout="wide")

@st.cache_resource
def load_model(weights_path: str | None = None, use_pretrained: bool = False, thresholds_path: str | None = None) -> DenseNetChestXRayModel:
    """
    Build and cache the model based on user inputs.
    - If a local NIH14 checkpoint is provided, load it (with metadata such as class names/thresholds)
    - Otherwise, construct a DenseNet with/without ImageNet weights based on the toggle
    """
    if weights_path:
        model = DenseNetChestXRayModel.from_pretrained_nih14(weights_path, thresholds_path=thresholds_path)
    else:
        model = DenseNetChestXRayModel(pretrained=use_pretrained, num_classes=len(NIH14_CLASSES))
    model.eval()
    return model

def to_tensor(img: Image.Image, tx: transforms.Compose) -> torch.Tensor:
    """Convert PIL image to a normalized batch tensor [1,C,H,W]."""
    return tx(img).unsqueeze(0)

st.title("Chest X-ray Multi-label Detection with DenseNet (NIH14)")

# Collapsible panel for model configuration
with st.expander("Model options", expanded=True):
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        weights = st.text_input("Local NIH14 weights path (.pt/.pth)", value="")
    with col2:
        thresholds_path = st.text_input("Optional thresholds JSON path", value="")
    with col3:
        use_pretrained = st.toggle("Download ImageNet backbone", value=False)

# Info message when no trained weights are provided
if not weights and not use_pretrained:
    st.info("Tip: provide a fine-tuned NIH14 checkpoint for meaningful predictions.")

# Construct the model and default transforms
model = load_model(weights if weights.strip() else None, use_pretrained=use_pretrained, thresholds_path=thresholds_path if thresholds_path.strip() else None)
tx = create_default_transforms(224)

# Upload area for a single X-ray image
uploaded = st.file_uploader("Upload chest X-ray (JPG/PNG)", type=["jpg", "jpeg", "png"])
if uploaded:
    img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
    st.image(img, caption="Input X-ray", use_column_width=True)

    # Compute probabilities and thresholded labels
    x = to_tensor(img, tx)
    with torch.no_grad():
        probs = model.predict_proba(x)[0].cpu().numpy()
        labels = model.predict_labels(x)[0].cpu().numpy().astype(bool)

    st.subheader("Predictions")
    # Display top-K classes sorted by probability with boolean labels (thresholded)
    topk = 7
    order = np.argsort(-probs)
    table = {
        "Class": [NIH14_CLASSES[i] for i in order[:topk]],
        "Prob": [float(probs[i]) for i in order[:topk]],
        "Label": [bool(labels[i]) for i in order[:topk]],
    }
    st.dataframe(table)

    # Grad-CAM visualizations
    import matplotlib.pyplot as plt

    st.subheader("Grad-CAM Heatmaps")
    # User selects which classes to visualize (default: top 3 by probability)
    selected: List[int] = st.multiselect(
        "Select classes to visualize",
        options=list(range(len(NIH14_CLASSES))),
        default=list(order[:3]),
        format_func=lambda i: NIH14_CLASSES[i],
    )

    if selected:
        # Enable gradient tracking for CAM
        x.requires_grad_(True)
        cols = st.columns(min(3, len(selected)))
        for idx, class_idx in enumerate(selected):
            cam, _ = model.grad_cam(x, class_index=int(class_idx))
            heatmap = cam[0, 0].cpu().numpy()
            # Overlay CAM (colored) with original image resized to CAM resolution
            heatmap_rgb = (plt.cm.jet(heatmap)[..., :3] * 255).astype(np.uint8)
            base = np.array(img.resize(heatmap.shape[::-1]))
            overlay = (0.35 * heatmap_rgb + 0.65 * base).astype(np.uint8)
            with cols[idx % len(cols)]:
                st.image(overlay, caption=f"{NIH14_CLASSES[class_idx]}: {probs[class_idx]:.3f} | label={bool(labels[class_idx])}")
