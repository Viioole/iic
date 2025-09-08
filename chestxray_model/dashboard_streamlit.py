import io
from typing import List

import numpy as np
import PIL.Image as Image
import streamlit as st
import torch
from torchvision import transforms

from densenet_chestxray import DenseNetChestXRayModel, NIH14_CLASSES, create_default_transforms

st.set_page_config(page_title="Chest X-ray Multi-label Detector", layout="wide")

@st.cache_resource
def load_model(weights_path: str | None = None, use_pretrained: bool = False) -> DenseNetChestXRayModel:
    model = DenseNetChestXRayModel(pretrained=use_pretrained, num_classes=len(NIH14_CLASSES))
    if weights_path:
        ckpt = torch.load(weights_path, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model

def to_tensor(img: Image.Image, tx: transforms.Compose) -> torch.Tensor:
    return tx(img).unsqueeze(0)

st.title("Chest X-ray Multi-label Detection with DenseNet")

col_a, col_b = st.columns([2, 1])
with col_a:
    weights = st.text_input("Optional weights path (local file)", value="")
with col_b:
    use_pretrained = st.toggle("Download ImageNet pretrained backbone", value=False, help="Turn on to attempt downloading weights. If your network blocks downloads, leave off.")

if not use_pretrained and not weights:
    st.warning("Running without pretrained weights. Predictions are random until you load a fine-tuned checkpoint.")

model = load_model(weights if weights.strip() else None, use_pretrained=use_pretrained)
tx = create_default_transforms(224)

uploaded = st.file_uploader("Upload chest X-ray (JPG/PNG)", type=["jpg", "jpeg", "png"])
if uploaded:
    img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
    st.image(img, caption="Input X-ray", use_column_width=True)

    x = to_tensor(img, tx)
    with torch.no_grad():
        probs = model.predict_proba(x)[0].cpu().numpy()

    topk = 5
    top_indices = np.argsort(-probs)[:topk]
    st.subheader("Top predictions")
    st.dataframe({
        "Class": [NIH14_CLASSES[i] for i in top_indices],
        "Probability": [float(probs[i]) for i in top_indices],
    })

    import matplotlib.pyplot as plt

    st.subheader("Grad-CAM Heatmaps")
    selected: List[int] = st.multiselect(
        "Select classes to visualize",
        options=list(range(len(NIH14_CLASSES))),
        default=list(top_indices),
        format_func=lambda i: NIH14_CLASSES[i],
    )

    if selected:
        x.requires_grad_(True)
        cols = st.columns(min(3, len(selected)))
        for idx, class_idx in enumerate(selected):
            cam, _ = model.grad_cam(x, class_index=int(class_idx))
            heatmap = cam[0, 0].cpu().numpy()
            heatmap_rgb = (plt.cm.jet(heatmap)[..., :3] * 255).astype(np.uint8)
            base = np.array(img.resize(heatmap.shape[::-1]))
            overlay = (0.35 * heatmap_rgb + 0.65 * base).astype(np.uint8)
            with cols[idx % len(cols)]:
                st.image(overlay, caption=f"{NIH14_CLASSES[class_idx]}: {probs[class_idx]:.3f}")
