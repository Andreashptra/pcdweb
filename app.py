import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import time
import io
import matplotlib.pyplot as plt

# ===============================
# KONFIGURASI
# ===============================
IMG_SIZE = 512
THRESHOLD = 0.5

st.set_page_config(
    page_title="Segmentasi Banjir",
    page_icon="🌊",
    layout="wide"
)

# ===============================
# LOAD MODEL
# ===============================
@st.cache_resource
def load_models():
    unet = tf.keras.models.load_model(
        "model/unet_segmentasi_banjir.h5", compile=False
    )
    deeplab = tf.keras.models.load_model(
        "model/deeplab_segmentasi_banjir.h5", compile=False
    )
    return unet, deeplab

model_unet, model_deeplab = load_models()

# ===============================
# METRIK
# ===============================
def iou_score(y_true, y_pred):
    intersection = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()
    return intersection / (union + 1e-7)

def dice_score(y_true, y_pred):
    intersection = np.logical_and(y_true, y_pred).sum()
    return (2 * intersection) / (y_true.sum() + y_pred.sum() + 1e-7)

# ===============================
# CSS
# ===============================
st.markdown("""
<style>
.title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    color: #0a3d62;
}
.subtitle {
    text-align: center;
    color: #576574;
}
.box {
    padding: 20px;
    border-radius: 15px;
    background: white;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ===============================
# JUDUL
# ===============================
st.markdown("<div class='title'>🌊 Segmentasi Banjir</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>U-Net vs DeepLabV3+</div><br>", unsafe_allow_html=True)

# ===============================
# SIDEBAR
# ===============================
st.sidebar.header("⚙️ Pengaturan")

mode = st.sidebar.radio(
    "🧠 Pilih Model",
    ["U-Net", "DeepLabV3+", "Bandingkan Keduanya"]
)

mask_color = st.sidebar.color_picker("🎨 Warna Mask", "#FF0000")
alpha = st.sidebar.slider("🪟 Transparansi", 0.1, 1.0, 0.5)

# ===============================
# UPLOAD FILE
# ===============================
img_file = st.file_uploader("📤 Upload Citra", ["jpg", "png"])
gt_file = st.file_uploader("📤 Upload Ground Truth Mask", ["jpg", "png"])

process_btn = st.button("🚀 Proses Segmentasi")

# ===============================
# PROSES
# ===============================
if img_file and gt_file and process_btn:
    image = Image.open(img_file).convert("RGB")
    img_np = np.array(image)
    img_resized = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized / 255.0

    gt = Image.open(gt_file).convert("L")
    gt = np.array(gt)
    gt = cv2.resize(gt, (IMG_SIZE, IMG_SIZE))
    gt = (gt > 127).astype(np.uint8)

    r, g, b = tuple(int(mask_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
    color_mask = np.zeros_like(img_resized)
    color_mask[:] = [r, g, b]

    st.markdown("## 📊 Hasil Segmentasi")

    models = []
    if mode == "U-Net":
        models = [("U-Net", model_unet)]
    elif mode == "DeepLabV3+":
        models = [("DeepLabV3+", model_deeplab)]
    else:
        models = [("U-Net", model_unet), ("DeepLabV3+", model_deeplab)]

    cols = st.columns(len(models))
    ious, dices, labels = [], [], []

    for idx, (name, model) in enumerate(models):
        start = time.time()
        pred = model.predict(img_norm[np.newaxis, ...])[0]
        infer_time = time.time() - start

        mask = (pred > THRESHOLD).astype(np.uint8).squeeze()

        iou = iou_score(gt, mask)
        dice = dice_score(gt, mask)

        ious.append(iou)
        dices.append(dice)
        labels.append(name)

        overlay = img_resized.copy()
        overlay[mask == 1] = (
            (1 - alpha) * overlay[mask == 1] +
            alpha * color_mask[mask == 1]
        ).astype(np.uint8)

        with cols[idx]:
            st.markdown("<div class='box'>", unsafe_allow_html=True)
            st.image(overlay, caption=name, width=420)
            st.write(f"⏱️ Inferensi: **{infer_time:.2f} detik**")
            st.write(f"📐 IoU: **{iou:.3f}**")
            st.write(f"🎯 Dice: **{dice:.3f}**")
            st.markdown("</div>", unsafe_allow_html=True)

    # ===============================
    # GRAFIK
    # ===============================
    if len(models) > 1:
        st.markdown("## 📈 Perbandingan Model")
        fig, ax = plt.subplots()
        x = np.arange(len(labels))

        ax.bar(x - 0.2, ious, width=0.4, label="IoU")
        ax.bar(x + 0.2, dices, width=0.4, label="Dice")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1)
        ax.legend()

        st.pyplot(fig)

st.markdown("---")
st.markdown("<center>© 2025 | UAS Pengolahan Citra Digital</center>", unsafe_allow_html=True)
