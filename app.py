"""Live demo: upload a CT slice, pick a method, see the lung mask.

Run:
    streamlit run app.py
"""

import glob
import os
import time

import numpy as np
import streamlit as st
from PIL import Image

from preprocessing import preprocess, preprocess_mask, resize, enhance, denoise
from features import extract
from models import otsu_predict, kmeans_predict, SVMPixelClassifier
from unet import UNetSegmenter
from postprocessing import postprocess
from evaluate import metrics

MODEL_PATH = "outputs/svm_model.joblib"
UNET_PATH = "outputs/unet_model.keras"
EXAMPLES = "data/2d_images"


@st.cache_resource
def load_svm():
    """Load the trained SVM (created by main.py), or None if it does not exist yet."""
    return SVMPixelClassifier.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


@st.cache_resource
def load_unet():
    """Load the trained U-Net (created by main.py), or None if it does not exist yet."""
    return UNetSegmenter.load(UNET_PATH) if os.path.exists(UNET_PATH) else None


def to_input(raw):
    """CT slices in Hounsfield units (.tif) go through the full chain;
    ordinary 8-bit images (.png/.jpg) skip the HU windowing."""
    if raw.dtype != np.uint8 and raw.min() < 0:
        return preprocess(raw)
    gray = raw if raw.ndim == 2 else np.array(Image.fromarray(raw).convert("L"))
    return denoise(enhance(resize(gray.astype(np.uint8))))


def overlay(img, mask, gt=None):
    """Colour the mask on the image. With an expert mask: green = correct, red = false positive, blue = missed."""
    rgb = np.stack([img] * 3, -1).astype(np.float32) / 255
    if gt is None:
        rgb[mask] = rgb[mask] * 0.45 + np.array([0.2, 0.8, 0.2]) * 0.55
    else:
        rgb[mask & gt] = rgb[mask & gt] * 0.4 + np.array([0.2, 0.8, 0.2]) * 0.6
        rgb[mask & ~gt] = [1.0, 0.25, 0.25]
        rgb[~mask & gt] = [0.2, 0.45, 1.0]
    return (rgb * 255).astype(np.uint8)


st.set_page_config(page_title="Lung segmentation in CT", layout="wide")
st.title("Lung segmentation in CT slices")
st.caption("Otsu (baseline) · k-means (clustering) · SVM (trained classifier) · U-Net (deep learning)")

svm, unet = load_svm(), load_unet()
methods = ["Otsu", "k-means"] + (["SVM"] if svm else []) + (["U-Net"] if unet else [])
if svm is None or unet is None:
    st.warning("Trained models not found. Run `python main.py` first to train the SVM and the U-Net.")

col_a, col_b = st.columns([1, 2])
with col_a:
    source = st.radio("Image source", ["Upload a file", "Use an example from the dataset"])
    raw, gt_raw, name = None, None, ""
    if source == "Upload a file":
        up = st.file_uploader("CT slice (.tif in HU, or .png / .jpg)", type=["tif", "tiff", "png", "jpg", "jpeg"])
        up_mask = st.file_uploader("Expert mask (optional, to compute the scores)", type=["tif", "tiff", "png"])
        if up:
            raw, name = np.array(Image.open(up)), up.name
        if up_mask:
            gt_raw = np.array(Image.open(up_mask).convert("L"))
    else:
        files = sorted(glob.glob(os.path.join(EXAMPLES, "*.tif")))
        if files:
            pick = st.selectbox("Slice", [os.path.basename(f) for f in files])
            raw = np.array(Image.open(os.path.join(EXAMPLES, pick)))
            m = os.path.join(EXAMPLES.replace("2d_images", "2d_masks"), pick)
            gt_raw = np.array(Image.open(m)) if os.path.exists(m) else None
            name = pick
        else:
            st.info(f"No example images found in '{EXAMPLES}'.")
    chosen = st.multiselect("Methods", methods, default=methods)

if raw is not None and chosen:
    img = to_input(raw)
    feats = extract(img)
    gt = preprocess_mask(gt_raw) if gt_raw is not None else None
    with col_b:
        st.subheader(name)
        cols = st.columns(len(chosen))
        for c, m in zip(cols, chosen):
            t0 = time.perf_counter()
            if m == "Otsu":
                raw_pred = otsu_predict(img)
            elif m == "k-means":
                raw_pred = kmeans_predict(img, feats)
            elif m == "SVM":
                raw_pred = svm.predict(img, feats)
            else:
                raw_pred = unet.predict(img)
            mask = postprocess(raw_pred)
            ms = (time.perf_counter() - t0) * 1000
            with c:
                st.image(overlay(img, mask, gt), caption=m)
                st.write(f"Lung area: **{100 * mask.mean():.1f}%** of the image")
                st.write(f"Time: **{ms:.0f} ms**")
                if gt is not None:
                    s = metrics(mask, gt)
                    st.write(f"Accuracy {s['accuracy']:.3f} · Precision {s['precision']:.3f} · Recall {s['recall']:.3f} · F1 **{s['f1']:.3f}**")
        if gt is not None:
            st.caption("Green = correct lung · Red = false positive · Blue = missed lung")
