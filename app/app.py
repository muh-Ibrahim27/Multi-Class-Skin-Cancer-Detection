"""
Functional Requirement #6 — the GUI.

Streamlit frontend: upload a dermatoscopic image, get
  * a 4-class prediction with calibrated-looking confidence bars,
  * a YOLO bounding box drawn over the lesion,
  * a Grad-CAM overlay showing what the classifier actually looked at.

Run from the project root:
    streamlit run app/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    CLASS_FULL_NAME, CLASS_NAMES, CLASSIFIER_PATH, IMG_SIZE, MALIGNANT, YOLO_WEIGHTS,
)
from src.preprocessing import preprocess, to_model_input  # noqa: E402

st.set_page_config(page_title="Lesion Analyser", page_icon="◎", layout="wide")

# --------------------------------------------------------------- styling
st.markdown(
    """
<style>
  .stApp { background:#12151a; color:#e6e9ef; }
  h1,h2,h3 { font-family:"Cambria",Georgia,serif; letter-spacing:-.01em; }
  .eyebrow { font-family:"Courier New",monospace; font-size:.72rem;
             letter-spacing:.22em; text-transform:uppercase; color:#7d8698; }
  .verdict { border-radius:10px; padding:1.1rem 1.3rem; margin:.4rem 0 1rem; }
  .malignant { background:#3a1418; border:1px solid #8c2b33; }
  .benign    { background:#132a26; border:1px solid #2c6b5c; }
  .verdict-label { font-size:1.55rem; font-weight:700; font-family:Cambria,serif; }
  .verdict-sub { color:#a7b0c0; font-size:.85rem; margin-top:.25rem; }
  .barwrap { margin:.55rem 0; }
  .barhead { display:flex; justify-content:space-between; font-size:.85rem;
             color:#c3c9d6; margin-bottom:.25rem; }
  .bartrack { background:#1e232b; border-radius:3px; height:7px; overflow:hidden; }
  .barfill { height:100%; border-radius:3px; }
  .disclaimer { border-left:3px solid #b8860b; background:#1c1a12;
                padding:.8rem 1rem; font-size:.82rem; color:#cfc9b4;
                border-radius:0 6px 6px 0; }
  .stTabs [data-baseweb="tab"] { font-family:"Courier New",monospace;
                font-size:.75rem; letter-spacing:.12em; text-transform:uppercase; }
</style>
""",
    unsafe_allow_html=True,
)

COLOR = {"BENIGN": "#3f9d84", "MEL": "#d0435a", "BCC": "#d97b2b", "SCC": "#c9a227"}


# --------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Loading classifier…")
def load_classifier():
    if not CLASSIFIER_PATH.exists():
        return None, None
    import tensorflow as tf
    from src.models.classifier import last_conv_layer_name

    model = tf.keras.models.load_model(CLASSIFIER_PATH, compile=False)
    backbone = "efficientnet"
    for key in ("efficientnet", "resnet", "mobilenet"):
        if key in model.name:
            backbone = key
    return model, last_conv_layer_name(backbone)


@st.cache_resource(show_spinner="Loading detector…")
def load_detector():
    if not YOLO_WEIGHTS.exists():
        return None
    from ultralytics import YOLO

    return YOLO(str(YOLO_WEIGHTS))


# --------------------------------------------------------------- helpers
def confidence_bars(probs: np.ndarray) -> None:
    order = np.argsort(probs)[::-1]
    for i in order:
        name, pct = CLASS_NAMES[i], probs[i] * 100
        st.markdown(
            f"""<div class="barwrap">
                  <div class="barhead"><span>{CLASS_FULL_NAME[name]}</span>
                    <span style="font-family:'Courier New',monospace">{pct:5.1f}%</span></div>
                  <div class="bartrack">
                    <div class="barfill" style="width:{pct:.1f}%;background:{COLOR[name]}"></div>
                  </div>
                </div>""",
            unsafe_allow_html=True,
        )


def draw_boxes(img_bgr: np.ndarray, result) -> tuple[np.ndarray, list]:
    out = img_bgr.copy()
    rows = []
    if result.boxes is None or len(result.boxes) == 0:
        return out, rows

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cid = int(box.cls[0])
        conf = float(box.conf[0])
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
        bgr = tuple(int(COLOR[name].lstrip("#")[k:k + 2], 16) for k in (4, 2, 0))

        cv2.rectangle(out, (x1, y1), (x2, y2), bgr, 3)
        tag = f"{name} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), bgr, -1)
        cv2.putText(out, tag, (x1 + 4, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (15, 18, 24), 2)
        rows.append({"class": name, "confidence": round(conf, 3),
                     "box": [x1, y1, x2, y2]})
    return out, rows


def rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="eyebrow">Pipeline</div>', unsafe_allow_html=True)
    st.markdown("### Controls")

    do_hair = st.toggle("Hair removal (DullRazor)", value=True)
    do_clahe = st.toggle("CLAHE contrast", value=True)
    do_denoise = st.toggle("Bilateral denoise", value=True)
    st.divider()
    conf_thres = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    cam_alpha = st.slider("Grad-CAM opacity", 0.0, 1.0, 0.45, 0.05)
    st.divider()

    clf, conv_layer = load_classifier()
    det = load_detector()
    st.markdown('<div class="eyebrow">Models</div>', unsafe_allow_html=True)
    st.write("Classifier:", "loaded" if clf else "not trained")
    st.write("Detector:", "loaded" if det else "not trained")


# --------------------------------------------------------------- main
st.markdown('<div class="eyebrow">Dermatoscopic image analysis</div>', unsafe_allow_html=True)
st.title("Lesion Analyser")

st.markdown(
    '<div class="disclaimer"><b>Research prototype.</b> Trained on HAM10000 '
    "dermatoscopic images. It is not a medical device, has not been clinically "
    "validated, and must not be used to make any diagnostic or treatment decision. "
    "Any skin lesion of concern should be examined by a dermatologist.</div>",
    unsafe_allow_html=True,
)
st.write("")

upload = st.file_uploader("Upload a lesion image", type=["jpg", "jpeg", "png", "bmp"])

if upload is None:
    st.info("Upload a dermatoscopic image to begin. JPG, PNG or BMP.")
    st.stop()

raw = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
if raw is None:
    st.error("That file could not be decoded as an image.")
    st.stop()

clean = preprocess(raw, size=None, hair=do_hair, clahe=do_clahe, bilateral=do_denoise)

left, right = st.columns([1.15, 1], gap="large")

with left:
    tabs = st.tabs(["Original", "Preprocessed", "Detection", "Grad-CAM"])

    with tabs[0]:
        st.image(rgb(raw), use_container_width=True)

    with tabs[1]:
        st.image(rgb(clean), use_container_width=True)
        st.caption(
            "Chain: "
            + " → ".join(
                [n for n, on in
                 (("hair removal", do_hair), ("denoise", do_denoise), ("CLAHE", do_clahe))
                 if on] or ["none"]
            )
        )

    with tabs[2]:
        if det is None:
            st.warning("Train the detector first: `python -m src.train_yolo`")
        else:
            res = det.predict(clean, conf=conf_thres, verbose=False)[0]
            boxed, rows = draw_boxes(clean, res)
            st.image(rgb(boxed), use_container_width=True)
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.caption("No lesion found above the confidence threshold. Lower it in the sidebar.")

    with tabs[3]:
        if clf is None:
            st.warning("Train the classifier first: `python -m src.train_classifier`")
        else:
            from src.models.gradcam import compute_gradcam, overlay_heatmap

            batch = to_model_input(clean, size=IMG_SIZE)
            heat, _, _ = compute_gradcam(clf, batch, conv_layer)
            st.image(rgb(overlay_heatmap(clean, heat, alpha=cam_alpha)), use_container_width=True)
            st.caption(
                "Warm regions drove the prediction. If the heat sits on skin, hair or "
                "the vignette rather than the lesion, the model is exploiting an artefact."
            )

with right:
    st.markdown('<div class="eyebrow">Prediction</div>', unsafe_allow_html=True)

    if clf is None:
        st.warning("No trained classifier available.")
        st.stop()

    probs = clf.predict(to_model_input(clean, size=IMG_SIZE), verbose=0)[0]
    top = CLASS_NAMES[int(np.argmax(probs))]
    conf = float(probs.max())
    malignant = top in MALIGNANT

    st.markdown(
        f"""<div class="verdict {'malignant' if malignant else 'benign'}">
              <div class="verdict-label">{CLASS_FULL_NAME[top]}</div>
              <div class="verdict-sub">
                {conf:.1%} confidence &nbsp;·&nbsp;
                {'Malignant class — clinical review indicated'
                 if malignant else 'Benign class'}
              </div>
            </div>""",
        unsafe_allow_html=True,
    )

    confidence_bars(probs)

    st.divider()
    margin = float(np.sort(probs)[-1] - np.sort(probs)[-2])
    malig_prob = float(sum(probs[CLASS_NAMES.index(c)] for c in MALIGNANT))

    c1, c2 = st.columns(2)
    c1.metric("Total malignant probability", f"{malig_prob:.1%}")
    c2.metric("Margin over runner-up", f"{margin:.1%}")

    if margin < 0.15:
        st.warning("Low margin — the model is not separating the top two classes well.")
