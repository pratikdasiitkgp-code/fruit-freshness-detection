"""
🍎 Fruit Freshness Detector — Streamlit Web App
Run with:  streamlit run app.py
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# ── Page setup ────────────────────────────────
st.set_page_config(page_title="Fruit Freshness Detector", page_icon="🍎", layout="centered")

CLASSES = ["freshapples", "freshbanana", "freshoranges",
           "rottenapples", "rottenbanana", "rottenoranges"]
FRESH_CLASSES = {"freshapples", "freshbanana", "freshoranges"}

LABEL_DISPLAY = {
    "freshapples": "Fresh Apple", "freshbanana": "Fresh Banana", "freshoranges": "Fresh Orange",
    "rottenapples": "Rotten Apple", "rottenbanana": "Rotten Banana", "rottenoranges": "Rotten Orange",
}

# ── Load models (cached so it only loads once) ──
@st.cache_resource
def load_models():
    cnn = load_model("saved_models/cnn_model.h5")
    mobilenet = load_model("saved_models/mobilenet_model.h5")
    return cnn, mobilenet

# ── UI ────────────────────────────────────────
st.title("🍎 Fruit Freshness Detector")
st.write("Upload a fruit image (apple, banana, or orange) to check if it's fresh or rotten.")

model_choice = st.radio("Choose model:", ["MobileNetV2 (recommended)", "CNN (from scratch)"], horizontal=True)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)

    try:
        cnn_model, mobilenet_model = load_models()
    except Exception as e:
        st.error(f"❌ Could not load models: {e}")
        st.info("Make sure 'saved_models/cnn_model.h5' and 'saved_models/mobilenet_model.h5' exist. Run TRAIN.ipynb first.")
        st.stop()

    # Preprocess
    img_resized = image.resize((64, 64))
    arr = np.array(img_resized) / 255.0
    feat = arr.reshape(1, 64, 64, 3)

    # Predict
    model = mobilenet_model if "MobileNet" in model_choice else cnn_model
    preds = model.predict(feat, verbose=0)[0]
    pred_idx = np.argmax(preds)
    pred_label = CLASSES[pred_idx]
    confidence = preds[pred_idx] * 100

    # ── Result ────────────────────────────────
    st.markdown("---")
    is_fresh = pred_label in FRESH_CLASSES
    verdict_color = "green" if is_fresh else "red"
    verdict_text = "FRESH ✅" if is_fresh else "ROTTEN ❌"

    st.markdown(f"### Result: :{verdict_color}[{verdict_text}]")
    st.write(f"**Prediction:** {LABEL_DISPLAY[pred_label]}")
    st.write(f"**Confidence:** {confidence:.1f}%")

    # Probability bar chart
    st.markdown("#### Class Probabilities")
    prob_dict = {LABEL_DISPLAY[c]: float(p * 100) for c, p in zip(CLASSES, preds)}
    st.bar_chart(prob_dict)

else:
    st.info("👆 Upload an image to get started.")

st.markdown("---")
st.caption("Fruit Freshness Detection | M.Tech Food Process Engineering | IIT Kharagpur")
