"""Optional Streamlit demo:  streamlit run app.py
Draw a synthetic face per emotion or upload an image and see predictions.
Falls back to a clear message if streamlit is not installed."""
try:
    import streamlit as st
except ImportError:
    raise SystemExit("Install the demo extra first: pip install streamlit  (or use: python predict.py)")

import numpy as np
from PIL import Image
from predict import load, predict_image
from src.faces import EMOTIONS, draw_face

st.title("Facial Emotion Recognition — demo")
st.caption("Model trained on procedurally generated synthetic faces (not photographs). "
           "Uploads of real faces are out-of-distribution; treat results as a pipeline demo.")
bundle = load()
emotion = st.selectbox("Generate a synthetic face", EMOTIONS)
if st.button("Generate & classify"):
    face = draw_face(emotion, np.random.default_rng())
    st.image(face, width=192)
    st.write({n: round(p, 3) for n, p in predict_image(bundle, face)})
up = st.file_uploader("…or upload a face image", type=["png", "jpg", "jpeg"])
if up:
    arr = np.asarray(Image.open(up))
    st.image(arr, width=192)
    st.write({n: round(p, 3) for n, p in predict_image(bundle, arr)})
