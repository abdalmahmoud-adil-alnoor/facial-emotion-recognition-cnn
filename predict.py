"""Inference demo.

  python predict.py                 # classify fresh synthetic faces, one per emotion
  python predict.py --image face.png  # classify your own grayscale face image
"""
import argparse, pickle
from pathlib import Path
import numpy as np
from PIL import Image

from src.faces import EMOTIONS, draw_face

ROOT = Path(__file__).parent


def load():
    with open(ROOT / "models" / "emotion_mlp.pkl", "rb") as f:
        return pickle.load(f)


def predict_image(bundle, arr_uint8):
    img = Image.fromarray(arr_uint8).convert("L").resize((bundle["size"], bundle["size"]))
    x = (np.asarray(img, dtype=np.float32) / 255.0).ravel().reshape(1, -1)
    proba = bundle["model"].predict_proba(x)[0]
    order = np.argsort(proba)[::-1]
    return [(bundle["emotions"][i], float(proba[i])) for i in order]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--image"); a = ap.parse_args()
    bundle = load()
    if a.image:
        arr = np.asarray(Image.open(a.image))
        for name, p in predict_image(bundle, arr):
            print(f"{name:10s} {p:.1%}")
    else:
        rng = np.random.default_rng(99)
        for emotion in EMOTIONS:
            top = predict_image(bundle, draw_face(emotion, rng))[0]
            print(f"true={emotion:10s} predicted={top[0]:10s} confidence={top[1]:.1%}")


if __name__ == "__main__":
    main()
