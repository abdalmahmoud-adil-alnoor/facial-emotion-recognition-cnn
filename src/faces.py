"""Procedural synthetic face generator.

IMPORTANT / honesty note: these are NOT photographs and NOT a real emotion
dataset (no FER2013 etc.). Faces are drawn with PIL primitives so the full
pipeline (generation -> training -> evaluation -> inference) runs anywhere
with no download. Emotion is encoded in eyebrows, eyes and mouth shape,
with random jitter in position, size, brightness and noise so the model
must learn the expression cues rather than memorise one template.
"""
import numpy as np
from PIL import Image, ImageDraw

EMOTIONS = ["angry", "fearful", "happy", "neutral", "sad", "surprised"]
SIZE = 48


def draw_face(emotion: str, rng: np.random.Generator, size: int = SIZE) -> np.ndarray:
    """Draw one synthetic grayscale face for `emotion`. Returns uint8 (size,size)."""
    if emotion not in EMOTIONS:
        raise ValueError(f"unknown emotion {emotion!r}, expected one of {EMOTIONS}")
    s = size / 48.0
    bg = int(rng.integers(35, 80))
    img = Image.new("L", (size, size), bg)
    d = ImageDraw.Draw(img)
    cx, cy = size / 2 + rng.normal(0, 1.2 * s), size / 2 + rng.normal(0, 1.2 * s)
    rx, ry = rng.uniform(14, 17) * s, rng.uniform(17, 20) * s
    skin = int(rng.integers(165, 225))
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=skin, outline=int(skin * 0.55), width=max(1, int(1.5 * s)))
    ink = int(rng.integers(15, 55))
    ex, ey = rx * 0.42, cy - ry * 0.18          # eye offset / height
    brow_y = ey - 4.5 * s
    # --- eyebrows: angle encodes anger / sadness / fear ---
    tilt = {"angry": 3.2, "sad": -2.6, "fearful": -1.6, "surprised": -0.8,
            "happy": 0.4, "neutral": 0.0}[emotion] * s
    raise_ = {"surprised": -2.2, "fearful": -1.6, "happy": -0.6}.get(emotion, 0.0) * s
    for side in (-1, 1):
        x0, x1 = cx + side * ex - side * 4 * s, cx + side * ex + side * 4 * s
        # inner end moves by `tilt` (down for angry, up for sad/fearful)
        d.line([x0, brow_y + raise_ + tilt, x1, brow_y + raise_ - tilt * 0.4],
               fill=ink, width=max(1, int(2 * s)))
    # --- eyes: wide for surprised/fearful, squinted happy, normal otherwise ---
    eye_r = {"surprised": 3.0, "fearful": 2.8, "happy": 1.6, "angry": 1.9}.get(emotion, 2.2) * s
    for side in (-1, 1):
        exx = cx + side * ex
        if emotion == "happy":  # smiling arc eyes
            d.arc([exx - 3.4 * s, ey - 2.6 * s, exx + 3.4 * s, ey + 2.6 * s], 180, 360,
                  fill=ink, width=max(1, int(1.8 * s)))
        else:
            d.ellipse([exx - eye_r, ey - eye_r, exx + eye_r, ey + eye_r], fill=255)
            d.ellipse([exx - eye_r * 0.45, ey - eye_r * 0.45, exx + eye_r * 0.45, ey + eye_r * 0.45], fill=ink)
    # --- nose ---
    d.line([cx, cy - 1 * s, cx - 1.4 * s, cy + 4.5 * s], fill=int(skin * 0.6), width=max(1, int(1.4 * s)))
    # --- mouth: the strongest cue ---
    my, mw = cy + ry * 0.52, rx * rng.uniform(0.42, 0.55)
    w = max(1, int(2.2 * s))
    if emotion == "happy":
        d.arc([cx - mw, my - 5 * s, cx + mw, my + 6 * s], 15, 165, fill=ink, width=w)
        d.chord([cx - mw * 0.8, my - 3 * s, cx + mw * 0.8, my + 5.5 * s], 15, 165, fill=int(ink + 40))
    elif emotion == "sad":
        d.arc([cx - mw, my - 1 * s, cx + mw, my + 9 * s], 195, 345, fill=ink, width=w)
    elif emotion == "angry":
        d.line([cx - mw, my + 2.5 * s, cx + mw, my + 2.5 * s], fill=ink, width=w)
        d.line([cx - mw, my + 2.5 * s, cx - mw * 0.6, my + 0.5 * s], fill=ink, width=w)
        d.line([cx + mw, my + 2.5 * s, cx + mw * 0.6, my + 0.5 * s], fill=ink, width=w)
    elif emotion == "surprised":
        r = rng.uniform(3.2, 4.4) * s
        d.ellipse([cx - r, my - r, cx + r, my + r * 1.25], fill=ink)
    elif emotion == "fearful":
        pts = [(cx - mw + i * (2 * mw / 8), my + (1.6 * s if i % 2 else -0.6 * s)) for i in range(9)]
        d.line(pts, fill=ink, width=w)
    else:  # neutral
        d.line([cx - mw * 0.85, my + 1 * s, cx + mw * 0.85, my + 1 * s], fill=ink, width=w)
    arr = np.asarray(img, dtype=np.float32)
    arr += rng.normal(0, rng.uniform(3, 9), arr.shape)          # sensor-like noise
    arr = np.clip(arr * rng.uniform(0.88, 1.08), 0, 255)
    return arr.astype(np.uint8)


def make_dataset(n_per_class: int = 600, seed: int = 42, size: int = SIZE):
    """Return X (n, size*size) float32 in [0,1], y (n,) int, class names."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label, emotion in enumerate(EMOTIONS):
        for _ in range(n_per_class):
            X.append(draw_face(emotion, rng, size).ravel())
            y.append(label)
    X = np.asarray(X, dtype=np.float32) / 255.0
    y = np.asarray(y)
    idx = rng.permutation(len(y))
    return X[idx], y[idx], EMOTIONS
