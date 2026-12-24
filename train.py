"""Generate synthetic faces, train the MLP, evaluate, save model + charts.

Usage: python train.py [--per-class 600] [--seed 42]
Outputs: models/emotion_mlp.pkl, assets/*.png, assets/metrics.json
"""
import argparse, json, pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.faces import EMOTIONS, SIZE, make_dataset
from src.model import build_mlp

ROOT = Path(__file__).parent


def save_charts(model, X_test, y_test, pred, acc):
    assets = ROOT / "assets"; assets.mkdir(exist_ok=True)
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=30, ha="left")
    ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — synthetic faces (accuracy {acc:.1%})")
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im); fig.tight_layout(); fig.savefig(assets / "confusion_matrix.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(model.loss_curve_, color="#2563eb", lw=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss")
    ax.set_title("MLP training loss curve"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(assets / "loss_curve.png", dpi=150); plt.close(fig)

    rng = np.random.default_rng(7)
    idx = rng.choice(len(X_test), 24, replace=False)
    fig, axes = plt.subplots(4, 6, figsize=(10, 6.8))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(X_test[i].reshape(SIZE, SIZE), cmap="gray", vmin=0, vmax=1)
        ok = pred[i] == y_test[i]
        ax.set_title(f"{EMOTIONS[pred[i]]}", color="#15803d" if ok else "#dc2626", fontsize=10)
        ax.axis("off")
    fig.suptitle("Sample predictions on held-out synthetic faces (green = correct, red = wrong)", fontsize=12)
    fig.tight_layout(); fig.savefig(assets / "sample_predictions.png", dpi=150); plt.close(fig)

    # one example of each class, for portfolio/LinkedIn
    from src.faces import draw_face
    fig, axes = plt.subplots(1, 6, figsize=(12, 2.6))
    r = np.random.default_rng(3)
    for ax, e in zip(axes, EMOTIONS):
        ax.imshow(draw_face(e, r), cmap="gray", vmin=0, vmax=255)
        ax.set_title(e, fontsize=12); ax.axis("off")
    fig.suptitle("Synthetic emotion classes (procedurally generated, not photographs)", fontsize=12)
    fig.tight_layout(); fig.savefig(assets / "emotion_classes.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per-class", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    X, y, _ = make_dataset(a.per_class, a.seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=a.seed)
    print(f"dataset: {X.shape[0]} synthetic faces, train {len(X_tr)}, test {len(X_te)}")
    model = build_mlp(a.seed).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    report = classification_report(y_te, pred, target_names=EMOTIONS, output_dict=True)
    print(f"test accuracy: {acc:.4f}")
    print(classification_report(y_te, pred, target_names=EMOTIONS))
    (ROOT / "models").mkdir(exist_ok=True)
    with open(ROOT / "models" / "emotion_mlp.pkl", "wb") as f:
        pickle.dump({"model": model, "emotions": EMOTIONS, "size": SIZE}, f)
    save_charts(model, X_te, y_te, pred, acc)
    metrics = {"accuracy": round(float(acc), 4), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
               "per_class": {e: {k: round(float(report[e][k]), 4) for k in ("precision", "recall", "f1-score")}
                             for e in EMOTIONS},
               "note": "Synthetic procedurally-generated faces; not a real-world FER benchmark."}
    (ROOT / "assets" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("saved models/emotion_mlp.pkl and assets/*.png")


if __name__ == "__main__":
    main()
