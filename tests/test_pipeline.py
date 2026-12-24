import numpy as np
import pytest
from src.faces import EMOTIONS, SIZE, draw_face, make_dataset
from src.model import build_mlp


def test_draw_face_shape_and_range():
    rng = np.random.default_rng(0)
    for e in EMOTIONS:
        img = draw_face(e, rng)
        assert img.shape == (SIZE, SIZE) and img.dtype == np.uint8


def test_unknown_emotion_rejected():
    with pytest.raises(ValueError):
        draw_face("bored", np.random.default_rng(0))


def test_dataset_balanced_and_scaled():
    X, y, names = make_dataset(n_per_class=10, seed=1)
    assert X.shape == (60, SIZE * SIZE) and 0 <= X.min() and X.max() <= 1
    assert [int((y == i).sum()) for i in range(6)] == [10] * 6
    assert names == EMOTIONS


def test_model_learns_above_chance():
    X, y, _ = make_dataset(n_per_class=120, seed=2)
    model = build_mlp(seed=2)
    model.set_params(max_iter=25)
    model.fit(X[:576], y[:576])
    acc = model.score(X[576:], y[576:])
    assert acc > 0.5  # chance is 1/6 ≈ 0.167
