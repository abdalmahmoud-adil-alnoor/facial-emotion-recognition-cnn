"""Model definitions.

Honesty note on architecture: TensorFlow was not available in the build
environment, so the trained/shipped model is a scikit-learn MLPClassifier
(multi-layer perceptron) on flattened 48x48 pixels, labelled as such
everywhere. `build_cnn()` below is the equivalent Keras CNN definition for
anyone who installs TensorFlow and wants to retrain as a true CNN on this
same generated data (or on a real dataset such as FER2013).
"""
from sklearn.neural_network import MLPClassifier


def build_mlp(seed: int = 42) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(256, 128), activation="relu", solver="adam",
        alpha=1e-4, batch_size=64, learning_rate_init=1e-3,
        max_iter=60, early_stopping=True, validation_fraction=0.12,
        random_state=seed,
    )


def build_cnn(input_shape=(48, 48, 1), num_classes: int = 6):
    """Keras CNN equivalent (requires `pip install tensorflow`)."""
    try:
        from tensorflow import keras
    except ImportError as e:  # pragma: no cover
        raise ImportError("TensorFlow not installed; use build_mlp() or pip install tensorflow") from e
    m = keras.Sequential([
        keras.layers.Input(input_shape),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        keras.layers.BatchNormalization(), keras.layers.MaxPool2D(),
        keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        keras.layers.BatchNormalization(), keras.layers.MaxPool2D(),
        keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
        keras.layers.BatchNormalization(), keras.layers.MaxPool2D(),
        keras.layers.Dropout(0.35), keras.layers.Flatten(),
        keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.3),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m
