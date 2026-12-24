# Facial Emotion Recognition

End-to-end emotion-classification pipeline: procedural face generation →
training → held-out evaluation → inference CLI/demo. Recreated from scratch
as an open-source portfolio project by **Abdalmahmoud Adil Alnoor Suliman**
(Data Analyst / MSc Data Science, Riyadh).

## ⚠️ Honest data & architecture notes (read first)

- **The faces are synthetic.** They are drawn programmatically with PIL
  (`src/faces.py`) — eyebrows, eyes and mouth encode 6 emotions
  (angry, fearful, happy, neutral, sad, surprised) with random jitter in
  position, size, brightness and noise. They are **not photographs** and this
  is **not a FER2013 / real-world benchmark**. Accuracy below only shows the
  pipeline learns the synthetic expression cues.
- **The shipped model is an MLP, not a CNN.** TensorFlow was unavailable in
  the build environment, so the trained model is a scikit-learn
  `MLPClassifier` (256→128 hidden units, Adam, early stopping) on flattened
  48×48 grayscale pixels. `src/model.py::build_cnn()` contains the equivalent
  Keras CNN (3 conv blocks + dropout) — install TensorFlow and retrain on
  this generated data, or better on a real dataset, to use it.

## Results (held-out synthetic test set)

| Metric | Value |
|---|---|
| Train / test faces | 2,880 / 720 (600 per class generated) |
| **Test accuracy** | **97.6%** (synthetic — see note above) |
| Macro F1 | 0.98 |
| Weakest class | sad (recall 0.95), angry (F1 0.97) |

Full per-class metrics: [`assets/metrics.json`](assets/metrics.json).

## Run it

```bash
pip install -r requirements.txt
python train.py            # regenerate data, train, evaluate, save charts+model
python predict.py          # classify fresh synthetic faces (one per emotion)
python predict.py --image face.png   # classify your own image (out-of-distribution caveat)
pip install streamlit && streamlit run app.py   # optional web demo
pytest                     # 4 tests
```

## Structure

```
src/faces.py    procedural synthetic face generator (6 emotions)
src/model.py    MLP (shipped) + Keras CNN definition (optional)
train.py        training + evaluation + charts + metrics.json
predict.py      inference CLI
app.py          optional Streamlit demo
tests/          generator, dataset and learning tests
assets/         confusion matrix, predictions, loss curve, metrics
models/         trained model (emotion_mlp.pkl)
```

## Skills demonstrated

Python · NumPy · scikit-learn · PIL image synthesis · classification
evaluation (confusion matrix, per-class precision/recall/F1) · matplotlib ·
model persistence · CLI + Streamlit demo · pytest

## License

MIT — see [LICENSE](LICENSE).

## Portfolio

Project page: [Facial Emotion Recognition CNN by Abdalmahmoud Adil Alnoor Suliman](https://abdalmahmoud-adil.pages.dev/en/projects/facial-emotion-recognition-cnn/) · [Arabic project page](https://abdalmahmoud-adil.pages.dev/ar/projects/facial-emotion-recognition-cnn/) · [Portfolio](https://abdalmahmoud-adil.pages.dev/en/)
