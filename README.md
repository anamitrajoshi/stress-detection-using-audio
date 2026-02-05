# 🧠 RAVDESS Audio Stress Detection

A binary stress classifier that works directly on raw `.wav` speech files. Built with PyTorch, librosa, and a CNN → Bi-LSTM architecture.

---

## Project Structure

```
stress_detection/
├── config.py              ← all hyper-parameters & paths (edit DATASET_ROOT here)
├── data_loader.py         ← parses RAVDESS filenames → stress labels
├── feature_extractor.py   ← .wav → MFCC + Mel + Chroma + Contrast matrix
├── model.py               ← PyTorch Dataset + StressNet (CNN-LSTM)
├── train.py               ← leave-one-actor-out cross-validation training loop
├── predict.py             ← single-file inference
├── predict_ensemble.py    ← single-file inference that uses an ensemble of all model fits
├── requirements.txt
└── outputs/               ← created automatically; holds checkpoints + logs
└── audio_samples/         ← contains some audio samples to test the prediction

```

---

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> If you have a GPU, install the matching `torch` + `torchaudio` from https://pytorch.org first.

---

## 2. Download the Dataset

1. Go to **https://zenodo.org/records/1188976**
2. Download **Audio_Speech_Actors_01-24.zip** (~215 MB)
3. Extract it. You should see folders `Actor_01/` … `Actor_24/`, each full of `.wav` files
4. Open **config.py** and set `DATASET_ROOT` to that folder:

```python
DATASET_ROOT = "/path/to/ravdess_audio"   # contains Actor_01/, Actor_02/, ...
```

---

## 3. Quick Sanity Checks (optional)

Run each module independently to make sure everything loads correctly before you kick off training:

```bash
# 3a  Does the loader find & parse files?
python data_loader.py

# 3b  Does feature extraction work on one file?
python feature_extractor.py /path/to/ravdess_audio/Actor_01/03-01-05-01-01-01-01.wav

# 3c  Does the model accept a dummy tensor?
python model.py
```

---

## 4. Train

```bash
# Full 24-fold cross-validation (one fold per actor)
python train.py

# Run only a few folds for a quick smoke-test
python train.py --folds 1 2 3
```

What happens under the hood:
- Each actor takes a turn as the **held-out test set** (leave-one-actor-out).
- The remaining 23 actors form the training set.
- Augmentations (time-shift, noise, pitch-shift, SpecAugment masks) are applied only during training.
- Weighted BCE loss compensates for the class imbalance (fewer stress samples).
- Early stopping with patience = 7 prevents over-fitting.
- Best checkpoint per fold is saved to `outputs/best_model_fold{actor_id}.pth`.
- A full `training_log.csv` is written to `outputs/`.

---

## 5. Predict on a New File

```bash
python predict.py --audio /path/to/some_speech.wav
# auto-picks the first checkpoint in outputs/

python predict.py --audio /path/to/some_speech.wav --checkpoint outputs/best_model_fold3.pth
```

Output example:
```
----------------------------------------
  File        : angry_clip.wav
  Prediction  : stressed
  Confidence  : 87.3 %
----------------------------------------
```

---

### Ensemble prediction (recommended — more robust)
```bash
# Average probabilities across all 24 fold models (default)
python predict_ensemble.py --audio /path/to/some_speech.wav

# Majority voting across all models
python predict_ensemble.py --audio /path/to/some_speech.wav --method voting

# Show per-fold breakdown
python predict_ensemble.py --audio /path/to/some_speech.wav --verbose
```

---

## Design Decisions & Notes

**Stress label mapping** — RAVDESS labels emotions, not stress directly. We map *angry*, *fearful*, and *disgust* → stressed (1), and *neutral*, *calm*, *happy*, *sad*, *surprised* → not stressed (0). This grouping is grounded in the high-arousal / negative-valence quadrant of the circumplex model of affect.

**Leave-one-actor-out CV** — A standard random 80/20 split would let the model memorise individual voices. Holding out entire actors tests whether the model generalises to *unseen speakers*, which is what you need for real-world deployment.

**Feature stack** — MFCCs + deltas capture spectral shape and dynamics; Mel spectrogram preserves energy detail; Chroma adds pitch-class info; Spectral contrast separates harmonic from noisy components. Together they give the CNN a rich "image" to work from.

**CNN → Bi-LSTM** — The CNN extracts local spectro-temporal patterns; the Bi-LSTM then models long-range dependencies in both temporal directions. Global average pooling over time makes the classifier invariant to clip length after the conv layers.
