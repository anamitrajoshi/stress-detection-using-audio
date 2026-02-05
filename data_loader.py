"""
============================================================
  data_loader.py
  ─────────────
  • Walks DATASET_ROOT and parses every .wav filename.
  • Decodes the 7-part RAVDESS identifier into metadata.
  • Maps each emotion to a binary stress label (0 / 1).
  • Returns a pandas DataFrame ready for the next stage.
============================================================
"""

import glob, os
import pandas as pd
from config import (
    DATASET_ROOT, EMOTION_MAP,
    STRESS_EMOTIONS, NON_STRESS_EMOTIONS,
)


def parse_ravdess_filename(filepath: str) -> dict | None:
    """
    Extract metadata from a single RAVDESS .wav filename.

    Returns None if the file doesn't match the expected 7-part pattern
    (e.g. a stray README inside the folder).
    """
    basename = os.path.splitext(os.path.basename(filepath))[0]
    parts    = basename.split("-")

    if len(parts) != 7:
        return None                          # skip non-conforming files

    modality, vocal_ch, emotion_id, intensity, statement, repetition, actor = parts

    emotion_label = EMOTION_MAP.get(emotion_id)
    if emotion_label is None:
        return None                          # unknown emotion code

    # binary stress label
    if   emotion_label in STRESS_EMOTIONS:
        stress = 1
    elif emotion_label in NON_STRESS_EMOTIONS:
        stress = 0
    else:
        return None                          # ambiguous → drop

    return {
        "filepath"  : filepath,
        "actor"     : int(actor),
        "gender"    : "male" if int(actor) % 2 == 1 else "female",
        "emotion"   : emotion_label,
        "stress"    : stress,                # ← target variable
        "intensity" : "normal" if intensity == "01" else "strong",
        "statement" : int(statement),
        "repetition": int(repetition),
        "vocal_ch"  : "speech" if vocal_ch == "01" else "song",
    }


def load_dataset(root: str = DATASET_ROOT) -> pd.DataFrame:
    """
    Scan *root* recursively for .wav files, parse each one,
    and return a tidy DataFrame.

    Raises FileNotFoundError when the directory is missing or empty.
    """
    wav_files = sorted(glob.glob(os.path.join(root, "**", "*.wav"), recursive=True))

    if not wav_files:
        raise FileNotFoundError(
            f"No .wav files found under '{root}'.\n"
            "Download Audio_Speech_Actors_01-24.zip from Zenodo and "
            "extract it into that path."
        )

    records = [parse_ravdess_filename(f) for f in wav_files]
    df = pd.DataFrame([r for r in records if r is not None])

    print(f"[data_loader]  Loaded {len(df):,} samples from {len(df['actor'].unique())} actors")
    print(df["stress"].value_counts().rename({0: "non-stress", 1: "stress"}).to_string())
    return df


# ── quick smoke-test ─────────────────────────────────────
if __name__ == "__main__":
    df = load_dataset()
    print("\n--- first 10 rows ---")
    print(df.head(10).to_string(index=False))
