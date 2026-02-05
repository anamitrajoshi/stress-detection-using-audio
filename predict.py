"""
============================================================
  predict.py
  ──────────
  Run inference on a single .wav file using any saved
  fold checkpoint.

  Usage
  ─────
      python predict.py --audio path/to/clip.wav
      python predict.py --audio path/to/clip.wav --checkpoint outputs/best_model_fold3.pth

  Output
  ──────
      Prints the predicted label (stressed / not stressed)
      and the confidence probability.
============================================================
"""

import argparse, os
import torch
import numpy as np
from feature_extractor import extract_features
from model             import StressNet
from config            import OUTPUT_DIR


def predict(audio_path: str, checkpoint_path: str, device: torch.device) -> dict:
    """
    Load model from *checkpoint_path*, extract features from *audio_path*,
    and return prediction details.
    """
    # ── features ─────────────────────────────────────
    feat = extract_features(audio_path, augment=False)          # (C, T)
    x    = torch.from_numpy(feat).unsqueeze(0).unsqueeze(0)     # (1, 1, C, T)
    x    = x.to(device)

    # ── model ────────────────────────────────────────
    n_features = feat.shape[0]
    model      = StressNet(n_features=n_features).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    # ── inference ────────────────────────────────────
    with torch.no_grad():
        logit = model(x).squeeze().item()
        prob  = 1.0 / (1.0 + np.exp(-logit))     # sigmoid

    label = "stressed" if prob >= 0.5 else "not stressed"

    return {
        "label"      : label,
        "probability": round(prob, 4),
        "logit"      : round(logit, 4),
    }


# ─── main ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Predict stress from a .wav file")
    parser.add_argument("--audio",      required=True,  help="Path to .wav audio file")
    parser.add_argument("--checkpoint", default=None,   help="Path to .pth checkpoint (default: first one found in outputs/)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # resolve checkpoint
    if args.checkpoint is None:
        candidates = sorted(
            [f for f in os.listdir(OUTPUT_DIR) if f.endswith(".pth")]
        )
        if not candidates:
            raise FileNotFoundError(
                f"No .pth checkpoint found in '{OUTPUT_DIR}'.\n"
                "Run train.py first."
            )
        args.checkpoint = os.path.join(OUTPUT_DIR, candidates[0])
        print(f"[predict]  Auto-selected checkpoint: {args.checkpoint}")

    # run
    result = predict(args.audio, args.checkpoint, device)

    print("\n" + "─" * 40)
    print(f"  File        : {args.audio}")
    print(f"  Prediction  : {result['label']}")
    print(f"  Confidence  : {result['probability'] * 100:.1f} %")
    print("─" * 40)


if __name__ == "__main__":
    main()
