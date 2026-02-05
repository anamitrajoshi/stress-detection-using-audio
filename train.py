"""
============================================================
  train.py
  ────────
  Full training loop with:
    • Leave-One-Actor-Out cross-validation  (24 folds)
    • Early stopping  (patience = 7 epochs)
    • Best-model checkpointing per fold
    • Weighted BCE loss  (handles class imbalance)
    • Per-fold metrics printed + aggregated at the end

  Usage
  ─────
      python train.py                  # runs all 24 folds
      python train.py --folds 1 2 3    # run only actors 1, 2, 3 as test

  Output
  ──────
      outputs/
        best_model_fold{i}.pth         – best checkpoint per fold
        training_log.csv               – epoch-level loss / acc history
============================================================
"""

import argparse, csv, os, time
import numpy  as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, classification_report
)

from config          import OUTPUT_DIR, EPOCHS, BATCH_SIZE, LEARNING_RATE
from data_loader     import load_dataset
from model           import StressNet, AudioDataset


# ─── helpers ─────────────────────────────────────────────
def compute_pos_weight(df: pd.DataFrame) -> float:
    """pos_weight = n_negative / n_positive  (for weighted BCE)."""
    counts = df["stress"].value_counts()
    return counts.get(0, 1) / max(counts.get(1, 1), 1)


def evaluate(model, loader, device) -> dict:
    """Run inference on *loader*, return a dict of metrics."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x).squeeze(-1)
            probs  = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(probs)
            all_labels.extend(y.numpy())

    preds_bin = (np.array(all_preds) >= 0.5).astype(int)
    labels    = np.array(all_labels).astype(int)

    return {
        "accuracy" : accuracy_score(labels, preds_bin),
        "precision": precision_score(labels, preds_bin, zero_division=0),
        "recall"   : recall_score(labels, preds_bin, zero_division=0),
        "f1"       : f1_score(labels, preds_bin, zero_division=0),
        "report"   : classification_report(labels, preds_bin, target_names=["non-stress", "stress"]),
    }


# ─── single-fold training ────────────────────────────────
def train_one_fold(
    train_df: pd.DataFrame,
    test_df : pd.DataFrame,
    fold_id : int,
    device  : torch.device,
) -> dict:
    """
    Train on *train_df*, validate on *test_df*.
    Returns the best-epoch test metrics for this fold.
    """
    # datasets & loaders
    train_ds = AudioDataset(train_df, augment=True)
    test_ds  = AudioDataset(test_df,  augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # model, loss, optimiser
    n_feat     = train_ds[0][0].shape[1]          # C dimension from first sample
    model      = StressNet(n_features=n_feat).to(device)
    pos_weight = torch.tensor([compute_pos_weight(train_df)]).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    # early stopping state
    best_f1       = -1.0
    patience_left = 7
    log_rows      = []                            # epoch-level CSV log

    checkpoint_path = os.path.join(OUTPUT_DIR, f"best_model_fold{fold_id}.pth")

    print(f"\n{'='*60}")
    print(f"  FOLD {fold_id}  |  train={len(train_df):,}  test={len(test_df):,}  "
          f"|  pos_weight={pos_weight.item():.2f}")
    print('='*60)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        # ── training pass ──────────────────────────────
        model.train()
        train_loss, n_correct, n_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x).squeeze(-1)
            loss   = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            preds      = (torch.sigmoid(logits) >= 0.5).long()
            n_correct  += (preds == y.long()).sum().item()
            n_total    += x.size(0)

        train_loss /= n_total
        train_acc  = n_correct / n_total

        # ── validation pass ────────────────────────────
        metrics = evaluate(model, test_loader, device)
        scheduler.step(-metrics["f1"])

        elapsed = time.time() - t0
        print(f"  epoch {epoch:>3}  |  loss={train_loss:.4f}  "
              f"train_acc={train_acc:.3f}  "
              f"val_f1={metrics['f1']:.3f}  "
              f"val_acc={metrics['accuracy']:.3f}  "
              f"[{elapsed:.1f}s]")

        log_rows.append({
            "fold": fold_id, "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            **{k: v for k, v in metrics.items() if k != "report"},
        })

        # ── early stopping / checkpoint ────────────────
        if metrics["f1"] > best_f1:
            best_f1       = metrics["f1"]
            patience_left = 7
            torch.save(model.state_dict(), checkpoint_path)
            print(f"           ✓  new best F1 = {best_f1:.3f}  → saved checkpoint")
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"           ⏹  early stop at epoch {epoch}")
                break

    # ── print final classification report ─────────────
    # reload best model for the report
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    best_metrics = evaluate(model, test_loader, device)
    print(best_metrics["report"])

    return best_metrics, log_rows


# ─── main ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="*", type=int, default=None,
                        help="Actor IDs to use as the test fold (default: all 24)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train]  Using device: {device}")

    # load metadata
    df     = load_dataset()
    actors = sorted(df["actor"].unique())

    if args.folds:
        actors = [a for a in actors if a in args.folds]

    # ── cross-validation loop ─────────────────────────
    all_fold_metrics = []
    all_log_rows     = []

    for actor_id in actors:
        test_df  = df[df["actor"] == actor_id].copy()
        train_df = df[df["actor"] != actor_id].copy()

        fold_metrics, log_rows = train_one_fold(train_df, test_df, actor_id, device)
        all_fold_metrics.append(fold_metrics)
        all_log_rows.extend(log_rows)

    # ── save epoch log ───────────────────────────────
    log_path = os.path.join(OUTPUT_DIR, "training_log.csv")
    pd.DataFrame(all_log_rows).to_csv(log_path, index=False)
    print(f"\n[train]  Epoch log saved → {log_path}")

    # ── aggregate cross-validation summary ──────────
    print("\n" + "=" * 60)
    print("  CROSS-VALIDATION SUMMARY  (mean ± std across folds)")
    print("=" * 60)
    for metric in ["accuracy", "precision", "recall", "f1"]:
        vals = [m[metric] for m in all_fold_metrics]
        print(f"  {metric:>10}:  {np.mean(vals):.3f} ± {np.std(vals):.3f}")


if __name__ == "__main__":
    main()
