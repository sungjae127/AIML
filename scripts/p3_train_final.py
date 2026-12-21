"""
Train the final model on ALL training clips (no held-out fold).

The model and settings are the ones chosen by cross-validation
(E14: temporal 1D-CNN with position + velocity channels (E9), training augmentation (E6),
class-weighted loss (E10), 'ready' training windows every 3 frames (E11),
synthetic steps on punch/block windows (E13) and extra 0-3 cm landmark jitter (E14),
30 fixed epochs, raw world landmarks, folder labels. E7 regularisation and E8 standard
skeleton did not help and are not used).
Because no data is held out, there is no checkpoint selection: the model
after the last epoch is saved. Its expected accuracy on unseen videos is the
cross-validation estimate (results/E14_step_jitter/summary.txt); the real check is the
self-filmed test set (p5_test_and_demo.py).

  python scripts/p3_train_final.py              # final E14 CNN
  python scripts/p3_train_final.py --e12        # previous final (E12), for comparison
  python scripts/p3_train_final.py --model mlp  # baseline MLP, for comparison on the test set

Saves checkpoints/final_<model>.pth and checkpoints/final_<model>.json (labels + config).
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_kfold_eval as kf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    ap.add_argument("--no-augment", action="store_true", help="train the CNN without augmentation (E4 setting)")
    ap.add_argument("--e12", action="store_true", help="previous final model: no E13 steps, no E14 jitter")
    ap.add_argument("--step-aug", action="store_true", help="(default on) E13 synthetic steps; kept for old commands")
    ap.add_argument("--big-step", action="store_true", help="E16 longer two-foot steps (with --step-aug)")
    ap.add_argument("--jitter-aug", action="store_true", help="(default on) E14 extra jitter; kept for old commands")
    ap.add_argument("--clean", action="store_true", help="E15 keypoint clean-up (also used at test time)")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed (default 0)")
    ap.add_argument("--out-dir", default=None, help="save somewhere other than checkpoints/ (for comparisons)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else CKPT_DIR
    kf.MODEL = args.model
    # E6 augmentation for the final CNN; the baseline MLP stays exactly as provided
    kf.AUGMENT = args.model == "cnn" and not args.no_augment
    kf.VELOCITY = args.model == "cnn"
    kf.CLASS_WEIGHT = args.model == "cnn"          # E10
    kf.READY_STRIDE = 3 if args.model == "cnn" else 0   # E11
    kf.STEP_AUG = args.model == "cnn" and not args.e12    # E13 (final)
    kf.JITTER_AUG = args.model == "cnn" and not args.e12  # E14 (final)
    kf.BIG_STEP = args.big_step                          # E16
    kf.CLEAN = args.clean                                # E15

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips, labels = kf.load_clips()
    X, y = kf.stack(clips, train=True)
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    print(f"Training {args.model} on all {len(clips)} clips: {len(y)} windows"
          f"{' (with augmentation)' if kf.AUGMENT else ''}")
    print("windows per class:", dict(zip(names, np.bincount(y, minlength=len(names)).tolist())))

    torch.manual_seed(args.seed)
    model = kf.make_model(X.shape[1] * X.shape[2], len(labels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=kf.LEARNING_RATE)
    if kf.CLASS_WEIGHT:
        cnt = np.bincount(y, minlength=len(labels)).astype(np.float32)
        w = torch.tensor(cnt.sum() / (len(labels) * np.maximum(cnt, 1)), device=device)
        crit = nn.CrossEntropyLoss(weight=w)
    else:
        crit = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)),
                        batch_size=kf.BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    for ep in range(kf.EPOCHS):
        model.train()
        tl, tc = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if kf.AUGMENT:
                xb = kf.augment(xb, yb)
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(yb)
            tc += (out.argmax(1) == yb).sum().item()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"epoch {ep + 1:2d}/{kf.EPOCHS}  train loss {tl / len(y):.4f}  "
                  f"train acc {tc / len(y):.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / f"final_{args.model}.pth")
    cfg = dict(model=args.model, labels=labels, seq_length=kf.SEQ,
               epochs=kf.EPOCHS, lr=kf.LEARNING_RATE, batch_size=kf.BATCH_SIZE,
               seed=args.seed, n_clips=len(clips), n_windows=int(len(y)), augment=kf.AUGMENT, velocity=kf.VELOCITY,
               class_weight=kf.CLASS_WEIGHT, ready_stride=kf.READY_STRIDE,
               step_aug=kf.STEP_AUG, big_step=kf.BIG_STEP, jitter_aug=kf.JITTER_AUG, clean=kf.CLEAN,
               trained_on=str(kf.INPUT_DIR.relative_to(ROOT)))
    with open(out_dir / f"final_{args.model}.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"Saved: {out_dir / f'final_{args.model}.pth'}")


if __name__ == "__main__":
    main()
