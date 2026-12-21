"""
Video-level k-fold cross-validation (Experiment E1: evaluation protocol).

Why: with one train/val split there are only 6 validation source videos,
so val accuracy jumps between ~31% and ~61% from one epoch to the next,
and "best epoch on val" picks the luckiest epoch on the same data it
reports. This script

  * splits by SOURCE VIDEO (all clips of one YouTube video, in any class
    folder, stay on the same side), stratified so every fold has
    validation videos from (almost) every class,
  * trains a fresh model per fold for a FIXED number of epochs
    (no checkpoint picking on the validation fold),
  * repeats for several seeds,
  * pools the out-of-fold predictions into one confusion matrix.

Usage:
  python scripts/p3_kfold_eval.py                 # baseline MLP, name E1_kfold_baseline
  python scripts/p3_kfold_eval.py --name E2_xxx   # later experiments: change
                                                  # make_features / make_model below
Outputs: results/<name>/  (summary.txt, per_fold.csv, confusion_matrix.png,
                           curves.png, oof_predictions.csv)
"""
from pathlib import Path
import argparse
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_create_dataset import load_raw_keypoints, create_sequences, video_id  # noqa: E402
from p2_create_dataset import SEQ_LENGTH as SEQ  # noqa: E402
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
RESULTS_ROOT = ROOT / "results"

K = 5
SEEDS = [0, 1, 2]


# ---------------------------------------------------------------- hooks
# Later experiments change only these two functions (one change at a time).
# Experiment E8 (standard skeleton): the worst punch clip (QGvcKJUkunA, 0%) is
# always predicted low_block, and the same person's low_block clip (jxbcQpqzvY0)
# is in the training folds -> the model may key on body proportions (who) instead
# of the movement (what). Rescale every body to one reference skeleton:
# torso length first (scale about the hip centre), then every limb bone set to the
# reference length along its own direction. Joint directions (= the movement) stay.
STANDARD_SKELETON = False      # set by --standard-skeleton
_REF = None
_BONES = [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
          (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
          (23, 25), (25, 27), (27, 29), (27, 31),
          (24, 26), (26, 28), (28, 30), (28, 32)]


def _torso(m):
    return np.linalg.norm((m[:, 11] + m[:, 12]) / 2 - (m[:, 23] + m[:, 24]) / 2, axis=1)


def skeleton_lengths(m):
    """median torso length and bone lengths of one clip (T,33,3)."""
    return np.array([np.median(_torso(m))] +
                    [np.median(np.linalg.norm(m[:, c] - m[:, p], axis=1)) for p, c in _BONES])


def reference_skeleton():
    """Label-free reference: median over all training clips (cached in results/)."""
    global _REF
    if _REF is None:
        f = RESULTS_ROOT / "reference_skeleton.json"
        if f.exists():
            _REF = np.array(json.load(open(f))["lengths"])
        else:
            L = [skeleton_lengths(load_raw_keypoints(p))
                 for p in sorted(INPUT_DIR.glob("*/*.npz"))]
            _REF = np.median(np.array(L), axis=0)
            json.dump({"note": "torso + 18 bone lengths (m), median over training clips",
                       "lengths": _REF.tolist()}, open(f, "w"), indent=1)
    return _REF


def standardize_skeleton(m):
    ref = reference_skeleton()
    m = np.asarray(m, dtype=np.float64).copy()
    hip = (m[:, 23] + m[:, 24]) / 2
    m = hip[:, None] + (m - hip[:, None]) * (ref[0] / np.median(_torso(m)))
    out = m.copy()
    for k, (p, c) in enumerate(_BONES):
        d = m[:, c] - m[:, p]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
        out[:, c] = out[:, p] + d * ref[k + 1]
    return out.astype(np.float32)


CLEAN = False   # option (tested in E15): keypoint clean-up (left/right swap fix, Hampel spikes, Savitzky-Golay)


def clean_motion(motion):
    """(T,33,3) -> same, cleaned with the p1_2 post-processing filters (no bone/height changes)."""
    import keypoint_filters as pp
    m, _ = pp.fix_left_right_swap(np.asarray(motion, dtype=np.float64))
    m, _ = pp.remove_outliers(m)
    if len(m) >= 9:
        m = pp.smooth_sequence(m)
    return m.astype(np.float32)


def make_features(motion):
    """Feature hook: raw world landmarks; E13 cleans them first; E8 rescales to the reference skeleton."""
    if CLEAN:
        motion = clean_motion(motion)
    return standardize_skeleton(motion) if STANDARD_SKELETON else motion


MODEL = "mlp"                  # set by --model


class ActionCNN(nn.Module):
    """
    Experiment E4: temporal 1D-CNN.
    The MLP flattens the 30x99 window, so "wrist moves down" and "wrist moves
    forward" are just different weights on 2970 numbers. Here the 99 joint
    coordinates are channels and the kernels slide along TIME, so the same
    short motion pattern (e.g. the downward sweep of a low block) is detected
    wherever it happens in the window; global pooling over time then makes
    the prediction independent of where in the 1-second window the move falls.
    """
    def __init__(self, in_ch=99, num_classes=6, width=64, dropout=0.3, conv_dropout=0.0,
                 velocity=False):
        super().__init__()
        self.velocity = velocity
        if velocity:
            in_ch = in_ch * 2
        # conv_dropout > 0 (E7): Dropout after every conv block, not only before the head
        self.features = nn.Sequential(
            nn.Conv1d(in_ch, width, kernel_size=5, padding=2),
            nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(conv_dropout),
            nn.Conv1d(width, width, kernel_size=5, padding=2),
            nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(conv_dropout),
            nn.Conv1d(width, width, kernel_size=5, padding=2),
            nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(conv_dropout),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, num_classes))

    def forward(self, x):                      # x: (N, T, 99)
        if self.velocity:
            # E9: add frame-to-frame motion (direction of movement) as 99 more channels
            v = torch.diff(x, dim=1, prepend=x[:, :1])
            x = torch.cat([x, v * VEL_SCALE], 2)
        h = self.features(x.transpose(1, 2))   # (N, width, T)
        h = torch.cat([h.mean(2), h.amax(2)], 1)
        return self.head(h)


def make_model(input_size, num_classes):
    if MODEL == "cnn":
        return ActionCNN(in_ch=99, num_classes=num_classes, conv_dropout=CONV_DROPOUT,
                         velocity=VELOCITY)
    return ActionMLP(input_size=input_size, num_classes=num_classes)


# Experiment E2 (label cleaning): windows in which no wrist/ankle moves more
# than STILL_THRESHOLD metres within the 1-second window are standing still,
# so they are relabelled 'ready' instead of the clip's action label.
# Threshold from the window-motion distribution: 83% of 'ready' windows fall
# below 0.15 m, 8-17% of each action class's windows do.
RELABEL_STILL = False          # set by --relabel-still
STILL_THRESHOLD = 0.15         # metres
END_EFFECTORS = [15, 16, 27, 28]   # left/right wrist, left/right ankle


def window_motion(X):
    """X (N, SEQ, 99) -> (N,) motion range in metres of the most-moving wrist/ankle."""
    P = X.reshape(len(X), X.shape[1], 33, 3)[:, :, END_EFFECTORS, :]
    return np.linalg.norm(P.max(1) - P.min(1), axis=2).max(1)


# Experiment E3 (body-orientation normalisation): rotate every window about
# the vertical (y) axis so that the mean hip line (left hip 23 -> right hip 24)
# over the window points along +x. Removes camera angle / facing direction,
# but keeps the rotation *within* the window (e.g. the hip turn of a side kick),
# which per-frame normalisation would erase.
NORMALIZE_YAW = False          # set by --normalize-yaw
L_HIP, R_HIP = 23, 24


def normalize_yaw(X):
    """X (N, SEQ, 99) -> same shape, each window rotated to a canonical facing."""
    P = X.reshape(len(X), X.shape[1], 33, 3).copy()
    hip = (P[:, :, R_HIP, :] - P[:, :, L_HIP, :]).mean(1)          # (N, 3)
    th = np.arctan2(hip[:, 2], hip[:, 0])[:, None, None]            # angle in x-z plane
    c, s = np.cos(th), np.sin(th)
    x, z = P[..., 0].copy(), P[..., 2].copy()
    P[..., 0] = x * c + z * s
    P[..., 2] = -x * s + z * c
    return P.reshape(X.shape).astype(np.float32)


def window_transform(X):
    return normalize_yaw(X) if NORMALIZE_YAW else X


def window_labels(cls, X, labels):
    """Label of every window of one clip. Baseline: the folder label."""
    y = np.full(len(X), labels[cls], dtype=np.int64)
    if RELABEL_STILL and "ready" in labels:
        y[window_motion(X) < STILL_THRESHOLD] = labels["ready"]
    return y
# ----------------------------------------------------------------------


CLASS_WEIGHT = False
READY_STRIDE = 0


def load_clips():
    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}
    STEP_IDS[:] = [labels[c] for c in STEP_CLASSES if c in labels]
    clips = []  # dict(name, cls, label, vid, X)
    for d in class_dirs:
        for path in sorted(list(d.glob("*.npz")) + list(d.glob("*.npy"))):
            seqs = create_sequences(make_features(load_raw_keypoints(path)))
            if not seqs:
                print(f"  skipped (too short): {d.name}/{path.name}")
                continue
            X = np.asarray(seqs, dtype=np.float32)
            Xd = None
            if READY_STRIDE and d.name == "ready":   # E11: extra training windows for 'ready'
                m = make_features(load_raw_keypoints(path))
                dense = [m[s:s + SEQ].reshape(SEQ, -1) for s in range(0, len(m) - SEQ + 1, READY_STRIDE)]
                Xd = window_transform(np.asarray(dense, dtype=np.float32)) if dense else None
            clips.append(dict(Xd=Xd, name=path.stem, cls=d.name, label=labels[d.name],
                              vid=video_id(path), X=window_transform(X),
                              y=window_labels(d.name, X, labels),
                              motion=window_motion(X)))
    return clips, labels


def make_folds(clips, k, seed):
    """
    Stratified group k-fold over source videos.
    Each video gets a 'primary' class (the non-'ready' class with most windows;
    'ready' clips were mostly cut from other classes' videos). Videos of each
    primary class are shuffled and dealt round-robin to the folds, continuing
    from where the previous class stopped so fold sizes stay even.
    """
    win = {}
    for c in clips:
        win.setdefault(c["vid"], {}).setdefault(c["cls"], 0)
        win[c["vid"]][c["cls"]] += len(c["X"])
    primary = {}
    for vid, counts in win.items():
        non_ready = {k_: v for k_, v in counts.items() if k_ != "ready"}
        pool = non_ready or counts
        primary[vid] = max(pool, key=pool.get)

    rng = np.random.default_rng(seed)
    fold_of, nxt = {}, 0
    for cls in sorted(set(primary.values())):
        vids = sorted(v for v, p in primary.items() if p == cls)
        rng.shuffle(vids)
        for v in vids:
            fold_of[v] = nxt % k
            nxt += 1
    return fold_of


# Experiment E6 (data augmentation): only 31 source videos, train accuracy 97% vs
# cross-validation 65% -> the model memorises people/camera angles. Every training
# batch is changed at random (validation windows are never touched):
#   mirror    x -> -x and left/right joints swapped (left-leg kick -> right-leg kick)
#   rotate    random turn about the vertical axis, +-AUG_YAW degrees (camera angle).
#             Unlike E3 the direction is not removed, the model just sees more angles.
#   scale     body size x0.9-1.1
#   speed     time warp x0.8-1.2 around the window centre (faster/slower movers)
#   noise     gaussian jitter, 1 cm
AUGMENT = False                # set by --augment
# Experiment E7 (regularisation): still a 23-point train/val gap after E6.
WEIGHT_DECAY = 0.0             # set by --weight-decay (AdamW when > 0)
CONV_DROPOUT = 0.0             # set by --conv-dropout
# Experiment E9 (velocity input): punch vs low_block differ in the DIRECTION the
# fist travels (forward vs downward sweep) more than in where it ends up.
VELOCITY = False               # set by --velocity
VEL_SCALE = 10.0               # per-frame motion is ~1 cm; x10 puts it on the scale of positions
AUG_YAW = 45.0
# Experiment E13 (synthetic step): in a poomsae (Taegeuk 1) every block and punch is done
# while stepping into a new stance, but the training blocks/punches are done in place, so
# "legs moving" only ever appears in kick clips (ankle range per second: train punch 0.11 m,
# Taegeuk punch 0.39 m). For punch/low_block/high_block windows one leg is slid along the
# floor by 15-50 cm in a random direction (smooth, like a step), so leg motion alone stops
# meaning "kick". Kick windows are untouched.
STEP_AUG = False               # set by --step-aug
STEP_CLASSES = ("punch", "low_block", "high_block")
STEP_IDS = []                  # filled by load_clips
LEGS = {"L": ([25], [27, 29, 31]), "R": ([26], [28, 30, 32])}   # (knee, ankle/heel/foot)
# Experiment E14 (jitter): landmarks from a small/low-resolution person shake ~3x more
# (median |acceleration| 20 mm/frame^2 in Taegeuk 1 vs 7 in training). Each training window
# gets extra per-frame noise with its own sigma in 0-3 cm.
JITTER_AUG = False             # set by --jitter-aug
# Experiment E16 (bigger steps): Taegeuk 1 steps move a foot ~0.4 m (up to 0.8) and, because
# coordinates are hip-centred, the back foot also slides backwards. E16 = longer steps
# (20-80 cm), the other foot moving the opposite way by 30-60 %, on 70 % of the windows.
BIG_STEP = False               # set by --big-step
# Experiment E17 (kick gate): every kick lifts one foot well above the other; a step does not
# (foot height gap within 1 s: train kicks median 0.5-1.0 m, Taegeuk stepping blocks 0.07-0.12 m).
# At prediction time, if neither foot rises KICK_GATE m above the other in the window, the
# kick classes are ruled out and the best remaining class is taken. Training is unchanged.
KICK_GATE = 0.0                # set by --kick-gate (metres; 0 = off)
KICK_CLASSES = ("front_kick", "side_kick")


def foot_lift(X):
    """X: (N, T, 99) raw windows -> (N,) largest height gap between the two ankles."""
    P = np.asarray(X).reshape(len(X), X.shape[1], 33, 3)
    return np.abs(P[:, :, 27, 1] - P[:, :, 28, 1]).max(1)


def apply_kick_gate(prob, X, names):
    """E17: zero the kick probabilities of windows where no foot leaves the floor."""
    if not KICK_GATE:
        return prob
    prob = prob.copy()
    low = foot_lift(X) < KICK_GATE
    for c in KICK_CLASSES:
        if c in names:
            prob[low, names.index(c)] = 0.0
    return prob / prob.sum(1, keepdims=True)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
            (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR_IDX = list(range(33))
for a_, b_ in LR_PAIRS:
    MIRROR_IDX[a_], MIRROR_IDX[b_] = b_, a_


def synthetic_step(P, sel):
    """E13: slide one leg of the selected windows along the floor, like stepping into a stance."""
    idx = sel.nonzero().flatten()
    if len(idx) == 0:
        return P
    n, T, dev = len(idx), P.shape[1], P.device
    d = (0.20 + 0.60 * torch.rand(n, device=dev)) if BIG_STEP else (0.15 + 0.35 * torch.rand(n, device=dev))
    th = torch.rand(n, device=dev) * 2 * np.pi                      # direction on the floor
    t0 = torch.rand(n, device=dev) * T                              # time of the step
    width = 6 + 8 * torch.rand(n, device=dev)                       # ~0.2-0.5 s
    t = torch.arange(T, device=dev)[None, :]
    prog = torch.sigmoid((t - t0[:, None]) / (width[:, None] / 6))  # 0 -> 1 smoothly
    lift = 0.08 * torch.rand(n, device=dev)[:, None] * torch.sin(np.pi * prog)  # foot clears the floor
    dx = (d * torch.cos(th))[:, None] * prog
    dz = (d * torch.sin(th))[:, None] * prog
    left = torch.rand(n, device=dev) < 0.5
    back = -(0.3 + 0.3 * torch.rand(n, device=dev))[:, None] if BIG_STEP else torch.zeros(n, 1, device=dev)
    for side, (knee, foot) in LEGS.items():
        m = left if side == "L" else ~left
        for mm, f, up in [(m, torch.ones(n, 1, device=dev), True), (~m, back, False)]:
            if not mm.any():
                continue
            rows = idx[mm]
            for j, k in [(j, 0.5) for j in knee] + [(j, 1.0) for j in foot]:
                P[rows, :, j, 0] += k * f[mm] * dx[mm]
                P[rows, :, j, 2] += k * f[mm] * dz[mm]
                if up:
                    P[rows, :, j, 1] -= k * lift[mm]     # MediaPipe world y points down
    return P


def augment(X, y=None):
    """X: (N, T, 99) tensor of training windows -> augmented copy (y: labels, for E13)."""
    N, T, _ = X.shape
    P = X.reshape(N, T, 33, 3).clone()
    dev = X.device
    if STEP_AUG and y is not None:
        sel = torch.isin(y, torch.tensor(STEP_IDS, device=dev)) & (torch.rand(N, device=dev) < (0.7 if BIG_STEP else 0.5))
        P = synthetic_step(P, sel)
    # mirror
    m = torch.rand(N, device=dev) < 0.5
    if m.any():
        Pm = P[m][:, :, MIRROR_IDX]
        Pm[..., 0] = -Pm[..., 0]
        P[m] = Pm
    # rotate about the vertical (y) axis
    th = (torch.rand(N, device=dev) * 2 - 1) * np.deg2rad(AUG_YAW)
    c, s_ = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    x, z = P[..., 0].clone(), P[..., 2].clone()
    P[..., 0] = c * x - s_ * z
    P[..., 2] = s_ * x + c * z
    # scale
    P = P * (0.9 + 0.2 * torch.rand(N, 1, 1, 1, device=dev))
    # speed (linear resampling of the 30 frames around the centre)
    sp = 0.8 + 0.4 * torch.rand(N, 1, device=dev)
    t = ((torch.arange(T, device=dev)[None, :] - (T - 1) / 2) * sp + (T - 1) / 2).clamp(0, T - 1)
    t0 = t.floor().long()
    t1 = (t0 + 1).clamp(max=T - 1)
    w = (t - t0)[:, :, None, None]
    idx = torch.arange(N, device=dev)[:, None]
    P = P[idx, t0] * (1 - w) + P[idx, t1] * w
    # noise
    P = P + 0.01 * torch.randn_like(P)
    if JITTER_AUG:   # E14
        P = P + 0.03 * torch.rand(N, 1, 1, 1, device=dev) * torch.randn_like(P)
    return P.reshape(N, T, 99)


FOLDS_FILE = RESULTS_ROOT / "folds.json"


def frozen_folds(seed):
    """
    [Added for E5] Use the split frozen from E1-E4 (results/folds.json).
    make_folds() picks each video's fold from its window counts, so editing one
    clip (E5 label fix) reshuffled 38 clips into other folds and made E5 not
    comparable with E4. Freezing the split keeps every experiment on the same folds.
    """
    if not FOLDS_FILE.exists():
        return None
    return json.load(open(FOLDS_FILE, encoding="utf-8"))["folds"].get(str(seed))


def stack(clips, train=False):
    """train=True: 'ready' clips use their dense windows (E11) if present."""
    use = [(c["Xd"], np.full(len(c["Xd"]), c["label"])) if train and c.get("Xd") is not None
           else (c["X"], c["y"]) for c in clips]
    X = np.concatenate([u[0] for u in use])
    y = np.concatenate([u[1] for u in use])
    return X, y.astype(np.int64)


def train_fold(Xtr, ytr, Xva, yva, num_classes, seed, device):
    torch.manual_seed(seed)
    model = make_model(Xtr.shape[1] * Xtr.shape[2], num_classes).to(device)
    if WEIGHT_DECAY > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    if CLASS_WEIGHT:   # E10: inverse-frequency weights so rare 'ready' counts as much as the rest
        cnt = np.bincount(ytr, minlength=num_classes).astype(np.float32)
        w = torch.tensor(cnt.sum() / (num_classes * np.maximum(cnt, 1)), device=device)
        crit = nn.CrossEntropyLoss(weight=w)
    else:
        crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
                        batch_size=BATCH_SIZE, shuffle=True, generator=g)
    Xva_t = torch.tensor(Xva).to(device)
    yva_t = torch.tensor(yva).to(device)
    hist = []
    for _ in range(EPOCHS):
        model.train()
        tl, tc = 0.0, 0
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            if AUGMENT:
                X = augment(X, y)
            opt.zero_grad()
            out = model(X)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (out.argmax(1) == y).sum().item()
        model.eval()
        with torch.no_grad():
            out = model(Xva_t)
            vl = nn.functional.cross_entropy(out, yva_t).item()
            va = (out.argmax(1) == yva_t).float().mean().item()
        hist.append((tl / len(ytr), tc / len(ytr), vl, va))
    with torch.no_grad():
        prob = torch.softmax(model(Xva_t), 1).cpu().numpy()
    return prob, np.array(hist)


def per_class(cm):
    rows = []
    for i in range(len(cm)):
        tp, pn, tn = cm[i, i], cm[:, i].sum(), cm[i].sum()
        p = tp / pn if pn else 0.0
        r = tp / tn if tn else 0.0
        rows.append((p, r, 2 * p * r / (p + r) if p + r else 0.0, tn))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="E1_kfold_baseline")
    ap.add_argument("--relabel-still", action="store_true",
                    help="E2: relabel still windows (< STILL_THRESHOLD) as 'ready'")
    ap.add_argument("--normalize-yaw", action="store_true",
                    help="E3: rotate each window to a canonical body facing")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="E7: AdamW weight decay")
    ap.add_argument("--conv-dropout", type=float, default=0.0, help="E7: dropout after each conv block")
    ap.add_argument("--velocity", action="store_true",
                    help="E9: CNN also gets frame-to-frame motion")
    ap.add_argument("--standard-skeleton", action="store_true",
                    help="E8: rescale every body to the reference skeleton")
    ap.add_argument("--augment", action="store_true",
                    help="E6: random mirror / yaw rotation / scale / speed / noise on training windows")
    ap.add_argument("--class-weight", action="store_true",
                    help="E10: inverse-frequency class weights in the loss")
    ap.add_argument("--ready-stride", type=int, default=0,
                    help="E11: training windows of 'ready' clips every N frames (validation unchanged)")
    ap.add_argument("--clean", action="store_true",
                    help="E15: clean keypoints with the keypoint_filters.py filters before windowing")
    ap.add_argument("--step-aug", action="store_true",
                    help="E13: synthetic stepping legs on punch/block windows (needs --augment)")
    ap.add_argument("--kick-gate", type=float, default=0.0,
                    help="E17: rule out kicks when no foot rises this many metres (e.g. 0.2)")
    ap.add_argument("--big-step", action="store_true",
                    help="E16: longer steps that move both feet (with --step-aug)")
    ap.add_argument("--jitter-aug", action="store_true",
                    help="E14: extra 0-3 cm per-frame landmark noise (needs --augment)")
    ap.add_argument("--model", choices=["mlp", "cnn"], default="mlp",
                    help="E4: cnn = temporal 1D-CNN")
    args = ap.parse_args()
    global CLASS_WEIGHT, READY_STRIDE
    CLASS_WEIGHT = args.class_weight
    global CLEAN, STEP_AUG, JITTER_AUG, BIG_STEP, KICK_GATE
    KICK_GATE = args.kick_gate
    BIG_STEP = args.big_step
    CLEAN = args.clean
    STEP_AUG = args.step_aug
    JITTER_AUG = args.jitter_aug
    READY_STRIDE = args.ready_stride
    global RELABEL_STILL, NORMALIZE_YAW, MODEL, AUGMENT, WEIGHT_DECAY, CONV_DROPOUT, STANDARD_SKELETON, VELOCITY
    RELABEL_STILL = args.relabel_still
    NORMALIZE_YAW = args.normalize_yaw
    MODEL = args.model
    AUGMENT = args.augment
    STANDARD_SKELETON = args.standard_skeleton
    VELOCITY = args.velocity
    WEIGHT_DECAY = args.weight_decay
    CONV_DROPOUT = args.conv_dropout
    out_dir = RESULTS_ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips, labels = load_clips()
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    nc = len(names)
    print(f"{len(clips)} clips, {len({c['vid'] for c in clips})} source videos, "
          f"{K} folds x {len(SEEDS)} seeds, {EPOCHS} epochs (fixed)")
    y_all = np.concatenate([c["y"] for c in clips])
    y_folder = np.concatenate([np.full(len(c["X"]), c["label"]) for c in clips])
    print("windows per label:", dict(zip(names, np.bincount(y_all, minlength=nc).tolist())),
          f"| relabelled: {(y_all != y_folder).sum()}")

    cm_total = np.zeros((nc, nc), dtype=int)
    fold_rows, all_hist, oof_rows = [], [], []
    raw_probs, raw_lift, raw_y = [], [], []      # ungated, for threshold analysis (E17)
    for seed in SEEDS:
        fold_of = frozen_folds(seed) or make_folds(clips, K, seed)
        for f in range(K):
            tr = [c for c in clips if fold_of[c["vid"]] != f]
            va = [c for c in clips if fold_of[c["vid"]] == f]
            Xtr, ytr = stack(tr, train=True)
            Xva, yva = stack(va)
            prob, hist = train_fold(Xtr, ytr, Xva, yva, nc, seed, device)
            raw_probs.append(prob); raw_lift.append(foot_lift(Xva)); raw_y.append(yva)
            prob = apply_kick_gate(prob, Xva, names)
            pred = prob.argmax(1)
            for t, p in zip(yva, pred):
                cm_total[t, p] += 1
            acc = (pred == yva).mean()
            macro_f1 = np.mean([r[2] for r in per_class(
                np.bincount(yva * nc + pred, minlength=nc * nc).reshape(nc, nc))
                if r[3] > 0])
            fold_rows.append(dict(seed=seed, fold=f, n_val_videos=len({c["vid"] for c in va}),
                                  n_val_windows=len(yva), acc_final=acc,
                                  macro_f1_final=macro_f1,
                                  acc_best_epoch=hist[:, 3].max(),
                                  best_epoch=int(hist[:, 3].argmax()) + 1))
            all_hist.append(hist)
            i = 0
            for c in va:
                for w in range(len(c["X"])):
                    oof_rows.append((seed, f, names[c["y"][w]], c["cls"], c["name"], w,
                                     f"{c['motion'][w]:.3f}", names[pred[i]],
                                     f"{prob[i].max():.3f}"))
                    i += 1
            print(f"seed {seed} fold {f}: val videos {fold_rows[-1]['n_val_videos']:2d}, "
                  f"windows {len(yva):3d}, acc {acc:.3f} (best epoch {hist[:,3].max():.3f})")

    accs = np.array([r["acc_final"] for r in fold_rows])
    f1s = np.array([r["macro_f1_final"] for r in fold_rows])
    best = np.array([r["acc_best_epoch"] for r in fold_rows])
    pooled = np.trace(cm_total) / cm_total.sum()
    pc = per_class(cm_total)
    lines = [
        f"Experiment: {args.name}",
        f"Protocol: video-level stratified {K}-fold x {len(SEEDS)} seeds, "
        f"{EPOCHS} fixed epochs, no checkpoint selection",
        f"Labels: {'still windows (<%.2f m) relabelled ready' % STILL_THRESHOLD if RELABEL_STILL else 'folder labels'}"
        f" ({(y_all != y_folder).sum()} windows relabelled)",
        f"Features: {'yaw-normalised per window' if NORMALIZE_YAW else 'raw world landmarks'}"
        f"{', rescaled to the reference skeleton' if STANDARD_SKELETON else ''}"
        f"{' + training augmentation (mirror, yaw +-%d deg, scale, speed, noise)' % AUG_YAW if AUGMENT else ''}",
        f"Model: {MODEL} ({sum(p.numel() for p in make_model(SEQ * 99, nc).parameters()):,} parameters)"
        f"{', + velocity channels' if VELOCITY else ''}"
        f"{', conv dropout %.2f' % CONV_DROPOUT if CONV_DROPOUT else ''}"
        f"{', AdamW weight decay %g' % WEIGHT_DECAY if WEIGHT_DECAY else ', Adam'}"
        f"{', class-weighted loss' if CLASS_WEIGHT else ''}"
        f"{', ready training windows every %d frames' % READY_STRIDE if READY_STRIDE else ''}"
        f"{', keypoints cleaned (swap fix + Hampel + Savitzky-Golay)' if CLEAN else ''}"
        f"{', synthetic steps on punch/blocks' if STEP_AUG else ''}{' (big, both feet)' if BIG_STEP else ''}"
        f"{', extra 0-3 cm jitter' if JITTER_AUG else ''}"
        f"{', kick gate: no kick unless a foot rises %.2f m' % KICK_GATE if KICK_GATE else ''}",
        f"Data: {len(clips)} clips, {len({c['vid'] for c in clips})} source videos",
        "",
        f"Fold accuracy (final epoch): mean {accs.mean():.3f}  std {accs.std():.3f}  "
        f"min {accs.min():.3f}  max {accs.max():.3f}",
        f"Fold macro-F1 (final epoch): mean {f1s.mean():.3f}  std {f1s.std():.3f}",
        f"Pooled out-of-fold accuracy: {pooled:.3f} ({np.trace(cm_total)}/{cm_total.sum()})",
        f"[reference] best-epoch-on-val accuracy (optimistic): mean {best.mean():.3f}",
        "",
        f"{'class':<12}{'precision':>10}{'recall':>8}{'f1':>8}{'n':>7}",
    ] + [f"{n:<12}{p:>10.2f}{r:>8.2f}{f:>8.2f}{t:>7}" for n, (p, r, f, t) in zip(names, pc)]
    summary = "\n".join(lines)
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")

    with open(out_dir / "per_fold.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fold_rows[0].keys()))
        w.writeheader()
        w.writerows(fold_rows)
    np.savez(out_dir / "oof_probs.npz", prob=np.concatenate(raw_probs), foot_lift=np.concatenate(raw_lift),
             y=np.concatenate(raw_y), names=np.array(names))
    with open(out_dir / "oof_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        # true = label used in this experiment, folder = clip's folder label
        w.writerow(["seed", "fold", "true", "folder", "clip", "window", "motion_m",
                    "pred", "confidence"])
        w.writerows(oof_rows)
    with open(out_dir / "labels.json", "w", encoding="utf-8") as fh:
        json.dump(labels, fh, indent=2)

    # confusion matrix (counts + row-normalised recall)
    cmn = cm_total / cm_total.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(nc), names, rotation=45, ha="right")
    ax.set_yticks(range(nc), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{args.name}: pooled OOF ({K}-fold x {len(SEEDS)} seeds), acc {pooled:.1%}")
    for i in range(nc):
        for j in range(nc):
            ax.text(j, i, f"{cm_total[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center",
                    fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # learning curves: mean +- std over all folds/seeds
    H = np.stack(all_hist)  # (runs, epochs, 4)
    ep = np.arange(1, EPOCHS + 1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (i_tr, i_va, title) in zip(axs, [(0, 2, "loss"), (1, 3, "accuracy")]):
        for idx, lab in [(i_tr, "train"), (i_va, "val (held-out videos)")]:
            m, s = H[:, :, idx].mean(0), H[:, :, idx].std(0)
            ax.plot(ep, m, label=lab)
            ax.fill_between(ep, m - s, m + s, alpha=0.2)
        ax.set_xlabel("epoch")
        ax.set_title(f"{title} (mean ± std over {len(H)} runs)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=150)
    plt.close(fig)
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
