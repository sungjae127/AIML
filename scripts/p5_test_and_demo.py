"""
Test-set evaluation + demo video with predictions drawn on the frames.

Input: self-filmed test videos, one folder per class (folder name = true label)
    data/test_videos/<class>/*.mp4
or a single video file (no true label, demo only).

For every video (one pass):
  1. MediaPipe Pose (same settings as p1) -> world landmarks for the model,
     image landmarks for drawing. Videos above ~35 fps are subsampled to
     ~30 fps, because the model was trained on 30-frame (1 s) windows at 30 fps.
  2. Evaluation: 30-frame windows, stride 15 (same as training / CV),
     for every final model found (final_cnn, final_mlp) -> confusion matrix,
     per-class scores, per-video accuracy.
  3. Demo: 30-frame windows, stride 5; each frame gets the average class
     probabilities of all windows that contain it. The frame is drawn with
     the skeleton, predicted label + confidence bars, true label (red when
     wrong) and a timeline strip (true row / predicted row) for the clip.
     All videos are written one after another into one mp4.
  4. Failure snapshots: for every video, the most confident wrong frame.

  python scripts/p5_test_and_demo.py                       # data/test_videos
  python scripts/p5_test_and_demo.py --input some/folder_or_video.mp4 --name trial
Outputs: results/<name>/  (demo.mp4, test_metrics_<model>.txt,
         test_confusion_<model>.png/.csv, per_video.csv, per_frame.csv, failures/*.png)
Pose results are cached in data/test_cache/ so re-runs are fast.
"""
from pathlib import Path
import argparse
import csv
import json
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_kfold_eval as kf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "checkpoints"
CACHE_DIR = ROOT / "data" / "test_cache"
SEQ = 30
EVAL_STRIDE = 15
DEMO_STRIDE = 5
TARGET_FPS = 30

W, H = 1280, 720
VID_W, VID_H = 900, 610          # video area (top-left)
STRIP_Y = 630                    # timeline strip
# BGR colours per class (fixed order of labels.json)
PALETTE = [(60, 160, 240), (80, 200, 80), (200, 120, 40), (60, 60, 220),
           (170, 170, 170), (200, 80, 200), (40, 200, 220), (120, 120, 40)]

mp_pose = mp.solutions.pose


# ------------------------------------------------------------------ pose
def extract(video_path):
    """-> dict(frames, world (n,33,3), img (n,33,3: x,y,vis), fps, size)."""
    key = video_path.resolve().as_posix().replace(":", "").replace("/", "__")
    cache = CACHE_DIR / f"{key}.npz"
    if cache.exists() and cache.stat().st_mtime > video_path.stat().st_mtime:
        d = np.load(cache)
        return dict(frames=d["frames"], world=d["world"], img=d["img"],
                    fps=float(d["fps"]), size=tuple(d["size"]))

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    step = max(1, round(fps / TARGET_FPS)) if fps > TARGET_FPS + 5 else 1   # 60 fps -> every 2nd frame
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    # same settings as p1_create_raw_keypoints.py
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                        enable_segmentation=False, min_detection_confidence=0.5,
                        min_tracking_confidence=0.5)
    frames, world, img = [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                frames.append(i)
                # p1 convention: y flipped
                world.append([(l.x, -l.y, l.z) for l in res.pose_world_landmarks.landmark])
                img.append([(l.x, l.y, l.visibility) for l in res.pose_landmarks.landmark])
        i += 1
    cap.release()
    pose.close()
    out = dict(frames=np.array(frames, dtype=np.int64),
               world=np.array(world, dtype=np.float32).reshape(-1, 33, 3),
               img=np.array(img, dtype=np.float32).reshape(-1, 33, 3),
               fps=fps / step, size=size)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, frames=out["frames"], world=out["world"], img=out["img"],
             fps=out["fps"], size=np.array(size))
    out["step"] = step
    return out


def windows(world, stride):
    starts = list(range(0, len(world) - SEQ + 1, stride))
    if not starts:
        return np.zeros((0, SEQ, 99), np.float32), []
    X = np.stack([world[s:s + SEQ].reshape(SEQ, 99) for s in starts]).astype(np.float32)
    return X, starts


# ------------------------------------------------------------------ models
def load_models(device, ckpt_dir=None):
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else CKPT_DIR
    models = {}
    for name in ["cnn", "mlp"]:
        p = ckpt_dir / f"final_{name}.pth"
        if not p.exists():
            continue
        cfg = json.load(open(ckpt_dir / f"final_{name}.json", encoding="utf-8"))
        kf.MODEL = name
        kf.VELOCITY = cfg.get("velocity", False)   # E9 final CNN also reads motion channels
        m = kf.make_model(SEQ * 99, len(cfg["labels"])).to(device)
        m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m.eval()
        models[name] = (m, cfg["labels"])
    if not models:
        sys.exit("No checkpoints/final_*.pth. Run scripts/p3_train_final.py first.")
    return models


def predict(model, X, device):
    if len(X) == 0:
        return np.zeros((0, 0))
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X).to(device)), 1).cpu().numpy()


# ------------------------------------------------------------------ drawing
def letterbox(frame, w, h):
    fh, fw = frame.shape[:2]
    s = min(w / fw, h / fh)
    nw, nh = int(fw * s), int(fh * s)
    canvas = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh))
    return canvas, s, x0, y0


def draw_frame(frame, lm, prob, names, true_name, title, timeline, t_idx):
    canvas = np.full((H, W, 3), 24, np.uint8)
    vid, s, x0, y0 = letterbox(frame, VID_W, VID_H)
    if lm is not None:
        fh, fw = frame.shape[:2]
        pts = [(int(x0 + x * fw * s), int(y0 + y * fh * s)) for x, y, _ in lm]
        for a, b in mp_pose.POSE_CONNECTIONS:
            if lm[a][2] > 0.3 and lm[b][2] > 0.3:
                cv2.line(vid, pts[a], pts[b], (255, 255, 255), 2, cv2.LINE_AA)
        for (x, y), (_, _, v) in zip(pts, lm):
            if v > 0.3:
                cv2.circle(vid, (x, y), 3, (0, 200, 255), -1, cv2.LINE_AA)
    canvas[:VID_H, :VID_W] = vid

    px = VID_W + 20
    cv2.putText(canvas, title[:34], (px, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    if prob is not None:
        k = int(prob.argmax())
        wrong = true_name is not None and names[k] != true_name
        col = (60, 60, 235) if wrong else (90, 220, 90)
        cv2.putText(canvas, "PRED", (px, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{names[k]}", (px, 112), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{prob[k]:.0%}", (px + 270, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)
        for i, n in enumerate(names):
            y = 170 + i * 42
            cv2.putText(canvas, n, (px, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (px + 120, y - 14), (px + 120 + 160, y + 4), (60, 60, 60), -1)
            cv2.rectangle(canvas, (px + 120, y - 14), (px + 120 + int(160 * prob[i]), y + 4), PALETTE[i], -1)
            cv2.putText(canvas, f"{prob[i]:.0%}", (px + 290, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255) if i == k else (170, 170, 170), 1, cv2.LINE_AA)
        if wrong:
            cv2.rectangle(canvas, (2, 2), (VID_W - 3, VID_H - 3), (60, 60, 235), 4)
    else:
        cv2.putText(canvas, "PRED  (waiting for 1 s)", (px, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
    if true_name is not None:
        cv2.putText(canvas, "TRUE", (px, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
        cv2.putText(canvas, true_name, (px, 485), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 2, cv2.LINE_AA)

    # timeline: true row + predicted row for this clip, cursor at current frame
    gt_row, pred_row = timeline
    n = len(pred_row)
    x_l, x_r = 20, W - 20
    cv2.putText(canvas, "true", (x_l, STRIP_Y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(canvas, "pred", (x_l, STRIP_Y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    bx0, bx1 = x_l + 45, x_r
    for j in range(n):
        xa = bx0 + (bx1 - bx0) * j // n
        xb = bx0 + (bx1 - bx0) * (j + 1) // n
        if gt_row[j] >= 0:
            cv2.rectangle(canvas, (xa, STRIP_Y - 12), (xb, STRIP_Y + 8), PALETTE[gt_row[j]], -1)
        if pred_row[j] >= 0:
            cv2.rectangle(canvas, (xa, STRIP_Y + 28), (xb, STRIP_Y + 48), PALETTE[pred_row[j]], -1)
    cx = bx0 + (bx1 - bx0) * t_idx // max(n, 1)
    cv2.line(canvas, (cx, STRIP_Y - 18), (cx, STRIP_Y + 54), (255, 255, 255), 2)
    for i, nm in enumerate(names):  # legend
        lx = bx0 + i * 175
        cv2.rectangle(canvas, (lx, STRIP_Y + 62), (lx + 14, STRIP_Y + 76), PALETTE[i], -1)
        cv2.putText(canvas, nm, (lx + 20, STRIP_Y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return canvas


# ------------------------------------------------------------------ main
def collect_inputs(inp):
    inp = Path(inp)
    if inp.is_file():
        return [(inp, None)]
    vids = []
    for d in sorted(p for p in inp.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for v in sorted(d.iterdir()):
            if v.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"):
                vids.append((v, d.name))
    return vids


def save_confusion(cm, names, title, path):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data" / "test_videos"))
    ap.add_argument("--name", default="test")
    ap.add_argument("--ckpt-dir", default=None, help="folder with final_*.pth (default checkpoints/)")
    ap.add_argument("--kick-gate", type=float, default=0.0,
                    help="E17: rule out kicks in windows where no foot rises this many metres (e.g. 0.2)")
    ap.add_argument("--no-video", action="store_true", help="metrics only, skip demo.mp4")
    args = ap.parse_args()

    out_dir = ROOT / "results" / args.name
    (out_dir / "failures").mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(device, args.ckpt_dir)
    kf.KICK_GATE = args.kick_gate
    labels = next(iter(models.values()))[1]
    names = [n for n, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    nc = len(names)
    demo_model = models["cnn"][0] if "cnn" in models else next(iter(models.values()))[0]

    inputs = collect_inputs(args.input)
    if not inputs:
        sys.exit(f"No videos in {args.input} (expected <class>/*.mp4)")
    print(f"{len(inputs)} videos, models: {list(models)}")

    cms = {m: np.zeros((nc, nc), int) for m in models}
    per_video, per_frame = [], []
    writer = None
    for vpath, true_name in inputs:
        if true_name is not None and true_name not in labels:
            print(f"  [!] folder '{true_name}' is not a class, skipped")
            continue
        p = extract(vpath)
        n_det = len(p["frames"])
        t = labels[true_name] if true_name else -1
        row = dict(video=vpath.name, true=true_name or "", detected_frames=n_det)

        # ---- evaluation windows (stride 15)
        Xe, _ = windows(p["world"], EVAL_STRIDE)
        for mname, (m, _) in models.items():
            pr = predict(m, Xe, device)
            if len(pr) and mname == "cnn":
                pr = kf.apply_kick_gate(pr, Xe, names)      # E17 (no-op unless --kick-gate)
            if len(pr) and t >= 0:
                pred = pr.argmax(1)
                for q in pred:
                    cms[mname][t, q] += 1
                row[f"{mname}_window_acc"] = round(float((pred == t).mean()), 3)
                row[f"{mname}_video_pred"] = names[int(pr.mean(0).argmax())]
            row[f"{mname}_windows"] = len(pr)
        per_video.append(row)
        print(f"  {true_name or '-':11s} {vpath.name:30s} frames {n_det:4d}  " +
              "  ".join(f"{m}: {row.get(m + '_window_acc', '-')}" for m in models))

        # ---- per-frame probabilities (stride 5, averaged over covering windows)
        Xd, starts = windows(p["world"], DEMO_STRIDE)
        prd = predict(demo_model, Xd, device)
        if len(prd):
            prd = kf.apply_kick_gate(prd, Xd, names)
        acc = np.zeros((n_det, nc))
        cnt = np.zeros(n_det)
        for s, pr in zip(starts, prd):
            acc[s:s + SEQ] += pr
            cnt[s:s + SEQ] += 1
        fprob = np.where(cnt[:, None] > 0, acc / np.maximum(cnt[:, None], 1), np.nan)
        for j in range(n_det):
            if cnt[j] > 0:
                per_frame.append((vpath.name, true_name or "", int(p["frames"][j]),
                                  names[int(fprob[j].argmax())], f"{fprob[j].max():.3f}",
                                  *[f"{v:.3f}" for v in fprob[j]]))
        if args.no_video:
            continue

        # ---- render
        if writer is None:
            writer = cv2.VideoWriter(str(out_dir / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     TARGET_FPS, (W, H))
        det_pos = {int(f): j for j, f in enumerate(p["frames"])}
        cap = cv2.VideoCapture(str(vpath))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
        step = max(1, round(src_fps / p["fps"]))       # same subsampling as extract()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        shown = list(range(0, total, step))
        # timeline rows: frames without a prediction keep the previous one
        pred_row, last = [], -1
        for f in shown:
            j = det_pos.get(f)
            if j is not None and cnt[j] > 0:
                last = int(fprob[j].argmax())
            pred_row.append(last)
        gt_row = [t] * len(shown)
        best_wrong, best_conf = None, -1.0
        cur_j = None
        i, idx = -1, -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % step:
                continue
            idx += 1
            if idx >= len(shown):
                break
            f = i
            j = det_pos.get(f)
            if j is not None and cnt[j] > 0:
                cur_j = j
            lm = p["img"][j] if j is not None else None
            prob = fprob[cur_j] if cur_j is not None else None
            title = f"{vpath.parent.name}/{vpath.name}" if true_name else vpath.name
            img = draw_frame(frame, lm, prob, names, true_name, title, (gt_row, pred_row), idx)
            writer.write(img)
            if prob is not None and t >= 0 and int(prob.argmax()) != t and prob.max() > best_conf:
                best_conf, best_wrong = float(prob.max()), img
        cap.release()
        if best_wrong is not None:
            cv2.imwrite(str(out_dir / "failures" / f"{true_name}__{vpath.stem}.png"), best_wrong)
    if writer is not None:
        writer.release()

    # ---- reports
    for mname, cm in cms.items():
        if cm.sum() == 0:
            continue
        a = np.trace(cm) / cm.sum()
        pc = kf.per_class(cm)
        lines = [f"Test set ({len(per_video)} self-filmed videos), model final_{mname}",
                 f"Window accuracy: {a:.3f} ({np.trace(cm)}/{cm.sum()})",
                 f"Macro-F1: {np.mean([r[2] for r in pc if r[3] > 0]):.3f}", "",
                 f"{'class':<12}{'precision':>10}{'recall':>8}{'f1':>8}{'n':>6}"]
        lines += [f"{n:<12}{pp:>10.2f}{r:>8.2f}{f:>8.2f}{c:>6}" for n, (pp, r, f, c) in zip(names, pc)]
        txt = "\n".join(lines)
        print("\n" + txt)
        (out_dir / f"test_metrics_{mname}.txt").write_text(txt + "\n", encoding="utf-8")
        save_confusion(cm, names, f"Test set, final_{mname}: acc {a:.1%}",
                       out_dir / f"test_confusion_{mname}.png")
        # counts as csv (rows = true, columns = predicted) so report figures can be rebuilt
        with open(out_dir / f"test_confusion_{mname}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["true"] + list(names))
            w.writerows([n] + [int(v) for v in row] for n, row in zip(names, cm))
    if per_video:
        keys = sorted({k for r in per_video for k in r}, key=lambda k: list(per_video[0]).index(k)
                      if k in per_video[0] else 99)
        with open(out_dir / "per_video.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(per_video)
    with open(out_dir / "per_frame.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "true", "frame", "pred", "confidence", *names])
        w.writerows(per_frame)
    print(f"\nSaved: {out_dir}")


if __name__ == "__main__":
    main()
