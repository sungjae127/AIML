"""
Report figures from the saved results (no training here).

  python scripts/make_report_figures.py
Writes results/figures/fig*.png. Re-run after new experiments.
"""
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_kfold_eval as kf  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# palette (validated categorical slots 1-2, light surface) + chart ink
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a8a8a8"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False,
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})
CLASSES = ["front_kick", "high_block", "low_block", "punch", "ready", "side_kick"]
KO = {"front_kick": "앞차기", "high_block": "올려막기", "low_block": "아래막기",
      "punch": "몸통지르기", "ready": "준비서기", "side_kick": "옆차기"}
TICK = [f"{KO[c]}\n{c}" for c in CLASSES]
EXPS = [("E1_kfold_baseline", "E1\n기준선\nMLP"), ("E2_relabel_still", "E2\n정지구간\n재라벨"),
        ("E3_yaw_norm", "E3\n몸 방향\n정규화"), ("E4_cnn", "E4\n1D-CNN"),
        ("E5_label_fix", "E5\n라벨\n오류 수정"), ("E6_augment", "E6\n데이터\n증강"),
        ("E7_regularize", "E7\nweight decay\n+dropout"), ("E8_standard_skeleton", "E8\n표준\n골격"),
        ("E9_velocity", "E9\n속도 입력"), ("E10_class_weight", "E10\n클래스\n가중치"),
        ("E11_ready_dense", "E11\n준비서기\n촘촘히"), ("E12_weight_dense", "E12\nE10+E11"),
        ("E13_step", "E13\n가짜\n걸음"), ("E14_step_jitter", "E14\n+떨림\n증강"),
        ("E15_step_jitter_clean", "E15\n+키포인트\n정리"), ("E16_big_step", "E16\n큰 걸음"),
        ("E17_kick_gate", "E17\n발 높이\n규칙")]
ADOPTED = {"E1_kfold_baseline", "E4_cnn", "E5_label_fix", "E6_augment", "E9_velocity", "E12_weight_dense",
           "E13_step", "E14_step_jitter"}
FINAL, FINAL_LAB = "E14_step_jitter", "E14 최종"


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", name)


def bar_labels(ax, bars, fmt="{:.0f}", horizontal=True):
    for b in bars:
        v = b.get_width() if horizontal else b.get_height()
        if horizontal:
            ax.text(v + ax.get_xlim()[1] * 0.01, b.get_y() + b.get_height() / 2, fmt.format(v),
                    va="center", fontsize=9, color=INK)
        else:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, fmt.format(v),
                    ha="center", va="bottom", fontsize=9, color=INK)


# ---------------------------------------------------------------- fig1 dataset
seg = pd.read_csv(ROOT / "data" / "raw_videos" / "segments.csv", encoding="utf-8-sig")
clips, labels = kf.load_clips()
win = pd.Series({c: sum(len(x["X"]) for x in clips if x["cls"] == c) for c in CLASSES})
vids = seg.groupby("label")["video_id"].nunique().reindex(CLASSES)
secs = seg.groupby("label")["duration_s"].sum().reindex(CLASSES)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, s, title, fmt in [(axs[0], vids, "원본 영상 수 (출처)", "{:.0f}"),
                          (axs[1], secs, "잘라낸 클립 총 길이 (초)", "{:.0f}"),
                          (axs[2], win, "학습 윈도우 수 (30프레임, 간격 15)", "{:.0f}")]:
    bars = ax.barh(range(6), s.values, color=BLUE, height=0.6)
    ax.set_title(title, loc="left")
    ax.set_xlim(0, s.max() * 1.18)
    ax.grid(axis="y", visible=False)
    bar_labels(ax, bars, fmt)
axs[0].set_yticks(range(6), TICK)
axs[0].invert_yaxis()
fig.suptitle(f"데이터셋 구성: YouTube {seg['video_id'].nunique()}개 영상에서 클립 {len(seg)}개", x=0.01,
             ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout()
save(fig, "fig1_dataset.png")

# ---------------------------------------------------------------- fig2 funnel
stages = [("1차 후보 (제목 검색)", 38), ("다운로드 가능", 36), ("다운로드 시도", 34),
          ("다운로드 성공", 28), ("검수 통과 (사용)", 14),
          ("2차 후보 (썸네일 사전 검수)", 24), ("다운로드 성공 ", 22), ("검수 통과 (사용) ", 17)]
fig, ax = plt.subplots(figsize=(8, 3.8))
y = np.arange(len(stages))
cols = [BLUE] * 5 + [ORANGE] * 3
bars = ax.barh(y, [v for _, v in stages], color=cols, height=0.62)
ax.set_yticks(y, [s for s, _ in stages])
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlim(0, 44)
bar_labels(ax, bars)
ax.text(19, 4, "1차: 제목만 보고 고름\n→ 사용률 37% (14/38)", color=INK2, fontsize=9, va="center")
ax.text(19, 7, "2차: 썸네일로 먼저 거름\n→ 사용률 71% (17/24)", color=INK2, fontsize=9, va="center")
ax.set_xlabel("영상 수")
ax.set_title("데이터 수집 과정: 2차 수집에서 사전 검수로 사용률이 올라감", loc="left")
save(fig, "fig2_collection_funnel.png")

# exclusion reasons
ex = pd.read_csv(ROOT / "data" / "raw_videos" / "excluded.csv", encoding="utf-8-sig")


def reason(r):
    r = r.lower()
    for key, lab in [("animat", "애니메이션"), ("duplicate", "재업로드 중복"),
                     ("incomplete", "다운로드 불완전"), ("poomsae", "여러 동작 혼합"),
                     ("sparring", "다른 형태의 동작"), ("close-up", "클로즈업만"),
                     ("people", "여러 명 등장"), ("crowded", "여러 명 등장"),
                     ("instructor", "여러 명 등장"), ("group", "여러 명 등장"),
                     ("upper body", "신체 일부만"), ("cropped", "신체 일부만")]:
        if key in r:
            return lab
    return "기타"


cnt = ex["reason"].map(reason).value_counts()
fig, ax = plt.subplots(figsize=(7, 3.2))
bars = ax.barh(range(len(cnt)), cnt.values, color=BLUE, height=0.6)
ax.set_yticks(range(len(cnt)), cnt.index)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlim(0, cnt.max() * 1.15)
bar_labels(ax, bars)
ax.set_xlabel("제외한 영상 수")
ax.set_title(f"검수에서 제외한 영상 {len(ex)}개의 이유", loc="left")
save(fig, "fig3_exclusion_reasons.png")

# ---------------------------------------------------------------- fig4 experiments
pf = {e: pd.read_csv(RES / e / "per_fold.csv") for e, _ in EXPS}
fig, ax = plt.subplots(figsize=(17, 4.8))
rng = np.random.default_rng(0)
for i, (e, lab) in enumerate(EXPS):
    a = pf[e]["acc_final"].values * 100
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(a)), a, s=22, color=GRAY, zorder=2,
               edgecolor="white", linewidth=0.8)
    c = BLUE if e in ADOPTED else ORANGE
    ax.errorbar(i + 0.28, a.mean(), yerr=a.std(), fmt="o", color=c, ms=8, capsize=5, lw=2, zorder=3)
    ax.text(i + 0.28, a.mean() + a.std() + 1.5, f"{a.mean():.1f}%", ha="center", va="bottom",
            fontsize=10, color=INK, fontweight="bold")
ax.axhline(61.3, color=INK2, ls=(0, (4, 3)), lw=1)
ax.text(len(EXPS) + 0.55, 60.3, "E0 단일 분할\n61.3%\n(낙관적)", ha="right", va="top", fontsize=8.5, color=INK2)
ax.axhline(100 / 6, color=AXIS, lw=1)
ax.text(len(EXPS) + 0.55, 17.5, "무작위 추측 16.7%", ha="right", fontsize=8.5, color=INK2)
ax.set_xticks(range(len(EXPS)), [l for _, l in EXPS])
ax.set_xlim(-0.5, len(EXPS) + 0.6)
ax.set_ylim(10, 95)
ax.set_ylabel("검증 정확도 (%)")
ax.set_title("실험별 정확도: 회색 점 = fold 15개(5-fold × 3시드), 막대 = 평균 ± 표준편차\n파랑 = 채택, 주황 = 미채택", loc="left")
ax.grid(axis="x", visible=False)
save(fig, "fig4_experiments.png")

# ---------------------------------------------------------------- fig5 per-class recall E1 vs E4
def recall_from_oof(e):
    d = pd.read_csv(RES / e / "oof_predictions.csv")
    return (d["pred"] == d["true"]).groupby(d["true"]).mean().reindex(CLASSES) * 100


r1, r4 = recall_from_oof("E1_kfold_baseline"), recall_from_oof(FINAL)
fig, ax = plt.subplots(figsize=(8, 3.8))
yy = np.arange(6)
for i in range(6):
    ax.plot([r1.iloc[i], r4.iloc[i]], [i, i], color=AXIS, lw=2, zorder=1)
ax.scatter(r1, yy, s=70, color=ORANGE, zorder=2, label="E1 MLP", edgecolor="white", linewidth=2)
ax.scatter(r4, yy, s=70, color=BLUE, zorder=3, label=FINAL_LAB, edgecolor="white", linewidth=2)
for i in range(6):
    d = r4.iloc[i] - r1.iloc[i]
    ax.text(max(r1.iloc[i], r4.iloc[i]) + 2, i, f"{d:+.0f}%p", va="center", fontsize=9,
            color=INK, fontweight="bold" if abs(d) >= 10 else "normal")
ax.set_yticks(yy, TICK)
ax.invert_yaxis()
ax.set_xlim(25, 100)
ax.set_xlabel("재현율 (%, fold 결과 합산)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper left", ncol=2)
ax.set_title(f"클래스별 재현율 변화 (E1 기준선 → {FINAL_LAB})", loc="left")
save(fig, "fig5_recall_E1_vs_final.png")

# ---------------------------------------------------------------- fig6 confusion E1 vs E4
def cm_from_oof(e):
    d = pd.read_csv(RES / e / "oof_predictions.csv")
    cm = pd.crosstab(d["true"], d["pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    return cm.values


fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
for ax, (e, title) in zip(axs, [("E1_kfold_baseline", "E1 기준선 MLP"), (FINAL, FINAL_LAB)]):
    cm = cm_from_oof(e)
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(6), [KO[c] for c in CLASSES], rotation=35, ha="right")
    ax.set_yticks(range(6), [KO[c] for c in CLASSES])
    ax.set_xlabel("예측")
    ax.set_ylabel("정답")
    ax.set_title(f"{title}  (정확도 {np.trace(cm) / cm.sum():.1%})", loc="left")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{cmn[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.5 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
# highlight the main confusion pair
for ax in axs:
    ax.add_patch(plt.Rectangle((2.5, 1.5), 1, 1, fill=False, ec=ORANGE, lw=2.5))
    ax.add_patch(plt.Rectangle((1.5, 2.5), 1, 1, fill=False, ec=ORANGE, lw=2.5))
fig.suptitle("혼동 행렬 (행 기준 비율, 5-fold × 3시드 합산) — 주황 테두리: 아래막기 ↔ 몸통지르기",
             x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
fig.tight_layout()
save(fig, "fig6_confusion_E1_vs_final.png")

# ---------------------------------------------------------------- fig7 curves
# recompute nothing: curves were saved only as png per run, so rebuild from per-epoch
# history is not stored; show final-epoch vs best-epoch gap instead (selection bias).
fig, ax = plt.subplots(figsize=(8, 6.6))
for i, (e, lab) in enumerate(EXPS):
    fin = pf[e]["acc_final"].mean() * 100
    best = pf[e]["acc_best_epoch"].mean() * 100
    ax.plot([fin, best], [i, i], color=AXIS, lw=2)
    ax.scatter([fin], [i], s=70, color=BLUE, zorder=3, edgecolor="white", linewidth=2,
               label="30에폭 고정 (보고하는 값)" if i == 0 else None)
    ax.scatter([best], [i], s=70, color=ORANGE, zorder=3, edgecolor="white", linewidth=2,
               label="검증 최고 에폭 선택 (낙관적)" if i == 0 else None)
    ax.text(best + 1, i, f"+{best - fin:.1f}%p", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(EXPS)), [l.replace("\n", " ") for _, l in EXPS])
ax.invert_yaxis()
ax.set_xlim(50, 86)
ax.set_xlabel("fold 평균 정확도 (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=9)
gaps = [(pf[e]["acc_best_epoch"].mean() - pf[e]["acc_final"].mean()) * 100 for e, _ in EXPS]
ax.set_title(f"검증 데이터로 최고 에폭을 고르면 정확도가 {min(gaps):.0f}~{max(gaps):.0f}%p 부풀려짐", loc="left")
save(fig, "fig7_selection_bias.png")

# ---------------------------------------------------------------- fig8 E2 rationale + result
mot = pd.Series({c: np.concatenate([x["motion"] for x in clips if x["cls"] == c]) for c in CLASSES})
fig, axs = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axs[0]
bp = ax.boxplot([mot[c] for c in CLASSES], vert=False, widths=0.55, patch_artist=True,
                showfliers=False, medianprops=dict(color=INK, lw=1.5),
                boxprops=dict(facecolor="#cce3fd", edgecolor=BLUE), whiskerprops=dict(color=BLUE),
                capprops=dict(color=BLUE))
ax.set_yticks(range(1, 7), TICK)
ax.invert_yaxis()
ax.axvline(kf.STILL_THRESHOLD, color=ORANGE, lw=2)
ax.text(kf.STILL_THRESHOLD + 0.03, 4.45, "기준 0.15 m", color=INK, fontsize=9)
ax.set_xlabel("1초 윈도우 안 손목·발목 최대 이동 범위 (m)")
ax.grid(axis="y", visible=False)
ax.set_title("E2 근거: 윈도우별 움직임 크기 분포", loc="left")
ax = axs[1]
cmp = {"준비서기 클립": (40.6, 60.9), "동작 클립의\n움직이는 구간": (61.2, 57.4),
       "동작 클립의\n정지 구간": (52.7, 36.0), "전체": (59.3, 55.5)}
x = np.arange(len(cmp))
b1 = ax.bar(x - 0.19, [v[0] for v in cmp.values()], 0.36, color=ORANGE, label="E1")
b2 = ax.bar(x + 0.19, [v[1] for v in cmp.values()], 0.36, color=BLUE, label="E2")
bar_labels(ax, list(b1) + list(b2), "{:.0f}", horizontal=False)
ax.set_xticks(x, list(cmp))
ax.set_ylim(0, 75)
ax.set_ylabel("정확도 (%)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right", ncol=2)
ax.set_title("E2 결과: 준비서기는 좋아졌지만 나머지가 더 나빠짐", loc="left")
fig.tight_layout()
save(fig, "fig8_E2_relabel.png")

# ---------------------------------------------------------------- fig9 E3 by facing
fac = {"정면\n(45° 미만, 22클립)": (55.2, 48.0), "비스듬히\n(45~90°, 11클립)": (73.2, 69.0),
       "측면·뒷면\n(90° 이상, 9클립)": (55.6, 62.4)}
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(len(fac))
b1 = ax.bar(x - 0.19, [v[0] for v in fac.values()], 0.36, color=ORANGE, label="E1")
b2 = ax.bar(x + 0.19, [v[1] for v in fac.values()], 0.36, color=BLUE, label="E3")
bar_labels(ax, list(b1) + list(b2), "{:.0f}", horizontal=False)
ax.set_xticks(x, list(fac))
ax.set_ylim(0, 85)
ax.set_ylabel("정확도 (%)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", ncol=2)
ax.set_title("E3 결과: 측면 촬영은 +6.8%p, 정면 촬영은 -7.2%p", loc="left")
save(fig, "fig9_E3_by_facing.png")

# ---------------------------------------------------------------- fig10 E5-E9 improvement path
steps = [("E4_cnn", "E4 1D-CNN"), ("E5_label_fix", "E5 라벨 오류 수정"), ("E6_augment", "E6 + 데이터 증강"),
         ("E7_regularize", "E7 + weight decay·dropout"), ("E8_standard_skeleton", "E8 + 표준 골격"),
         ("E9_velocity", "E9 + 속도 입력 (최종)")]
base = pd.read_csv(RES / "E5_label_fix" / "per_fold.csv")
fig, axs = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
for i, (e, lab) in enumerate(steps):
    d = pd.read_csv(RES / e / "per_fold.csv")
    m, sd = d["acc_final"].mean() * 100, d["acc_final"].std() * 100
    c = BLUE if e in ADOPTED else ORANGE
    ax.errorbar(m, i, xerr=sd, fmt="o", color=c, ms=8, capsize=4, lw=2)
    better = int(((d["acc_final"].values - base["acc_final"].values) > 0).sum()) if e != "E5_label_fix" and e != "E4_cnn" else None
    note = f"{m:.1f}%" + (f"   (E5보다 나은 fold {better}/15)" if better is not None else "")
    ax.text(m + sd + 1, i, note, va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(steps)), [l for _, l in steps])
ax.invert_yaxis()
ax.set_xlim(50, 100)
ax.set_xlabel("fold 평균 정확도 ± 표준편차 (%)")
ax.grid(axis="y", visible=False)
ax.set_title("E5~E9: 파랑 = 채택, 주황 = 미채택", loc="left")
ax = axs[1]
tab = pd.DataFrame({lab: recall_from_oof(e) for e, lab in [("E4_cnn", "E4"), ("E6_augment", "E6"), ("E9_velocity", "E9")]})
w = 0.26
for k, (col, c) in enumerate(zip(tab.columns, [GRAY, ORANGE, BLUE])):
    ax.barh(np.arange(6) + (k - 1) * w, tab[col], height=w - 0.03, color=c, label=col)
ax.set_yticks(range(6), [KO[c] for c in CLASSES])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("재현율 (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="center right", fontsize=9)
ax.set_title("클래스별 재현율: E4 → E6 → E9", loc="left")
fig.tight_layout()
save(fig, "fig10_E5_E9_path.png")

# ---------------------------------------------------------------- fig11 punch clips
clips_order = None
fig, ax = plt.subplots(figsize=(9, 3.8))
runs = [("E6_augment", "E6 증강", GRAY), ("E8_standard_skeleton", "E8 표준 골격", ORANGE), ("E9_velocity", "E9 속도 입력", BLUE)]
vals = {}
for e, lab, c in runs:
    d = pd.read_csv(RES / e / "oof_predictions.csv")
    d = d[d["true"] == "punch"]
    vals[lab] = (d["pred"] == "punch").groupby(d["clip"]).mean() * 100
tab = pd.DataFrame(vals).sort_values("E6 증강", ascending=False)
w = 0.26
for k, (e, lab, c) in enumerate(runs):
    bars = ax.barh(np.arange(len(tab)) + (k - 1) * w, tab[lab], height=w - 0.03, color=c, label=lab)
    for b, v in zip(bars, tab[lab]):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}", va="center", fontsize=7.5, color=INK2)
ax.set_yticks(range(len(tab)), tab.index)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("몸통지르기 클립별 재현율 (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("몸통지르기 클립별: E9는 반대지르기(3NbpF2P_T1E)와 QGvcKJUkunA를 개선, _Gqg8JZEbSM은 하락", loc="left")
save(fig, "fig11_punch_clips.png")


# ---------------------------------------------------------------- fig12 ready (E10-E12)
def prf_ready(e):
    d = pd.read_csv(RES / e / "oof_predictions.csv")
    tp = ((d["true"] == "ready") & (d["pred"] == "ready")).sum()
    return (tp / max((d["pred"] == "ready").sum(), 1) * 100, tp / (d["true"] == "ready").sum() * 100,
            pd.read_csv(RES / e / "per_fold.csv")["acc_final"].mean() * 100)
runs = [("E9_velocity", "E9"), ("E10_class_weight", "E10 가중치"), ("E11_ready_dense", "E11 촘촘히"),
        ("E12_weight_dense", "E12 둘 다 (채택)")]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw=dict(width_ratios=[1.1, 1]))
ax = axs[0]
vals = [prf_ready(e) for e, _ in runs]
w = 0.38
x = np.arange(len(runs))
for k, (idx, lab, c) in enumerate([(1, "준비서기 재현율", BLUE), (0, "준비서기 정밀도", GRAY)]):
    bars = ax.bar(x + (k - 0.5) * w, [v[idx] for v in vals], width=w - 0.04, color=c, label=lab)
    for b, v in zip(bars, [v[idx] for v in vals]):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=INK)
for i, v in enumerate(vals):
    ax.text(i, 92, f"전체 {v[2]:.1f}%", ha="center", fontsize=9, color=INK2)
ax.set_xticks(x, [l for _, l in runs])
ax.set_ylim(0, 100)
ax.set_ylabel("%")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", fontsize=9, bbox_to_anchor=(0, 0.88))
ax.set_title("준비서기: 재현율은 약 2배, 전체 정확도는 그대로", loc="left")
ax = axs[1]
tab = {}
for e, lab in [("E9_velocity", "E9"), ("E12_weight_dense", "E12")]:
    d = pd.read_csv(RES / e / "oof_predictions.csv")
    d = d[d["true"] == "ready"]
    tab[lab] = (d["pred"] == "ready").groupby(d["clip"]).mean() * 100
    n = d.groupby("clip").size() // 3
tab = pd.DataFrame(tab).sort_values("E12", ascending=False)
for k, (col, c) in enumerate([("E9", GRAY), ("E12", BLUE)]):
    bars = ax.barh(np.arange(len(tab)) + (k - 0.5) * w, tab[col], height=w - 0.04, color=c, label=col)
    for b, v in zip(bars, tab[col]):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}", va="center", fontsize=7.5, color=INK2)
ax.set_yticks(range(len(tab)), [f"{c} ({n[c]}구간)" for c in tab.index])
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.set_xlabel("준비서기 클립별 재현율 (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("클립별: NlsERBPIUWw는 크게 개선, 3개 클립은 그대로 0%", loc="left")
fig.tight_layout()
save(fig, "fig12_ready_E10_E12.png")


# ---------------------------------------------------------------- fig13 Taegeuk 1 (unseen poomsae video)
import glob, json
TG = "21fyWPRSUjw"
tg = np.load(glob.glob(str(ROOT / f"data/test_cache/*{TG}*.npz"))[0])
tg_w, tg_t = tg["world"].astype(np.float32), tg["frames"] / tg["fps"]
lab = pd.read_csv(RES / "taegeuk1" / "labels_21fy.csv")
tg_true = np.full(len(tg_w), "", dtype=object)
for _, r in lab.iterrows():
    tg_true[(tg_t >= r.start_s) & (tg_t < r.end_s)] = r.label


def ankle_travel(w):
    """largest distance either ankle moves from where it was at the window start (m)"""
    a = w[:, [27, 28]]
    return np.linalg.norm(a - a[:1], axis=2).max()


def windows_of(w, stride=15):
    return [w[s:s + kf.SEQ] for s in range(0, len(w) - kf.SEQ + 1, stride)]


trav_tr = {c: [] for c in CLASSES}
for x in clips:
    trav_tr[x["cls"]] += [ankle_travel(v.reshape(kf.SEQ, 33, 3)) for v in x["X"]]
trav_tg = {c: [] for c in CLASSES}
for s0 in range(0, len(tg_w) - kf.SEQ + 1, 15):
    l = pd.Series(tg_true[s0:s0 + kf.SEQ]).mode()[0]
    if l:
        trav_tg[l].append(ankle_travel(tg_w[s0:s0 + kf.SEQ].reshape(kf.SEQ, 33, 3)))
cls4 = ["punch", "low_block", "high_block", "front_kick"]
sc = pd.read_csv(RES / "taegeuk1" / "scores.csv")
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax = axs[0]
w = 0.38
for k, (d, lab_, c) in enumerate([(trav_tr, "학습 클립 (제자리 반복)", GRAY), (trav_tg, "태극 1장 (걸으면서)", ORANGE)]):
    med = [np.median(d[c_]) for c_ in cls4]
    bars = ax.barh(np.arange(4) + (k - 0.5) * w, med, height=w - 0.04, color=c, label=lab_)
    for b, v in zip(bars, med):
        ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.2f} m", va="center", fontsize=9, color=INK)
    print("ankle travel", lab_, {c_: round(float(np.median(d[c_])), 2) for c_ in cls4})
ax.set_yticks(range(4), [KO[c] for c in cls4])
ax.invert_yaxis()
ax.set_xlim(0, 1.45)
ax.set_xlabel("1초 구간 안에서 발목이 움직인 거리 (중앙값, m)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper right", fontsize=9)
ax.set_title("원인: 태극 1장의 막기는 걸음 때문에\n발이 학습 데이터의 앞차기만큼 움직임", loc="left")
ax = axs[1]
models = [("E12", "E12"), ("E13", "E13"), ("E14", "E14 (최종)"), ("E16", "E16")]
x = np.arange(len(models))
for k, (g, lab_, c) in enumerate([(0.0, "규칙 없음", GRAY), (0.2, "발 높이 규칙 (E17)", BLUE)]):
    m_ = [sc[(sc.model == m) & (sc.gate == g)]["all"].mean() * 100 for m, _ in models]
    bars = ax.bar(x + (k - 0.5) * w, m_, width=w - 0.04, color=c, label=lab_)
    for i, (m, _) in enumerate(models):
        v = sc[(sc.model == m) & (sc.gate == g)]["all"].values * 100
        ax.scatter(np.full(len(v), i + (k - 0.5) * w), v, s=14, color=INK2, zorder=3)
    for b, v in zip(bars, m_):
        ax.text(b.get_x() + b.get_width() / 2, 2, f"{v:.0f}", ha="center", fontsize=9,
                color="white", fontweight="bold")
ax.set_xticks(x, [l for _, l in models])
ax.set_ylim(0, 70)
ax.set_ylabel("태극 1장 프레임 정확도 (%)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", fontsize=9)
ax.set_title("결과: 시드 3개 평균(막대)과 시드별 값(점)\n증강보다 발 높이 규칙의 효과가 큼", loc="left")
fig.tight_layout()
save(fig, "fig13_taegeuk1.png")

# ---------------------------------------------------------------- fig14 kick gate trade-off
op = np.load(RES / "E17_kick_gate" / "oof_probs.npz", allow_pickle=True)
names = list(op["names"])
yl = np.array([names[i] for i in op["y"]])
lift = op["foot_lift"]
kick = np.isin(yl, ["front_kick", "side_kick"])
tg_lift, tg_kick = [], []
for s0 in range(0, len(tg_w) - kf.SEQ + 1, 5):
    l = pd.Series(tg_true[s0:s0 + kf.SEQ]).mode()[0]
    if l:
        tg_lift.append(kf.foot_lift(tg_w[None, s0:s0 + kf.SEQ].reshape(1, kf.SEQ, 99))[0])
        tg_kick.append(l in ("front_kick", "side_kick"))
tg_lift, tg_kick = np.array(tg_lift), np.array(tg_kick)
groups = [("학습 데이터: 차기 라벨 구간", lift[kick], ORANGE), ("학습 데이터: 그 밖의 구간", lift[~kick], GRAY),
          ("태극 1장: 실제 차기", tg_lift[tg_kick], ORANGE), ("태극 1장: 걸으며 막기·지르기", tg_lift[~tg_kick], GRAY)]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
r_ = np.random.default_rng(1)
for i, (lab_, v, c) in enumerate(groups):
    ax.scatter(np.clip(v, 0, 1.2), i + r_.uniform(-0.25, 0.25, len(v)), s=5, color=c, alpha=0.35, linewidth=0)
    ax.text(1.24, i, f"0.2 m 미만 {np.mean(v < 0.2):.0%}\n(n={len(v)})", va="center", fontsize=8.5, color=INK)
ax.axvline(0.2, color=BLUE, lw=2)
ax.text(0.22, 2.55, "기준 0.2 m: 이보다 낮으면 차기 후보에서 뺌", color=INK, fontsize=9)
ax.set_yticks(range(4), [g[0] for g in groups])
ax.invert_yaxis()
ax.set_xlim(0, 1.5)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
ax.set_xlabel("1초 구간 안에서 두 발의 높이 차이 최댓값 (m)")
ax.grid(axis="y", visible=False)
ax.set_title("차기 라벨 구간의 일부는 발이 뜨지 않음 (차기 사이 겨루기 자세)", loc="left")
ax = axs[1]
tab = pd.DataFrame({"E14": recall_from_oof("E14_step_jitter"), "E14 + 규칙": recall_from_oof("E17_kick_gate")})
for k, (col, c) in enumerate([("E14", GRAY), ("E14 + 규칙", BLUE)]):
    bars = ax.barh(np.arange(6) + (k - 0.5) * w, tab[col], height=w - 0.04, color=c, label=col)
    for b, v in zip(bars, tab[col]):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.0f}", va="center", fontsize=8.5, color=INK2)
ax.set_yticks(range(6), [KO[c] for c in CLASSES])
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.set_xlabel("교차검증 재현율 (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=9)
acc14 = pd.read_csv(RES / "E14_step_jitter" / "per_fold.csv")["acc_final"].mean() * 100
acc17 = pd.read_csv(RES / "E17_kick_gate" / "per_fold.csv")["acc_final"].mean() * 100
ax.set_title(f"대가: 교차검증 {acc14:.1f}% → {acc17:.1f}%\n차기 재현율이 떨어짐", loc="left")
fig.tight_layout()
save(fig, "fig14_kick_gate.png")

# ---------------------------------------------------------------- fig15 self-filmed test set
# Needs results/test/ (python scripts/p5_test_and_demo.py). Skipped when the test set has not been run.
TEST = RES / "test"
if (TEST / "test_confusion_cnn.csv").exists():
    d = pd.read_csv(TEST / "test_confusion_cnn.csv", index_col=0).reindex(index=CLASSES, columns=CLASSES)
    cm = d.values
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(6), [KO[c] for c in CLASSES], rotation=35, ha="right")
    ax.set_yticks(range(6), [f"{KO[c]} ({cm[i].sum()})" for i, c in enumerate(CLASSES)])
    ax.set_xlabel("예측")
    ax.set_ylabel("정답 (1초 구간 수)")
    ax.set_title(f"테스트: 최종 1D-CNN  (정확도 {np.trace(cm) / cm.sum():.1%})", loc="left")
    for i in range(6):
        for j in range(6):
            if cm[i, j]:
                ax.text(j, i, f"{cmn[i, j]:.0%}", ha="center", va="center", fontsize=10,
                        color="white" if cmn[i, j] > 0.5 else INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    lb, rd = CLASSES.index("low_block"), CLASSES.index("ready")
    ax.add_patch(plt.Rectangle((rd - 0.5, lb - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2.5))
    fig.tight_layout()
    save(fig, "fig15_test_confusion.png")
