"""
Keypoint clean-up filters (copied from p1_2_post_processing.py so that
training/evaluation scripts can use them without importing the viser viewer).
Used by p3_kfold_eval.py --clean (E13) and, through the model config, by p5_test_and_demo.py.
"""
import numpy as np

LR_GROUPS = {
    "face": [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)],
    "arms": [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)],
    "legs": [(25, 26), (27, 28), (29, 30), (31, 32)],
}
# Hips are NOT checked over time: they are only 20 cm apart, so a fast real body
# turn (e.g. a high side kick) looks like a swap. Instead they are matched to the
# (already corrected) knees: left hip must connect to the left knee.
HIP_PAIR = (23, 24)
KNEE_PAIR = (25, 26)


def fix_left_right_swap(seq, ref_window=5, ratio=0.7):
    """
    (1) BlazePose confuses front/back views (e.g. swing follow-through),
    so left/right joints are exchanged in some frames.
    Reference = median of the last `ref_window` corrected frames
    (robust to in-between frames during a flip).
    If swapping a group matches the reference clearly better, swap it back.
    """
    out = seq.copy()
    n_swaps = 0
    for t in range(1, len(out)):
        ref = np.median(out[max(0, t - ref_window):t], axis=0)
        for pairs in LR_GROUPS.values():
            L = [a for a, _ in pairs]
            R = [b for _, b in pairs]
            cur_L, cur_R = out[t, L].copy(), out[t, R].copy()
            keep_cost = (np.linalg.norm(cur_L - ref[L], axis=1).sum()
                         + np.linalg.norm(cur_R - ref[R], axis=1).sum())
            swap_cost = (np.linalg.norm(cur_R - ref[L], axis=1).sum()
                         + np.linalg.norm(cur_L - ref[R], axis=1).sum())
            if swap_cost < keep_cost * ratio:
                out[t, L], out[t, R] = cur_R, cur_L
                n_swaps += 1

    # hips: anatomical check against the knees (not over time)
    hl, hr = HIP_PAIR
    kl, kr = KNEE_PAIR
    for t in range(len(out)):
        keep_cost = np.linalg.norm(out[t, hl] - out[t, kl]) + np.linalg.norm(out[t, hr] - out[t, kr])
        swap_cost = np.linalg.norm(out[t, hr] - out[t, kl]) + np.linalg.norm(out[t, hl] - out[t, kr])
        if swap_cost < keep_cost * ratio:
            out[t, [hl, hr]] = out[t, [hr, hl]]
            n_swaps += 1
    return out, n_swaps


def remove_outliers(seq, window=7, n_sigma=3.0, min_dev=0.01):
    """
    (2) Hampel filter: a joint that deviates from the local median
    by more than n_sigma * MAD (and > min_dev meters) is replaced by the median.
    Removes single-frame spikes (e.g. wrists during the fast swing).
    """
    out = seq.copy()
    T = len(seq)
    h = window // 2
    n_fixed = 0
    for t in range(T):
        lo, hi = max(0, t - h), min(T, t + h + 1)
        med = np.median(seq[lo:hi], axis=0)                       # (33,3)
        mad = 1.4826 * np.median(np.abs(seq[lo:hi] - med), axis=0)
        dev = np.abs(seq[t] - med)
        bad = ((dev > n_sigma * mad) & (dev > min_dev)).any(axis=1)  # (33,)
        out[t, bad] = med[bad]
        n_fixed += int(bad.sum())
    return out, n_fixed


def smooth_sequence(seq, window=9, polyorder=3):
    """
    (3) Savitzky-Golay filter along time.
    Keeps peaks (swing speed) better than a moving average.
    window=9 frames = 0.3 s at 30 fps.
    """
    # numpy version of scipy.signal.savgol_filter (scipy clashes with torch's OpenMP runtime on
    # Windows when both are loaded); edges are padded with the nearest frame instead of 'interp'.
    h = window // 2
    x = np.arange(-h, h + 1)
    coef = np.linalg.pinv(np.vander(x, polyorder + 1, increasing=True))[0]
    pad = np.concatenate([np.repeat(seq[:1], h, 0), seq, np.repeat(seq[-1:], h, 0)])
    return sum(c * pad[k:k + len(seq)] for k, c in enumerate(coef))
