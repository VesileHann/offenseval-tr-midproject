"""Macro-F1, bootstrap intervals, paired bootstrap and threshold selection."""
from __future__ import annotations

import numpy as np

SEED = 42


def _as_bool(values):
    values = np.asarray(values)
    if values.dtype.kind in "OUS":
        return values == "OFF"
    return values.astype(bool)


def macro_f1(y, p) -> float:
    """Binary macro-F1 for labels ("OFF"/"NOT") or boolean masks."""
    y = _as_bool(y)
    p = _as_bool(p)
    tp = (y & p).sum(); fp = (~y & p).sum(); fn = (y & ~p).sum(); tn = (~y & ~p).sum()
    f_off = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f_not = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    return float((f_off + f_not) / 2)


def macro_f1_rows(y, p):
    """Vectorised macro-F1 over leading rows; y and p are boolean arrays."""
    tp = (y & p).sum(-1); fp = (~y & p).sum(-1); fn = (y & ~p).sum(-1); tn = (~y & ~p).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f_off = np.nan_to_num(2 * tp / (2 * tp + fp + fn))
        f_not = np.nan_to_num(2 * tn / (2 * tn + fn + fp))
    return (f_off + f_not) / 2


def bootstrap_ci(y, p, n: int = 10_000, seed: int = SEED, chunk: int = 500):
    """95% percentile interval for macro-F1, resampling rows with replacement."""
    y = _as_bool(y); p = _as_bool(p)
    rng = np.random.default_rng(seed)
    scores = []
    for start in range(0, n, chunk):
        idx = rng.integers(0, len(y), (min(chunk, n - start), len(y)))
        scores.append(macro_f1_rows(y[idx], p[idx]))
    return np.percentile(np.concatenate(scores), [2.5, 97.5])


def paired_bootstrap(y, p_a, p_b, n: int = 10_000, seed: int = SEED):
    """One-sided 95% bootstrap for macro-F1(A) - macro-F1(B) on paired rows.

    Returns (mean_gap, lower_bound, win_rate). A gap is called real only if the
    lower bound is above zero and the observed gap is at least 0.02.
    """
    y = _as_bool(y); p_a = _as_bool(p_a); p_b = _as_bool(p_b)
    rng = np.random.default_rng(seed)
    gaps = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        gaps[i] = macro_f1(y[idx], p_a[idx]) - macro_f1(y[idx], p_b[idx])
    return float(macro_f1(y, p_a) - macro_f1(y, p_b)), float(np.percentile(gaps, 5)), float((gaps > 0).mean())


def best_threshold(y, scores) -> tuple[float, float]:
    """Threshold maximising macro-F1; candidates are midpoints between scores."""
    y = _as_bool(y)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(s)
    s, y = s[order], y[order]
    candidates = np.concatenate([[s[0] - 1e-6], (s[:-1] + s[1:]) / 2, [s[-1] + 1e-6]])
    best_t, best_f = 0.0, -1.0
    for t in candidates:
        f = macro_f1(y, s > t)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t, float(best_f)


def paired_bootstrap_runs(y, runs_a, runs_b, n: int = 10_000, seed: int = SEED, chunk: int = 500):
    """Paired bootstrap for mean macro-F1 over runs: system A (runs_a) minus system B (runs_b).

    runs_a, runs_b: one prediction array per run, all on the same rows as y.
    Every run is scored on the same resampled rows. Returns
    (observed_gap, one_sided_lower_95, win_rate, two_sided_95_interval).
    """
    y = _as_bool(y)
    a = np.stack([_as_bool(p) for p in runs_a]); b = np.stack([_as_bool(p) for p in runs_b])
    rng = np.random.default_rng(seed)
    gaps = []
    for start in range(0, n, chunk):
        idx = rng.integers(0, len(y), (min(chunk, n - start), len(y)))
        yy = y[idx][:, None, :]
        gaps.append(macro_f1_rows(yy, a[:, idx].transpose(1, 0, 2)).mean(1)
                    - macro_f1_rows(yy, b[:, idx].transpose(1, 0, 2)).mean(1))
    gaps = np.concatenate(gaps)
    observed = float(np.mean([macro_f1(y, p) for p in a]) - np.mean([macro_f1(y, p) for p in b]))
    return observed, float(np.percentile(gaps, 5)), float((gaps > 0).mean()), [float(v) for v in np.percentile(gaps, [2.5, 97.5])]


def two_level_ci(y, runs_a, runs_b, n=10_000, seed=SEED, chunk=128):
    """Independent run resampling within systems, shared tweet draws across systems."""
    y = _as_bool(y)
    groups = [np.stack([_as_bool(p) for p in group]) for group in (runs_a, runs_b)]
    rng = np.random.default_rng(seed)
    gaps = []
    for start in range(0, n, chunk):
        size = min(chunk, n - start)
        draws = [rng.integers(len(g), size=(size, len(g))) for g in groups]
        idx = rng.integers(len(y), size=(size, len(y)))
        means = []
        for group, draw in zip(groups, draws):
            scores = macro_f1_rows(y[idx][:, None, :], group[draw[:, :, None], idx[:, None, :]])
            means.append(scores.mean(axis=1))
        gaps.extend(means[0] - means[1])
    return np.percentile(gaps, [2.5, 97.5]).tolist()


def batch_thresholds(labels, scores):
    """Vectorized best_threshold per stratified draw containing both classes."""
    s = np.asarray(scores, dtype=float)
    order = s.argsort(axis=1)
    s = np.take_along_axis(s, order, axis=1)
    y = np.take_along_axis(_as_bool(labels), order, axis=1)
    totals = y.sum(axis=1, keepdims=True)
    if np.any((totals == 0) | (totals == s.shape[1])):
        raise ValueError("each draw must contain both classes")
    # Equal scores stay together under the strict > rule. Count all ties at
    # the right edge, preserving the first maximizing candidate.
    candidates = np.column_stack((s[:, 0] - 1e-6, (s[:, :-1] + s[:, 1:]) / 2, s[:, -1] + 1e-6))
    cuts = np.stack([np.searchsorted(row, t, side="right") for row, t in zip(s, candidates)])
    fn = np.take_along_axis(np.column_stack((np.zeros(len(s), int), y.cumsum(1))), cuts, axis=1)
    tp, tn = totals - fn, cuts - fn
    fp = s.shape[1] - cuts - tp
    f = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
    return candidates[np.arange(len(s)), f.argmax(axis=1)]
