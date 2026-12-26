"""Paired significance tests on per-user scores from the LOCKED eval.py metrics.

- NDCG@10: paired bootstrap over users (10,000 resamples, seed 42), 95% percentile CI
  for each method's mean and for the paired difference vs. a reference method.
- Recall@10: exact two-sided McNemar test on discordant users.
All methods must be scored on the same users; resample indices are shared.
"""
from __future__ import annotations

import math

import numpy as np

from src.eval import ndcg_at_10, recall_at_10


def per_user(rows, rankings):
    """Arrays aligned with `rows` order; missing ranking scores 0 (never dropped)."""
    ndcg = np.array([ndcg_at_10(rankings.get(str(r["user_id"]), []), r["target_id"]) for r in rows])
    recall = np.array([recall_at_10(rankings.get(str(r["user_id"]), []), r["target_id"]) for r in rows])
    return ndcg, recall


def bootstrap_indices(n, resamples=10_000, seed=42):
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n)) if n else np.zeros((resamples, 0), int)


def mean_ci(values, indices, alpha=0.05):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    means = values[indices].mean(axis=1)
    return {"mean": float(values.mean()), "ci_low": float(np.quantile(means, alpha / 2)),
            "ci_high": float(np.quantile(means, 1 - alpha / 2))}


def paired_bootstrap(a, b, indices, alpha=0.05):
    """Difference mean(a) - mean(b) with percentile CI and two-sided bootstrap p."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not len(diff):
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    means = diff[indices].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"delta": float(diff.mean()), "ci_low": float(np.quantile(means, alpha / 2)),
            "ci_high": float(np.quantile(means, 1 - alpha / 2)), "p_value": float(min(1.0, p))}


def mcnemar(hits_a, hits_b):
    """Exact two-sided McNemar: b = a hit & b miss, c = a miss & b hit."""
    a, b_ = np.asarray(hits_a, bool), np.asarray(hits_b, bool)
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p_value": 1.0}
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n
    return {"a_only": b, "b_only": c, "p_value": float(min(1.0, 2 * tail))}


def compare(rows, rankings, reference, subset=None, resamples=10_000, seed=42):
    """Method vs. reference on `rows` (optionally a boolean user mask)."""
    mask = np.ones(len(rows), bool) if subset is None else np.asarray(subset, bool)
    nd_m, rc_m = per_user(rows, rankings)
    nd_r, rc_r = per_user(rows, reference)
    nd_m, rc_m, nd_r, rc_r = nd_m[mask], rc_m[mask], nd_r[mask], rc_r[mask]
    indices = bootstrap_indices(int(mask.sum()), resamples, seed)
    return {"users": int(mask.sum()),
            "ndcg_at_10": mean_ci(nd_m, indices), "recall_at_10": float(rc_m.mean()) if len(rc_m) else 0.0,
            "reference_ndcg_at_10": float(nd_r.mean()) if len(nd_r) else 0.0,
            "reference_recall_at_10": float(rc_r.mean()) if len(rc_r) else 0.0,
            "ndcg_delta": paired_bootstrap(nd_m, nd_r, indices),
            "recall_mcnemar": mcnemar(rc_m, rc_r)}
