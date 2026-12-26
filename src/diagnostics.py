"""POST-HOC diagnostics (added after the main results; never replace them).

A  shuffled presentation order (0-shot): isolates position bias. Same cohort/candidates;
   only the prompt order changes (SASRec rank hidden). Compared with SASRec (in-window
   + end-to-end) and paired with the main 0-shot run on the same users.
B  repetition_penalty 1.0 (+review, 100 seeded users, in-window first): isolates the
   generation setting from the review text. Paired with the main +review run on the
   same 100 users.

Behaviour metrics on the raw model output (indices as the model saw them):
  identity     : output top-10 is exactly [1..10]
  deviating    : parsed and not identity
  consecutive  : >= 50% of adjacent top-10 pairs step by +1 (e.g. [14, 15, ..., 23])
All metrics come from the LOCKED eval.py via src/stats.py; failures stay in denominators.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import load_config, project_path, read_jsonl, write_json
from src.rerank_llm import FALLBACK_REASONS
from src.stats import compare, mcnemar

MAIN_0SHOT = "qwen25_15b_top50_index_0shot"
MAIN_REVIEW = "qwen25_15b_top50_index_review_0shot"
DIAG_A = "diag_a_qwen25_15b_top50_index_0shot_shuffled"
DIAG_B = "diag_b_qwen25_15b_top50_index_review_0shot_rp10_n100"
IDENTITY = list(range(1, 11))


def raw_indices(raw):
    """Model's index list as written (no mapping); tolerant of truncated JSON."""
    if not isinstance(raw, str):
        return None
    match = re.search(r'"ranked_indices"\s*:\s*\[([^\]]*)', raw)
    if not match:
        return None
    values = [token.strip() for token in match.group(1).split(",")]
    return [int(token) for token in values if re.fullmatch(r"-?\d+", token)]


def is_consecutive(indices):
    top = indices[:10]
    if len(top) < 2:
        return False
    return sum(b == a + 1 for a, b in zip(top, top[1:])) / (len(top) - 1) >= 0.5


def behaviour(root, name, users):
    """Per-user behaviour flags for `users` from the last completed log record."""
    logs = {}
    for log in read_jsonl(root / name / "logs.jsonl"):
        if log.get("status") == "completed":
            logs[str(log["user_id"])] = log
    flags = {}
    for user in users:
        indices = raw_indices(logs[user]["raw_response"]) if user in logs else None
        parsed = bool(indices)
        identity = parsed and indices[:10] == IDENTITY
        flags[user] = {"parsed": parsed, "identity": identity,
                       "deviating": parsed and not identity,
                       "consecutive": parsed and is_consecutive(indices),
                       "consecutive_deviating": parsed and not identity and is_consecutive(indices)}
    return flags


def rates(flags, users):
    n = len(users)
    dev = [u for u in users if flags[u]["deviating"]]
    return {"users": n,
            "identity_rate": sum(flags[u]["identity"] for u in users) / n,
            "deviation_rate": len(dev) / n,
            "consecutive_rate_all": sum(flags[u]["consecutive"] for u in users) / n,
            "consecutive_share_of_deviating": (sum(flags[u]["consecutive"] for u in dev) / len(dev)
                                               if dev else 0.0),
            "unparsed_rate": sum(not flags[u]["parsed"] for u in users) / n}


def paired_flags(a, b, users, key):
    """Exact McNemar on a per-user binary behaviour flag (a = diagnostic, b = main)."""
    test = mcnemar([a[u][key] for u in users], [b[u][key] for u in users])
    return {"diag_only": test["a_only"], "main_only": test["b_only"], "p_value": test["p_value"]}


def sasrec_alignment(rows, rankings, k=10):
    """How much of SASRec's own ordering survives in the output."""
    exact, overlap, mean_rank = [], [], []
    for row in rows:
        base = [item["parent_asin"] for item in row["candidates"][:50]]
        ranked = rankings.get(str(row["user_id"]), [])[:k]
        exact.append(ranked == base[:k])
        overlap.append(len(set(ranked) & set(base[:k])) / k)
        mean_rank.append(np.mean([base.index(i) + 1 for i in ranked if i in base]) if ranked else np.nan)
    return {"exact_sasrec_top10_rate": float(np.mean(exact)),
            "mean_overlap_with_sasrec_top10": float(np.mean(overlap)),
            "mean_sasrec_rank_of_output_items": float(np.nanmean(mean_rank)),
            "uniform_random_expectation": 25.5}


def load(root, name):
    path = root / name / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def diagnostics(config, mode="real", resamples=10_000):
    root = project_path(config["paths"]["outputs"]) / mode
    rows = read_jsonl(project_path(config["paths"]["candidates"]))
    seed = config["seed"]
    sasrec = load(root, "sasrec")["rankings"]
    in_window = [row["target_id"] in [i["parent_asin"] for i in row["candidates"][:50]] for row in rows]
    result = {"note": "POST-HOC diagnostics; main results unchanged.", "A": None, "B": None}

    a, main0 = load(root, DIAG_A), load(root, MAIN_0SHOT)
    if a and main0:
        users = [str(row["user_id"]) for row in rows]
        fa, f0 = behaviour(root, DIAG_A, users), behaviour(root, MAIN_0SHOT, users)
        reasons = a.get("fallback_reasons", {})
        result["A"] = {
            "vs_sasrec": {"end_to_end": compare(rows, a["rankings"], sasrec, None, resamples, seed),
                          "in_window": compare(rows, a["rankings"], sasrec, in_window, resamples, seed)},
            "vs_main_0shot": {"end_to_end": compare(rows, a["rankings"], main0["rankings"], None, resamples, seed),
                              "in_window": compare(rows, a["rankings"], main0["rankings"], in_window,
                                                   resamples, seed)},
            "behaviour": {"diag": rates(fa, users), "main_0shot": rates(f0, users)},
            "behaviour_paired": {key: paired_flags(fa, f0, users, key)
                                 for key in ("identity", "deviating", "consecutive")},
            "sasrec_alignment": {"diag": sasrec_alignment(rows, a["rankings"]),
                                 "main_0shot": sasrec_alignment(rows, main0["rankings"])},
            "fallback_counts": {r: reasons.get(r, 0) for r in FALLBACK_REASONS},
            "tokens_per_query": a.get("tokens_per_query"), "mean_latency_ms": a.get("mean_latency_ms")}

    b, main_r = load(root, DIAG_B), load(root, MAIN_REVIEW)
    if b and main_r:
        users = list(b["rankings"])
        sub = [row for row in rows if str(row["user_id"]) in set(users)]
        users = [str(row["user_id"]) for row in sub]
        fb, fr = behaviour(root, DIAG_B, users), behaviour(root, MAIN_REVIEW, users)
        reasons = b.get("fallback_reasons", {})
        sub_in = [row["target_id"] in [i["parent_asin"] for i in row["candidates"][:50]] for row in sub]
        result["B"] = {
            "users": len(sub), "in_window_users": int(sum(sub_in)), "user_subset": b.get("user_subset"),
            "behaviour": {"diag": rates(fb, users), "main_review": rates(fr, users)},
            "behaviour_paired": {key: paired_flags(fb, fr, users, key)
                                 for key in ("identity", "deviating", "consecutive_deviating")},
            "diag_vs_sasrec": compare(sub, b["rankings"], sasrec, None, resamples, seed),
            "main_review_vs_sasrec": compare(sub, main_r["rankings"], sasrec, None, resamples, seed),
            "diag_vs_main_review": compare(sub, b["rankings"], main_r["rankings"], None, resamples, seed),
            "fallback_counts": {r: reasons.get(r, 0) for r in FALLBACK_REASONS},
            "tokens_per_query": b.get("tokens_per_query"), "mean_latency_ms": b.get("mean_latency_ms")}
    result["markdown"] = markdown(result)
    write_json(root / "diagnostics.json", result)
    (root / "diagnostics.md").write_text(result["markdown"] + "\n", encoding="utf-8")
    return result


def _cmp(label, scope):
    n, d, m = scope["ndcg_at_10"], scope["ndcg_delta"], scope["recall_mcnemar"]
    return (f"| {label} | {scope['users']} | {n['mean']:.4f} | {scope['reference_ndcg_at_10']:.4f} "
            f"| {d['delta']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] p={d['p_value']:.3f} "
            f"| {m['b_only']}/{m['a_only']} p={m['p_value']:.3f} |")


def _rates(label, r):
    return (f"| {label} | {r['users']} | {r['identity_rate']:.1%} | {r['deviation_rate']:.1%} "
            f"| {r['consecutive_rate_all']:.1%} | {r['consecutive_share_of_deviating']:.1%} "
            f"| {r['unparsed_rate']:.1%} |")


CMP_HEAD = ["| Comparison | Users | NDCG@10 | Ref NDCG@10 | Δ [95% CI] | McNemar ref-only/diag-only |",
            "|---|---:|---:|---:|---|---|"]
RATE_HEAD = ["| Run | Users | identity [1..10] | deviating | consecutive (all) | consecutive / deviating | unparsed |",
             "|---|---:|---:|---:|---:|---:|---:|"]


def markdown(result):
    lines = ["**POST-HOC diagnostics** (main results unchanged)."]
    a = result["A"]
    if a:
        lines += ["", "### A. Shuffled candidate order (Qwen2.5-1.5B, 0-shot, 2,000 users)", ""] + CMP_HEAD
        lines += [_cmp("A vs SASRec, in-window", a["vs_sasrec"]["in_window"]),
                  _cmp("A vs SASRec, end-to-end", a["vs_sasrec"]["end_to_end"]),
                  _cmp("A vs main 0-shot, in-window", a["vs_main_0shot"]["in_window"]),
                  _cmp("A vs main 0-shot, end-to-end", a["vs_main_0shot"]["end_to_end"])]
        lines += [""] + RATE_HEAD + [_rates("A shuffled", a["behaviour"]["diag"]),
                                      _rates("main 0-shot", a["behaviour"]["main_0shot"])]
        s, m = a["sasrec_alignment"]["diag"], a["sasrec_alignment"]["main_0shot"]
        lines += ["", "| Run | exact SASRec top-10 | overlap with SASRec top-10 | mean SASRec rank of output (random = 25.5) |",
                  "|---|---:|---:|---:|",
                  f"| A shuffled | {s['exact_sasrec_top10_rate']:.1%} | {s['mean_overlap_with_sasrec_top10']:.1%} | {s['mean_sasrec_rank_of_output_items']:.1f} |",
                  f"| main 0-shot | {m['exact_sasrec_top10_rate']:.1%} | {m['mean_overlap_with_sasrec_top10']:.1%} | {m['mean_sasrec_rank_of_output_items']:.1f} |",
                  "", "Fallbacks (A): " + ", ".join(f"{k}={v}" for k, v in a["fallback_counts"].items())]
    else:
        lines += ["", "A: not run / not complete."]
    b = result["B"]
    if b:
        lines += ["", f"### B. repetition_penalty 1.0 (+review, {b['users']} users, "
                      f"{b['in_window_users']} in-window)", ""] + RATE_HEAD
        lines += [_rates("B rp=1.0", b["behaviour"]["diag"]),
                  _rates("main +review rp=1.1 (same users)", b["behaviour"]["main_review"])]
        lines += ["", "Paired behaviour (McNemar, B-only/main-only): " + "; ".join(
            f"{k} {v['diag_only']}/{v['main_only']} p={v['p_value']:.3f}" for k, v in b["behaviour_paired"].items())]
        lines += [""] + CMP_HEAD + [_cmp("B vs SASRec", b["diag_vs_sasrec"]),
                                    _cmp("main +review vs SASRec", b["main_review_vs_sasrec"]),
                                    _cmp("B vs main +review", b["diag_vs_main_review"])]
        lines += ["", "Fallbacks (B): " + ", ".join(f"{k}={v}" for k, v in b["fallback_counts"].items())]
    else:
        lines += ["", "B: not run / not complete."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["real", "mock"], default="real")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    print(diagnostics(load_config(args.config), args.mode)["markdown"])


if __name__ == "__main__":
    main()
