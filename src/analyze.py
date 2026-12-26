"""Cross-method comparison on ONE cohort with paired statistics.

Three reporting scopes per method vs. SASRec (same users, same candidates):
  (a) end_to_end   — all cohort users (fallbacks included, never dropped);
  (b) in_window    — users whose target is inside the method's candidate window;
  (c) parsed_ok    — users whose LLM response parsed fully (no fallback of any kind).
NDCG@10: paired bootstrap (10,000) 95% CI; Recall@10: exact McNemar.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import fingerprint, load_config, project_path, read_jsonl, write_json
from src.rerank_llm import FALLBACK_REASONS
from src.stats import compare


def analyze(config, mode="real", reference="sasrec", resamples=10_000):
    rows = read_jsonl(project_path(config["paths"]["candidates"]))
    cohort = fingerprint(rows)
    root = project_path(config["paths"]["outputs"]) / mode
    summaries = {}
    for path in sorted(root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if config["experiments"].get(summary["experiment"], {}).get("diagnostic"):
            continue  # post-hoc diagnostics are reported by src/diagnostics.py only
        if summary["experiment"].startswith("gpu_"):
            continue  # GPU follow-ups: own sets, reported by scripts/posthoc/gpu_analysis.py
        if summary.get("cohort_id") == cohort:  # never mix cohorts/candidates
            summaries[summary["experiment"]] = summary
    if reference not in summaries:
        raise FileNotFoundError(f"Run --exp {reference} first (cohort {cohort[:12]})")
    ref_rankings = summaries[reference]["rankings"]
    seed = config["seed"]
    table = {}
    for name, summary in summaries.items():
        experiment = config["experiments"].get(name, {})
        # Methods without a window (SASRec) use the main re-ranking window (gate k).
        window = experiment.get("candidate_count", config.get("candidate_gate", {}).get("k", 50))
        in_window = [row["target_id"] in [i["parent_asin"] for i in row["candidates"][:window]]
                     for row in rows]
        per_user = {r["user_id"]: r for r in read_jsonl(root / name / "per_user.jsonl")}
        is_llm = summary["kind"] == "llm"
        parsed_ok = [is_llm and per_user.get(str(row["user_id"]), {}).get("fallback_reason") is None
                     for row in rows]
        scopes = {"end_to_end": compare(rows, summary["rankings"], ref_rankings, None, resamples, seed),
                  "in_window": compare(rows, summary["rankings"], ref_rankings, in_window, resamples, seed)}
        if is_llm:
            scopes["parsed_ok"] = compare(rows, summary["rankings"], ref_rankings, parsed_ok,
                                          resamples, seed)
        reasons = summary.get("fallback_reasons", {})
        table[name] = {"kind": summary["kind"], "window": window, "scopes": scopes,
                       "slices": summary["slices"], "tokens_per_query": summary.get("tokens_per_query", 0.0),
                       "mean_latency_ms": summary.get("mean_latency_ms", 0.0),
                       "fallback_counts": {r: reasons.get(r, 0) for r in FALLBACK_REASONS} if is_llm else None}
    result = {"cohort_id": cohort, "users": len(rows), "reference": reference,
              "bootstrap_resamples": resamples, "seed": seed, "methods": table}
    result["markdown"] = markdown(result)
    write_json(root / "analysis.json", result)
    (root / "analysis.md").write_text(result["markdown"] + "\n", encoding="utf-8")
    return result


def markdown(result):
    header = ("| Method | Scope | Users | NDCG@10 [95% CI] | ΔNDCG vs SASRec [95% CI] "
              "| Recall@10 | McNemar SASRec-only/method-only |")
    lines = [header, "|---|---|---:|---|---|---:|---|"]
    for name, entry in result["methods"].items():
        for scope_name, scope in entry["scopes"].items():
            n, d, m = scope["ndcg_at_10"], scope["ndcg_delta"], scope["recall_mcnemar"]
            lines.append(
                f"| {name} | {scope_name} | {scope['users']} "
                f"| {n['mean']:.4f} [{n['ci_low']:.4f}, {n['ci_high']:.4f}] "
                f"| {d['delta']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] p={d['p_value']:.3f} "
                f"| {scope['recall_at_10']:.4f} | {m['b_only']}/{m['a_only']} p={m['p_value']:.3f} |")
    llm = {k: v for k, v in result["methods"].items() if v["fallback_counts"] is not None}
    if llm:
        lines += ["", "| Method | " + " | ".join(FALLBACK_REASONS) + " |",
                  "|---|" + "---:|" * len(FALLBACK_REASONS)]
        for name, entry in llm.items():
            lines.append(f"| {name} | " + " | ".join(str(entry["fallback_counts"][r])
                                                       for r in FALLBACK_REASONS) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["real", "mock"], default="real")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    print(analyze(load_config(args.config), args.mode)["markdown"])


if __name__ == "__main__":
    main()
