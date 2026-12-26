"""Unified SASRec / rating heuristic / LLM runner and locked evaluation."""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.candidate_audit import load_gate
from src.common import fingerprint, load_config, project_path, read_jsonl, write_json, write_jsonl
from src.eval import evaluate, ndcg_at_10, recall_at_10
from src.rerank_llm import classify_response, presented_candidates, rerank_users


class ProtocolGuardError(RuntimeError):
    """Refused to launch a run that the protocol does not allow."""


def check_guards(experiment, mode, config, allow_api=False, override_gate=False):
    if experiment["kind"] != "llm" or mode != "real":
        return None
    if experiment.get("engine") != "local" and not allow_api:
        raise ProtocolGuardError("Real API-model runs are disabled for this study (local models "
                                 "only). Pass --allow-api to override explicitly.")
    audit = load_gate(config)
    if audit is None:
        raise ProtocolGuardError("No candidate audit: run `python src/candidate_audit.py` first.")
    if not audit["gate"]["passed"] and not override_gate:
        raise ProtocolGuardError(
            f"Candidate gate failed (coverage@{audit['gate']['k']} = {audit['gate']['coverage']:.2%} "
            f"< {audit['gate']['min_coverage']:.0%}); re-ranking runs are blocked. "
            "Report first; --override-gate only with explicit sign-off.")
    return audit["gate"]


def fallback_reason(result, row, experiment, config):
    if result["status"] == "budget_skipped":
        return "budget_skipped"
    if result.get("error") is not None:
        return "model_error"
    ids = [item["parent_asin"] for item in presented_candidates(row, experiment, config)]
    return classify_response(result["raw_response"], ids)


def select_users(rows, experiment, config):
    """Post-hoc diagnostic subset (`user_subset`); default = the full fixed cohort.

    Seeded sample over user_id-sorted rows; `prefer_in_window` draws from users whose
    target is inside the candidate window first and tops up from the rest if short.
    A subset has its own cohort_id, so analyze.py never mixes it with main results.
    """
    spec = experiment.get("user_subset")
    if not spec:
        return rows
    window = experiment.get("candidate_count", 50)
    ordered = sorted(rows, key=lambda row: str(row["user_id"]))
    rng = random.Random(spec.get("seed", config["seed"]))
    pool = ([row for row in ordered if row["target_id"] in
             [item["parent_asin"] for item in row["candidates"][:window]]]
            if spec.get("prefer_in_window") else [])
    size = min(spec["size"], len(rows))
    if len(pool) >= size:
        chosen = rng.sample(pool, size)
    else:
        taken = {str(row["user_id"]) for row in pool}
        rest = [row for row in ordered if str(row["user_id"]) not in taken]
        chosen = pool + rng.sample(rest, size - len(pool))
    keep = {str(row["user_id"]) for row in chosen}
    return [row for row in rows if str(row["user_id"]) in keep]


def run_experiment(exp_name, config=None, mock=False, allow_api=False, override_gate=False):
    config = config or load_config()
    experiment = config["experiments"][exp_name]
    # Post-hoc `candidates_path` (e.g. validation candidates for fusion tuning); default = main test file.
    rows = select_users(read_jsonl(project_path(experiment.get("candidates_path", config["paths"]["candidates"]))),
                        experiment, config)
    prepared = json.loads(project_path(config["paths"]["prepared"]).read_text(encoding="utf-8"))
    mode = "mock" if mock or prepared["synthetic"] else "real"
    gate = check_guards(experiment, mode, config, allow_api, override_gate)
    # Same exported users, histories, target IDs and candidates in every method.
    cohort = fingerprint(rows)
    directory = project_path(config["paths"]["outputs"]) / mode / exp_name
    results, cost_info = [], {"total_cost_usd": 0.0, "budget_exhausted": False,
                             "cost_is_estimate": False}
    if experiment["kind"] == "llm":
        results, cost_info = asyncio.run(rerank_users(rows, experiment, config, directory, mode == "mock"))
        rankings = {result["user_id"]: result["ranked_ids"] for result in results}
    else:
        rankings = {}
        for row in rows:
            candidates = row["candidates"]
            if experiment["kind"] == "heuristic":
                candidates = candidates[:experiment["candidate_count"]]
                weight = config["sasrec"]["heuristic_rating_weight"]
                # Fixed linear score: normalized SASRec rank + normalized rating.
                size = len(candidates)
                ordered = sorted(enumerate(candidates), key=lambda pair:
                                 -((size - pair[0]) / size
                                   + weight * (pair[1].get("average_rating") or 0.0) / 5.0))
                candidates = [item for _, item in ordered]
            rankings[str(row["user_id"])] = [item["parent_asin"] for item in candidates][:10]
    metrics = evaluate(rows, rankings)
    by_user = {str(result["user_id"]): result for result in results}
    per_user, reasons = [], {}
    for row in rows:
        user_id = str(row["user_id"])
        ranking = rankings.get(user_id, [])
        reason = (fallback_reason(by_user[user_id], row, experiment, config)
                  if user_id in by_user else None)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        window = experiment.get("candidate_count", len(row["candidates"]))
        per_user.append({"user_id": user_id, "target_id": row["target_id"],
                         "history_len": len(row["history_ids"]),
                         "target_in_window": row["target_id"] in
                         [item["parent_asin"] for item in row["candidates"][:window]],
                         "ranked_ids": ranking, "ndcg_at_10": ndcg_at_10(ranking, row["target_id"]),
                         "recall_at_10": recall_at_10(ranking, row["target_id"]),
                         "fallback_reason": reason})
    # Per-user rankings for independent significance re-checks.
    write_jsonl(directory / "per_user.jsonl", per_user)
    parsed = [result for result in results if result["raw_response"] is not None]
    logs = read_jsonl(directory / "logs.jsonl")
    # One ledger entry per API attempt, including unresolved crash reservations.
    ledger = {row.get("call_id", f"legacy-{index}"): row for index, row in enumerate(logs)}
    accounted = list(ledger.values())
    total_tokens = cost_info.get("total_tokens", sum(row.get("prompt_tokens", 0) + row.get("completion_tokens", 0) for row in accounted))
    tokens_per_query = total_tokens / len(rows) if rows else 0.0
    tokens_per_1000_queries = tokens_per_query * 1000
    summary = {
        "experiment": exp_name, "kind": experiment["kind"], "mode": mode,
        "cohort_id": cohort, "synthetic": prepared["synthetic"], **metrics, **cost_info,
        "total_tokens": total_tokens,
        "tokens_per_query": tokens_per_query,
        "tokens_per_1000_queries": tokens_per_1000_queries,
        "cost_per_1000_queries_usd": cost_info["total_cost_usd"] * 1000 / len(rows) if rows else 0.0,
        "parse_fallback_rate": sum(result["had_fallback"] for result in parsed) / len(parsed) if parsed else 0.0,
        "overall_fallback_rate": sum(result["had_fallback"] for result in results) / len(results) if results else 0.0,
        "budget_skipped_users": sum(result["status"] == "budget_skipped" for result in results),
        "api_failed_users": sum(result.get("error") is not None and result["status"] == "completed"
                                for result in results),
        "llm_covered_users": sum(result["raw_response"] is not None for result in results),
        "prompt_tokens": sum(row["prompt_tokens"] for row in accounted),
        "completion_tokens": sum(row["completion_tokens"] for row in accounted),
        "api_attempts": sum(row["status"] != "budget_skipped" for row in accounted),
        "mean_latency_ms": sum(result["latency_ms"] for result in results) / len(results) if results else 0.0,
        "fallback_reasons": reasons, "candidate_gate": gate,
        "diagnostic": bool(experiment.get("diagnostic")), "user_subset": experiment.get("user_subset"),
        "gate_overridden": bool(gate is not None and not gate["passed"] and override_gate),
        "config": config, "rankings": rankings,
    }
    write_json(directory / "summary.json", summary)
    budget_metric = config.get("llm", {}).get("budget_metric", "usd")
    metric_display = f"{tokens_per_query:.0f} tok/q" if budget_metric == "tokens" else f"{summary['cost_per_1000_queries_usd']:.4f}"
    print(f"| {exp_name} ({mode}) | {metrics['users']} | {metrics['ndcg_at_10']:.6f} "
          f"| {metrics['recall_at_10']:.6f} | {metric_display} "
          f"| {summary['parse_fallback_rate']:.2%} | {summary['budget_skipped_users']} |")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--config", default=None)
    parser.add_argument("--allow-api", action="store_true", help="Permit real non-local API models.")
    parser.add_argument("--override-gate", action="store_true",
                        help="Run LLM re-ranking despite a failed candidate-coverage gate.")
    args = parser.parse_args()
    run_experiment(args.exp, load_config(args.config), args.mock, args.allow_api, args.override_gate)


if __name__ == "__main__":
    main()
