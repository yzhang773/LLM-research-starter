"""Candidate audit BEFORE any LLM run: coverage@K (= Recall@10 ceiling of a
re-ranker over the Top-K window) and oracle NDCG@10, plus a hard gate.

Oracle ranking = SASRec Top-K with the target moved to rank 1 when present;
scored by the LOCKED eval.py, so oracle NDCG@10 == coverage@K by construction.
Exit code 2 when the gate fails: no re-ranking runs should be launched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import load_config, project_path, read_jsonl, write_json
from src.eval import evaluate, history_slice

AUDIT_FILE = "candidate_audit.json"


def oracle_rankings(rows, k):
    rankings = {}
    for row in rows:
        ids = [item["parent_asin"] for item in row["candidates"][:k]]
        if row["target_id"] in ids:
            ids = [row["target_id"]] + [item for item in ids if item != row["target_id"]]
        rankings[str(row["user_id"])] = ids
    return rankings


def audit(rows, windows=(10, 20, 50, 100), gate_k=50, gate_min=0.40):
    exported = min((len(row["candidates"]) for row in rows), default=0)
    sasrec = {str(r["user_id"]): [i["parent_asin"] for i in r["candidates"]] for r in rows}
    positions = []
    for row in rows:
        ids = sasrec[str(row["user_id"])]
        positions.append(ids.index(row["target_id"]) + 1 if row["target_id"] in ids else None)
    table = []
    for k in windows:
        if k > exported:
            continue
        covered = [p is not None and p <= k for p in positions]
        oracle = evaluate(rows, oracle_rankings(rows, k))
        slices = {}
        for name in ("1-5", "6-15", "16+"):
            members = [c for c, row in zip(covered, rows)
                       if history_slice(len(row["history_ids"])) == name]
            slices[name] = {"users": len(members),
                            "coverage": sum(members) / len(members) if members else 0.0}
        table.append({"k": k, "covered_users": sum(covered), "coverage": sum(covered) / len(rows),
                      "oracle_ndcg_at_10": oracle["ndcg_at_10"],
                      "oracle_recall_at_10": oracle["recall_at_10"], "slices": slices})
    baseline = evaluate(rows, sasrec)
    in_window = {k: sum(p is not None and 10 < p <= k for p in positions) for k in (20, 50, 100)
                 if k <= exported}
    by_k = {entry["k"]: entry for entry in table}
    gate_value = by_k[gate_k]["coverage"] if gate_k in by_k else None
    return {"users": len(rows), "exported_candidates": exported, "windows": table,
            "sasrec_ndcg_at_10": baseline["ndcg_at_10"], "sasrec_recall_at_10": baseline["recall_at_10"],
            "targets_at_rank_11_to_k": in_window,
            "gate": {"k": gate_k, "min_coverage": gate_min, "coverage": gate_value,
                     "passed": gate_value is not None and gate_value >= gate_min}}


def markdown(result):
    lines = ["| Window K | Covered users | Coverage@K (= Recall@10 ceiling) | Oracle NDCG@10 "
             "| 1-5 | 6-15 | 16+ |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for entry in result["windows"]:
        s = entry["slices"]
        lines.append(f"| {entry['k']} | {entry['covered_users']}/{result['users']} "
                     f"| {entry['coverage']:.2%} | {entry['oracle_ndcg_at_10']:.4f} "
                     f"| {s['1-5']['coverage']:.2%} | {s['6-15']['coverage']:.2%} "
                     f"| {s['16+']['coverage']:.2%} |")
    return "\n".join(lines)


def load_gate(config):
    path = project_path(config["paths"]["outputs"]) / "real" / AUDIT_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    rows = read_jsonl(project_path(config["paths"]["candidates"]))
    gate = config.get("candidate_gate", {})
    result = audit(rows, gate_k=gate.get("k", 50), gate_min=gate.get("min_coverage", 0.40))
    prepared = json.loads(project_path(config["paths"]["prepared"]).read_text(encoding="utf-8"))
    mode = "mock" if prepared["synthetic"] else "real"
    result["markdown"] = markdown(result)
    write_json(project_path(config["paths"]["outputs"]) / mode / AUDIT_FILE, result)
    print(result["markdown"])
    print(f"SASRec NDCG@10={result['sasrec_ndcg_at_10']:.4f} Recall@10={result['sasrec_recall_at_10']:.4f}")
    verdict = "PASSED" if result["gate"]["passed"] else "FAILED"
    print(f"GATE {verdict}: coverage@{result['gate']['k']} = {result['gate']['coverage']:.2%} "
          f"(threshold {result['gate']['min_coverage']:.0%})")
    sys.exit(0 if result["gate"]["passed"] else 2)


if __name__ == "__main__":
    main()
