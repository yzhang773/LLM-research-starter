# Technical Report: LLM Re-Ranking on SASRec Candidates — Amazon-Reviews-2023 `Video_Games`

**Dataset:** Hugging Face `McAuley-Lab/Amazon-Reviews-2023`, category `Video_Games`, revision `2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e` (public data only)
**Eval cohort:** 2,000 users (seed-42 sample, fixed for every method); SASRec trains on all 94,754 users' train sequences
**Protocol:** per-user chronological leave-one-out; full-catalog scoring (25,611 items), no sampled negatives; train-only features; locked `src/eval.py`; seed 42
**Models:** local open-weights only, CPU only (Qwen2.5-1.5B-Instruct, Llama-3.2-1B-Instruct, pinned HF revisions); no GPT/API calls

> **Status (draft, 2026-12-24 01:30 PST):**
> - Final: the main CPU matrix (`MAINLINE DONE` 22:02) and post-hoc diagnostics A and B (`DIAGNOSTICS DONE` 00:57, `outputs/real/diagnostics.md`).
> - Final: GPU follow-up sets 1–3 (§6; set 2 = pointwise scoring, set 3 = validation-tuned fusion; both exploratory).
>
> **Candidate gate:** Top-50 coverage is 19.45%, below the pre-agreed 40%. The LLM runs proceed with `--override-gate`, signed off by the user.

**Motivation.** The question is whether LLM re-ranking on top of credible sequential retrieval earns its compute. Recent work motivating LLM-based re-ranking includes MISO [3]. This study first measures how much of the target set the retrieval stage leaves within reach. It then tests whether small local LLMs can use that headroom.

**Headline:**
- No LLM configuration beats SASRec.
- **Qwen 0-shot:** in-window ΔNDCG@10 = −0.0059 [−0.0157, +0.0034]. It is statistically indistinguishable from SASRec, mostly because it copies SASRec's top 10 (85.6% of users). Diagnostic A (§5) shows this is pure position bias: with shuffled candidates the model still outputs `[1..10]` for 87% of users, and NDCG falls to random level (in-window −0.151, p<0.001).
- **Qwen + review:** −0.0167 [−0.0321, −0.0016], p=0.03 uncorrected. This is no gain, with a trend toward harm.
- **Qwen 2-shot:** significantly worse. In-window ΔNDCG@10 = −0.0457 [−0.0721, −0.0195], McNemar 56/24, p<0.001. Truncation explains the 55% fallback, not the loss: on GPU with the generation cap raised to 512, fallback drops to 0.95% and the loss stays (−0.0557, p<0.001). The parsed outputs themselves are offset "counting" lists.
- **Llama-3.2-1B:** 100% fallback at the 128-token cap. With cap 512 (GPU), 97% of outputs list `[1..50]` in order, so the result is still identical to SASRec: pure position echo, no ranking signal.
- **Pointwise scoring (GPU, exploratory):** listing nothing and scoring each candidate alone removes position copying. Qwen2.5-7B then shows a real personalised signal (target rank 21.3 vs random 25.5; no-history control = random), but it is still far worse than SASRec (in-window ΔNDCG −0.083, p<0.001). Fusing it with SASRec (weight tuned on validation only) gives a non-significant +0.0068 in-window [−0.0057, +0.0198], p=0.29.

---

## 1. Candidate audit (run once, before any LLM job)

The SASRec Top-K list is the only input a re-ranker sees, so coverage@K is a hard ceiling on Recall@10. The oracle re-ranker moves the target to rank 1 whenever it is in the window. Retriever: SASRec CE + hidden 128 (§3).

| Window K | Covered users | Coverage@K (= Recall@10 ceiling) | Oracle NDCG@10 | Hist 1–5 (n=996) | Hist 6–15 (n=879) | Hist 16+ (n=125) |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 169 / 2000 | 8.45% | 0.0845 | 8.53% | 8.30% | 8.80% |
| 20 | 251 / 2000 | 12.55% | 0.1255 | 13.25% | 11.83% | 12.00% |
| **50** | **389 / 2000** | **19.45%** | **0.1945** | 19.68% | 19.57% | 16.80% |
| 100 | 549 / 2000 | 27.45% | 0.2745 | 28.01% | 26.73% | 28.00% |

- **Gate:** coverage@50 = 19.45% < 40% → **FAILED** (`outputs/real/candidate_audit.json`). The user approved proceeding with `--override-gate`. The gate threshold and the experiment design were not changed.
- **Headroom:** 220 users (11.0%) have the target at SASRec rank 11–50. Only these users can gain from re-ranking. The 169 users with the target already in the top 10 can only lose.
- **Effect of the stronger retriever:** coverage@50 rose from 15.75% (BCE+h64) to 19.45% (CE+h128). That is still far below the gate.

## 2. Data and protocol

| | Our pipeline | Official 5-core reference |
|---|---:|---:|
| Raw reviews | 4,624,615 | — |
| Users | 94,754 | 94,762 |
| Items | 25,611 | 25,612 |
| Interactions | 814,487 | 814,586 |
| Train interactions | 624,979 | — |

- **Why we differ from the official 5-core:** before k-core we keep each user–item pair's earliest review, and drop same-user same-timestamp ties because they make the val/test order ambiguous. This removes 8 users, 1 item and 99 interactions relative to the official files.
- **Split:** per user, the last interaction is test, the second-to-last is val, the rest is train. Seen items are masked during full-catalog scoring.
- **Train-only features:** item rating and the review snippet come from train rows only. The public `average_rating` field (which includes future reviews) is never used.
- **Ingestion:** two streaming pyarrow passes over the 2.7 GB JSONL; 57 s end to end, 4.5 GB peak memory.

## 3. SASRec baseline: two rounds, selected on validation only

Kang & McAuley (ICDM 2018) architecture: 2 blocks, 2 heads, dropout 0.5, Adam (0.9, 0.98), lr 1e-3, max_len 50, Xavier init. Early stopping on val NDCG@10 with patience 10. CPU only: MPS is unavailable in this environment because the Metal shader cache write is denied.

| Round | Loss | Hidden | Selected epoch (run) | **Val NDCG@10** | Val Recall@10 | Wall time |
|---|---|---:|---:|---:|---:|---:|
| 1 (archived: `outputs/archive/sasrec_bce_h64/`) | BCE, 1 sampled neg / position | 64 | 93 (103) | 0.0358 | 0.0675 | 45 min |
| **2 (used)** | **full-softmax CE** | **128** | **44 (54)** | **0.0527** | 0.1010 | 45 min |

- **Selection:** round 2 was chosen on validation alone. The test set was scored once, after selection.
- **Test result (round 2):** NDCG@10 **0.0460**, Recall@10 **0.0845**.

## 4. Main results: same cohort, same Top-50 candidates

NDCG@10 is shown as the mean with a 95% paired-bootstrap CI (10,000 resamples, seed 42). ΔNDCG is paired against SASRec on the same users. McNemar is exact and counts SASRec-only hits / method-only hits for Recall@10. The p-values are **not** corrected for multiple comparisons.

### 4a. Primary scope: in-window users (target in SASRec Top-50, n = 389)

| Method | NDCG@10 [95% CI] | ΔNDCG vs SASRec [95% CI] | p | Recall@10 | McNemar |
|---|---|---|---:|---:|---|
| SASRec (CE+h128) | 0.2368 [0.2055, 0.2684] | — | — | 0.4344 | — |
| Heuristic (rank + train rating) | 0.2338 [0.2028, 0.2650] | −0.0030 [−0.0070, +0.0008] | 0.12 | 0.4344 | 0/0, p=1.00 |
| **Qwen2.5-1.5B 0-shot, index (main)** | 0.2309 [0.1996, 0.2623] | **−0.0059 [−0.0157, +0.0034]** | 0.22 | 0.4267 | 11/8, p=0.65 |
| Qwen2.5-1.5B + review, 0-shot | 0.2200 [0.1895, 0.2508] | −0.0167 [−0.0321, −0.0016] | 0.03 | 0.4087 | 20/10, p=0.10 |
| Qwen2.5-1.5B 2-shot | 0.1911 [0.1615, 0.2219] | −0.0457 [−0.0721, −0.0195] | 0.001 | 0.3522 | 56/24, p<0.001 |
| Llama-3.2-1B 0-shot | 0.2368 [0.2055, 0.2684] | +0.0000 (100% fallback = SASRec) | 1.00 | 0.4344 | 0/0, p=1.00 |

### 4b. Deployment scope: end to end (all 2,000 users, fallbacks included, nobody dropped)

| Method | NDCG@10 [95% CI] | ΔNDCG vs SASRec [95% CI] | Recall@10 | Fallback rate | Tokens / query | Mean latency (CPU) |
|---|---|---|---:|---:|---:|---:|
| SASRec | 0.0460 [0.0389, 0.0536] | — | 0.0845 | — | — | — |
| Heuristic | 0.0455 [0.0384, 0.0529] | −0.0006 [−0.0014, +0.0002], p=0.12 | 0.0845 | — | 0 | — |
| Qwen 0-shot | 0.0449 [0.0378, 0.0523] | −0.0011 [−0.0030, +0.0007], p=0.23 | 0.0830 | 1.90% | 2,929 | 5.0 s |
| Qwen + review | 0.0428 [0.0359, 0.0500] | −0.0033 [−0.0062, −0.0003], p=0.03 | 0.0795 | 0.40% | 4,446 | 6.7 s |
| Qwen 2-shot | 0.0372 [0.0306, 0.0440] | −0.0089 [−0.0142, −0.0037], p=0.001 | 0.0685 | **55.05%** | 3,123 | 8.6 s |
| Llama 0-shot | 0.0460 [0.0389, 0.0536] | +0.0000 (= SASRec) | 0.0845 | **100%** | 2,498 | 7.2 s |

### 4c. Parsed-ok scope (LLM response fully parsed)

| Method | Users | NDCG@10 [95% CI] | ΔNDCG vs SASRec |
|---|---:|---|---|
| Qwen 0-shot | 1962 | 0.0438 [0.0367, 0.0513] | −0.0012 [−0.0031, +0.0007], p=0.22 |
| Qwen + review | 1992 | 0.0423 [0.0355, 0.0496] | −0.0033 [−0.0062, −0.0003], p=0.03 |
| Qwen 2-shot | 899 | 0.0200 [0.0131, 0.0277] | −0.0201 [−0.0319, −0.0087], p=0.001 |
| Llama 0-shot | 0 | — (no response parsed) | — |

### 4d. Fallback breakdown (fallback users keep SASRec order and stay in the denominator)

| Method | invalid_json | invalid_or_duplicate_id | too_few_items | model_error | budget_skipped |
|---|---:|---:|---:|---:|---:|
| Qwen 0-shot | 37 | 1 | 0 | 0 | 0 |
| Qwen + review | 8 | 0 | 0 | 0 | 0 |
| Qwen 2-shot | 1092 | 9 | 0 | 0 | 0 |
| Llama 0-shot | 2000 | 0 | 0 | 0 | 0 |

**History-length slices, end-to-end NDCG@10:**

| Slice | Users | SASRec | Heuristic | Qwen 0-shot | Qwen + review | Qwen 2-shot |
|---|---:|---:|---:|---:|---:|---:|
| 1–5 | 996 | 0.0466 | 0.0459 | 0.0469 | 0.0430 | 0.0382 |
| 6–15 | 879 | 0.0449 | 0.0448 | 0.0419 | 0.0414 | 0.0357 |
| 16+ | 125 | 0.0498 | 0.0462 | 0.0498 | 0.0514 | 0.0386 |

## 5. Mechanism analysis (post-hoc diagnostics, not pre-registered)

Scripts: `scripts/posthoc/review_mechanism*.py`, `src/diagnostics.py`.

- **Qwen mostly copies SASRec's top 10.** Its top 10 is identical to SASRec's for 85.6% of users at 0-shot and 77.5% with the review. All of the loss comes from users whose ranking the model changed (in-window: 49 users at 0-shot, 101 with the review). About 69% of those changes are runs of consecutive indices, i.e. "counting" rather than ranking.
- **There is little to win where the model intervenes.** When the target is at SASRec rank 1–10, SASRec Recall@10 is about 93% in-window. Any reorder mostly drops hits.
- **The review snippet is noisy.** It is the user's last train review, truncated to 240 characters. The target and the other candidates do not differ in review length or rating. It raises the prompt from about 2.9k to 4.4k tokens. Adding it increased the number of changes and the loss, not the hits.
- **2-shot fails at generation, not at ranking judgement.**
  - Truncation: 1,099 of 1,101 fallbacks are outputs cut off at the 128-token generation cap, because the model tries to list all 50 indices. Those users fall back to SASRec order and score the same as SASRec (0.0512 vs 0.0509).
  - Bad parsed outputs: the 899 parsed users lose about half their NDCG (0.0200 vs 0.0401). Typical outputs start counting from an arbitrary offset (`[19, 20, …, 28]`, `[11, 12, …]`), which pushes SASRec's top 10 out.
  - Weak demonstrations: the two demonstration answers are `[1, 2]` and `[2, 1]`, from beauty products left over from All_Beauty. They act only as a format example, and a misleading one.
- **Llama-3.2-1B:** all 2,000 users fell back. Every output hit the 128-token cap while listing `[1, 2, 3, …]`, so the run reproduces SASRec exactly. With cap 512 on GPU (§6), 97% of outputs are `[1..50]` in order, so the top 10 still equals SASRec for every user: Llama-3.2-1B echoes positions and shows no ranking signal.
- **Diagnostic A, shuffled candidate order (0-shot, 2,000 users): the copying is pure position bias.**
  - Setup: same prompt and model as the main 0-shot, but the 50 candidates are presented in a seeded random order instead of SASRec order. If the model ranked by content, its output would still concentrate on good items. If it only echoes positions, the output becomes random.
  - Behaviour is unchanged: the output is the literal `[1..10]` for 87.4% of users (main: 87.2%). 97.5% of outputs are consecutive runs (main: 96.8%). Fallback 1.10%.
  - Quality collapses to random: the mean SASRec rank of the chosen items is 25.4 (random = 25.5; main: 6.3). Overlap with SASRec's top 10 is 20.5% (≈ 10/50 by chance); exact match 1.1%.
  - In-window NDCG@10 is 0.0853 vs SASRec 0.2368: Δ = −0.1514 [−0.1888, −0.1149], McNemar 132/40, p<0.001. End-to-end 0.0166 vs 0.0460: Δ = −0.0295 [−0.0373, −0.0219].
  - Conclusion: the main 0-shot result is close to SASRec only because SASRec order is fed in and the model returns the first ten positions. Qwen2.5-1.5B shows no measurable item-level ranking signal in this setup. The 0-shot "parity" is not evidence of re-ranking ability.
- **Diagnostic B, `repetition_penalty` 1.0 (+ review, 100 seeded in-window users): no effect.**
  - Result: the raw outputs are byte-identical to the 1.1 run for 100/100 users. NDCG@10 is 0.2648 under both (SASRec on the same users: 0.2793). The top 10 is identical to SASRec for 78/100 users under both.
  - Check: the effective setting was confirmed. transformers applies the passed 1.0 and does not fall back to the model's `generation_config` value of 1.1.
  - Explanation: the HF repetition penalty acts on every token already in `input_ids`, including the 4k-token prompt. All digit, comma and bracket tokens therefore appear there and are penalised alike, which leaves the greedy argmax unchanged.
  - Conclusion: the repetition penalty does not cause the drift or the 'counting'.

## 6. Generation settings and known artefacts

- **`max_new_tokens` is effectively 128.** `min(max_completion_tokens, 128)` is the default in `generation_kwargs()` (`src/rerank_llm.py`). Follow-up entries can override it with `max_new_tokens`. The configured `max_completion_tokens: 512` has no effect. This truncates any output that lists all 50 indices. It drives the 2-shot and Llama fallbacks and is the main confound for those two rows.
- **Decoding:** greedy, `repetition_penalty=1.1` (overridable per experiment; diagnostic B uses 1.0).
- **Prompt:** input is not truncated. The 2-shot demonstrations are beauty products (All_Beauty legacy) and count only as a format demonstration.
- **Budget:** local runs use `max_budget_tokens: null`. The global 500k-token budget applies only to the mock API configs.
- **Fallback:** any fallback fills in SASRec order, and failed users are never removed from the denominator.
- **GPU follow-ups (devserver, 1× A100 40G, CUDA fp32; `outputs/real/gpu_analysis.md`, `scripts/posthoc/gpu_analysis.py`):** compared only within the GPU set.
  - Device consistency: the GPU anchor (main 0-shot config, `device: cuda` only) reproduces the CPU run exactly. Raw outputs are byte-identical for 2000/2000 users. Mean latency is 2.29 s vs 4.98 s on CPU.
  - Qwen 0-shot, cap 512: the cap never bound at 0-shot (mean 41 generated tokens, max 197). The result equals the anchor: ΔNDCG +0.0001, McNemar 0/0. The behaviour is the same (87.2% `[1..10]`).
  - **Qwen 2-shot, cap 512: still significantly worse with almost no fallback.** Fallback falls from 55% to 0.95% (19 duplicate-index outputs, no truncation). In-window ΔNDCG vs SASRec is −0.0557 [−0.0832, −0.0281], McNemar 62/26, p<0.001. Only 46.5% of outputs are `[1..10]`; 91.2% are consecutive runs; the model emits 36.5 indices on average. So the 2-shot harm is not a truncation artefact. With the cap lifted, the model's own ranked lists (offset "counting") are what lose NDCG.
  - **Llama 0-shot, cap 512: pure position echo.** 97.2% of outputs list `[1, 2, …, 50]` (mean 48.7 indices); 17.95% are still invalid JSON. The final top 10 equals SASRec for 100% of users (Δ = 0, McNemar 0/0). Lifting the cap turns "100% fallback" into "100% copying"; it shows no ranking signal either way.
- **GPU set 2, pointwise Yes/No scoring (exploratory, added after diagnostic A; `outputs/real/gpu_pointwise_analysis.md`, `scripts/posthoc/gpu_pointwise_analysis.py`):** A100, bf16. Each candidate is scored on its own (score = logit(Yes) − logit(No)) and never sees its list position, so position copying is impossible by construction. Three runs: Qwen2.5-7B, Qwen2.5-7B without user history (control), Qwen2.5-1.5B.
  - **All three are significantly worse than SASRec.** In-window ΔNDCG@10: 7B −0.083 [−0.122, −0.044] (McNemar 104/54); 7B without history −0.136; 1.5B −0.119 (all p<0.001). End-to-end NDCG@10: 0.0299 / 0.0196 / 0.0229 vs SASRec 0.0460.
  - **But the 7B model has a real, personalised signal.** Mean rank of the target among the 50 candidates (in-window): 7B 21.3, 1.5B 23.4, 7B without history 25.5 (= uniform random 25.5), SASRec 17.0. Target in the top 10: 30.4% / 26.0% / 21.3% (random 20%) vs SASRec 43.4%.
  - Paired tests: 7B vs no-history +0.053 in-window [+0.019, +0.087], p=0.003, so the signal comes from the user history, not from an item prior. 7B vs 1.5B +0.036 [+0.009, +0.062], p=0.008, so scale helps.
  - The 7B output overlaps SASRec's top 10 by only 25%, so its signal is largely different from SASRec's. Whether it is complementary (e.g. score fusion) is untested. Any fusion weight would have to be tuned on validation, not on these test results.
  - Cost: about 19.4k prompt tokens per query (50 × ~390). Latency 1.52 s/user (7B) and 0.43 s/user (1.5B) on one A100, with no generation. 8 of the 2,000 7B users hit CUDA OOM (long histories with batch 50); they fall back to SASRec order and stay in the denominator.
- **GPU set 3, SASRec + 7B fusion (post-hoc; `outputs/real/gpu_fusion_analysis.md`, `scripts/posthoc/gpu_fusion_analysis.py`):** the rule was fixed before the validation run finished.
  - Rule: fused = −ln(SASRec rank) + w · z(7B pointwise score), with z standardised per user over the 50 candidates; w = 0 is exactly SASRec. w is picked from {0, 0.05, …, 3} by validation NDCG@10 only, using new SASRec Top-50 validation candidates from the same checkpoint (`scripts/posthoc/export_val_candidates.py`; the checkpoint reproduces the test candidates 2000/2000 and the recorded val NDCG). The rule is then applied once to the existing test scores.
  - Validation: 7B alone scores 0.0374 vs SASRec 0.0527. The best w = 0.45 gives 0.0539 (+0.0012). The curve is flat and noisy for w ≤ 0.8 and declines steadily after that.
  - **Test: no significant gain.** In-window 0.2436 vs 0.2368: Δ +0.0068 [−0.0057, +0.0198], p=0.29, McNemar 19/23 (p=0.64). End-to-end 0.0474 vs 0.0460: Δ +0.0013 [−0.0011, +0.0039].
  - Reading: the 7B signal is real (§6, set 2) and at best weakly complementary to SASRec. The fused gain is not statistically distinguishable from zero. It would cost about 19k prompt tokens and about 1.5 s of A100 time per query.

## 7. Serving-cost considerations

- **Measured cost:** a Top-50 index prompt costs about 2.9k tokens per query (4.4k with the review). On CPU this is 5–9 s per query for a 1.5B model, with no quality gain.
- **Most compute is spent where the outcome cannot improve.**
  - Only 11% of users (target at rank 11–50) can benefit.
  - 80.6% have no target in the window at all, so their outcome cannot change.
  - The 8.5% with the target already in the top 10 mostly lose when the model intervenes.
- **GPU cost (estimate, not a bill):**
  - The GPU follow-ups measure about 2.25 s per query on one A100 (fp32, single stream, 31% GPU utilisation). This puts the four 2,000-user runs at roughly 6–10 GPU-hours.
  - At user-supplied US on-demand list prices, a single-GPU cloud instance would cost about **$6–10** (g5.xlarge, A10G, $1.006/h) or **$11–19** (g6e.xlarge, L40S, $1.861/h), plus 1–2 h of setup.
  - This assumes those GPUs run at A100-like speed, which is plausible given the overhead-bound decoding but not measured.
  - Batched generation would cut this further.
- **Selective serving is the lever.** Re-rank only queries where retrieval is likely to have the target in the window. Cheaper retrieval-side serving, such as embedding-table compression, is the complementary lever on the SASRec side. See Intelligent Embedding Pruning [4].

## 8. Limitations

- **Single category, single seed (42), small local models (1–1.5B).** These results say nothing about larger LLMs.
- **Generation cap:** the hard-coded 128-token cap confounds the 2-shot and Llama rows (§6).
- **Gate overridden:** coverage@50 is 19.45%, so the absolute end-to-end ceiling is low. The in-window scope isolates re-ranking quality.
- **Post-hoc analyses:** §5 is not pre-registered, and the p-values are not corrected for multiple comparisons.
- **Evaluation setting:** CPU only; per-user leave-one-out, not a global-time backtest.

## 9. Reproducibility

```bash
make setup PIP_CERT=/etc/ssl/cert.pem
make test        # 47 tests
make smoke       # synthetic, mock LLM
make data && make sasrec && make audit      # audit exits 2 (gate failed)
scripts/run_mainline.sh                     # baselines + 4 LLM runs (--override-gate) + analyze
scripts/run_diagnostics.sh                  # post-hoc A/B, 3 h guard per diagnostic
```

- **Artifacts:**
  - Model and candidates: `outputs/prepared.json`, `outputs/sasrec.pt`, `outputs/sasrec_training.json`, `outputs/sasrec_top50.jsonl`.
  - Audit and analysis: `outputs/real/candidate_audit.json`, `outputs/real/analysis.{json,md}`, `outputs/real/diagnostics.{json,md}`.
  - Per-experiment: `outputs/real/<exp>/{summary.json,per_user.jsonl,logs.jsonl}`.
  - Round-1 SASRec archive: `outputs/archive/sasrec_bce_h64/`.
- **Local model pins:**
  - `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
  - `unsloth/Llama-3.2-1B-Instruct@5a8abab4a5d6f164389b1079fb721cfab8d7126c`

## References

1. W.-C. Kang and J. McAuley. *Self-Attentive Sequential Recommendation.* IEEE ICDM, 2018.
2. Y. Hou, J. Li, Z. He, A. Yan, X. Chen, J. McAuley. *Bridging Language and Items for Retrieval and Recommendation* (Amazon Reviews 2023 dataset). arXiv:2403.03952, 2024.
3. MISO. arXiv:2608.07035.
4. Intelligent Embedding Pruning. arXiv:2611.25288.
