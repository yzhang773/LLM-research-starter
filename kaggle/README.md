# Kaggle follow-up experiments (2026-12-24/25)

Two self-contained Kaggle kernels run after the main local experiments.
No changes were made to the main experiment code.

- `kernel.py`: plain-text prompt replication + MovieLens-1M.
  Video_Games copy rate 0.05%, delta -0.0088; MovieLens coverage50 53.0%, delta -0.0087.
- `letter_kernel.py`: exact main-experiment candidates (top-50), letter identifiers A..Z, AA..AX.
  Copy rate 45.7% vs 85.6% numeric, delta -0.0439.
Candidate data: private Kaggle dataset yzhang773/llm-rerank-candidates.
