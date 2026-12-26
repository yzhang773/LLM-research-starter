"""Causal SASRec (Kang & McAuley, ICDM 2018) in pure PyTorch; full-catalog evaluation.

Upgrades for large catalogs: vectorised negative sampling (resampled every
epoch, train items only), batched full-catalog scoring, MPS/CUDA when
available, and early stopping on validation NDCG@10 with patience.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn
from src.common import load_config, project_path, seed_everything, write_json, write_jsonl
from src.eval import evaluate


class SASRec(nn.Module):
    def __init__(self, num_items, config):
        super().__init__()
        self.max_len = config["max_seq_len"]
        dim = config["hidden_dim"]
        self.item_embedding = nn.Embedding(num_items + 1, dim, padding_idx=0)
        self.position_embedding = nn.Embedding(self.max_len, dim)
        self.dropout = nn.Dropout(config["dropout"])
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dim, nhead=config["num_heads"], dim_feedforward=dim * 4,
                dropout=config["dropout"], batch_first=True, norm_first=True,
            ) for _ in range(config["num_blocks"])
        ])
        self.norm = nn.LayerNorm(dim)
        # Xavier init as in the reference SASRec implementations; N(0,1)
        # embeddings give huge initial logits at dim >= 64 and stall training.
        for name, parameter in self.named_parameters():
            if parameter.dim() > 1:
                nn.init.xavier_normal_(parameter)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def forward(self, sequence):
        positions = torch.arange(sequence.shape[1], device=sequence.device)
        valid = sequence.ne(0)
        padding = ~valid
        # A completely empty sequence should produce zero, not all-masked NaNs.
        padding = padding.clone()
        padding[:, 0] = False
        hidden = self.dropout(self.item_embedding(sequence) + self.position_embedding(positions))
        causal = torch.triu(torch.ones(sequence.shape[1], sequence.shape[1],
                                      dtype=torch.bool, device=sequence.device), diagonal=1)
        for block in self.blocks:
            hidden = block(hidden, src_mask=causal, src_key_padding_mask=padding)
        return self.norm(hidden) * valid.unsqueeze(-1)

    def score(self, sequence):
        hidden = self(sequence)
        last = sequence.ne(0).sum(1).sub(1).clamp_min(0)
        state = hidden[torch.arange(sequence.shape[0], device=sequence.device), last]
        return state @ self.item_embedding.weight[1:].T


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def encode_sequence(ids, mapping, max_len):
    encoded = [mapping[item] for item in ids[-max_len:]]
    return encoded + [0] * (max_len - len(encoded))


def full_catalog_rank(model, history_ids, catalog, mapping, device, k):
    """Mask the query's prior interactions ONLY; never peek at its target."""
    return batch_full_catalog_rank(model, [history_ids], catalog, mapping, device, k)[0]


def batch_full_catalog_rank(model, histories, catalog, mapping, device, k, batch_size=512):
    """Batched equivalent of full_catalog_rank: score ALL items, mask each query's
    seen items, stable-sort (ties break by sorted public item ID), keep top k."""
    if not catalog:
        return [[] for _ in histories]
    results = []
    for start in range(0, len(histories), batch_size):
        chunk = histories[start:start + batch_size]
        sequence = torch.tensor([encode_sequence(h, mapping, model.max_len) for h in chunk],
                                dtype=torch.long, device=device)
        with torch.no_grad():
            scores = model.score(sequence).float().cpu().numpy()
        for row, history in enumerate(chunk):
            seen = {mapping[item] - 1 for item in history}
            if seen:
                scores[row, list(seen)] = -np.inf
            if k <= 0:
                results.append([])
                continue
            order = np.argsort(-scores[row], kind="stable")
            results.append([catalog[index] for index in order[:k + len(seen)]
                            if index not in seen][:k])
    return results


def training_arrays(users, mapping, config, seed=None):
    """Inputs/positives from TRAIN sequences only, plus per-user seen-item keys
    for negative sampling. Negatives are drawn per epoch by `sample_negatives`."""
    max_len = config["max_seq_len"]
    inputs, positives, seen_keys = [], [], []
    num_items = len(mapping)
    for user in users:
        ids = [mapping[row["parent_asin"]] for row in user["train"]]
        if len(ids) < 2 or len(set(ids)) >= num_items:
            continue
        x, positive = ids[:-1][-max_len:], ids[1:][-max_len:]
        row_index = len(inputs)
        inputs.append(x + [0] * (max_len - len(x)))
        positives.append(positive + [0] * (max_len - len(x)))
        seen_keys.extend(row_index * (num_items + 1) + item for item in set(ids))
    to_tensor = lambda values: torch.tensor(values, dtype=torch.long).reshape(-1, max_len)
    return to_tensor(inputs), to_tensor(positives), np.unique(np.array(seen_keys, dtype=np.int64))


def sample_negatives(positives, seen_keys, num_items, rng):
    """Uniform negatives in [1, num_items] avoiding each user's TRAIN items
    (rejection sampling; never consults val/test labels). Padding stays 0."""
    shape = positives.shape
    negatives = rng.integers(1, num_items + 1, size=shape, dtype=np.int64)
    rows = np.broadcast_to(np.arange(shape[0], dtype=np.int64)[:, None], shape)
    while True:
        keys = rows * (num_items + 1) + negatives
        position = np.searchsorted(seen_keys, keys).clip(max=len(seen_keys) - 1)
        clash = seen_keys[position] == keys if len(seen_keys) else np.zeros(shape, bool)
        if not clash.any():
            break
        negatives[clash] = rng.integers(1, num_items + 1, size=int(clash.sum()), dtype=np.int64)
    negatives[positives.numpy() == 0] = 0
    return torch.from_numpy(negatives)


def query_rows(users, split):
    queries = []
    for user in users:
        history = [row["parent_asin"] for row in user["train"]]
        if split == "test":
            history.append(user["val"]["parent_asin"])
        queries.append({"user_id": user["user_id"], "history_ids": history,
                        "target_id": user[split]["parent_asin"]})
    return queries


def run_epoch(model, optimizer, inputs, positives, negatives, batch_size, generator, device,
              loss_type="bce"):
    """bce: original SASRec, one sampled negative per position.
    ce: full-softmax cross-entropy over the whole catalog at every valid position
    (Klenitskiy & Vasilev, RecSys 2023); negatives unused. Labels are train-only."""
    model.train()
    losses = []
    loss_function = nn.BCEWithLogitsLoss()
    for batch in torch.randperm(len(inputs), generator=generator).split(batch_size):
        x, pos, neg = (array[batch].to(device) for array in (inputs, positives, negatives))
        hidden = model(x)
        valid = pos.ne(0)
        if loss_type == "ce":
            logits = hidden[valid] @ model.item_embedding.weight[1:].T
            loss = nn.functional.cross_entropy(logits, pos[valid] - 1)
        else:
            positive_scores = (hidden * model.item_embedding(pos)).sum(-1)
            negative_scores = (hidden * model.item_embedding(neg)).sum(-1)
            loss = loss_function(positive_scores[valid], torch.ones_like(positive_scores[valid]))
            loss = loss + loss_function(negative_scores[valid], torch.zeros_like(negative_scores[valid]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return float(torch.stack(losses).mean().cpu()) if losses else 0.0


def train_and_export(config, prepared=None, max_epochs=None, export=True):
    knobs = config["sasrec"]
    device = resolve_device(knobs.get("device", "cpu"))
    seed_everything(config["seed"], knobs["num_threads"],
                    deterministic=device.type == "cpu")
    if prepared is None:
        prepared = json.loads(project_path(config["paths"]["prepared"]).read_text())
    catalog = sorted(prepared["items"])
    mapping = {item: index + 1 for index, item in enumerate(catalog)}
    model = SASRec(len(catalog), knobs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=knobs["learning_rate"],
                                 betas=tuple(knobs.get("adam_betas", (0.9, 0.999))),
                                 weight_decay=knobs["weight_decay"])
    # Training uses ALL users' train sequences; evaluation uses the fixed cohort.
    inputs, positives, seen_keys = training_arrays(prepared["users"], mapping, knobs)
    rng = np.random.default_rng(config["seed"])
    eval_ids = set(prepared["eval_user_ids"])
    evaluation_users = [user for user in prepared["users"] if user["user_id"] in eval_ids]
    validation = query_rows(evaluation_users, "val")
    best_state, best_ndcg, best_epoch = copy.deepcopy(model.state_dict()), -1.0, 0
    curve = []
    generator = torch.Generator().manual_seed(config["seed"])
    epochs = max_epochs if max_epochs is not None else knobs["epochs"]
    patience = knobs.get("early_stopping_patience")
    started = time.perf_counter()
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        loss_type = knobs.get("loss", "bce")
        negatives = (sample_negatives(positives, seen_keys, len(catalog), rng)
                     if loss_type == "bce" else positives)
        loss = run_epoch(model, optimizer, inputs, positives, negatives,
                         knobs["batch_size"], generator, device, loss_type)
        train_seconds = time.perf_counter() - epoch_start
        model.eval()
        ranked = batch_full_catalog_rank(model, [row["history_ids"] for row in validation],
                                         catalog, mapping, device, knobs["eval_k"])
        metrics = evaluate(validation, {row["user_id"]: ranking
                                        for row, ranking in zip(validation, ranked)})
        epoch_seconds = time.perf_counter() - epoch_start
        curve.append({"epoch": epoch + 1, "loss": loss, "val": metrics,
                      "train_seconds": train_seconds, "epoch_seconds": epoch_seconds})
        improved = metrics["ndcg_at_10"] > best_ndcg
        if improved:
            best_ndcg, best_epoch = metrics["ndcg_at_10"], epoch + 1
            best_state = copy.deepcopy(model.state_dict())
        print(f"[sasrec] epoch {epoch + 1} loss={loss:.4f} val_ndcg@10={metrics['ndcg_at_10']:.5f} "
              f"val_recall@10={metrics['recall_at_10']:.4f} {'*' if improved else ''} "
              f"({train_seconds:.1f}s train, {epoch_seconds:.1f}s total)", flush=True)
        if patience is not None and epoch + 1 - best_epoch >= patience:
            print(f"[sasrec] early stop: no val NDCG gain for {patience} epochs", flush=True)
            break
    training_record = {"config": config, "device": str(device), "curve": curve,
                       "selected_val_ndcg": best_ndcg, "selected_epoch": best_epoch,
                       "epochs_run": len(curve), "train_wall_seconds": time.perf_counter() - started,
                       "training_sequences": int(len(inputs)), "protocol": prepared["protocol"],
                       "synthetic": prepared["synthetic"]}
    if not export:
        return training_record
    model.load_state_dict(best_state)
    model.eval()
    test = query_rows(evaluation_users, "test")
    rankings = batch_full_catalog_rank(model, [query["history_ids"] for query in test],
                                       catalog, mapping, device, knobs["top_k"])
    records = []
    # Prompts never receive val/test review text, ratings, or the target label.
    for query, ranking in zip(test, rankings):
        records.append({**query, "candidates": [prepared["items"][item] for item in ranking],
                        "history": [{key: prepared["items"][item][key]
                                     for key in ("parent_asin", "title")}
                                    for item in query["history_ids"][-knobs["max_seq_len"]:]]})
    output = project_path(config["paths"]["candidates"])
    write_jsonl(output, records)
    write_json(project_path(config["paths"]["outputs"]) / "sasrec_training.json", training_record)
    torch.save({"state_dict": best_state, "mapping": mapping, "config": knobs},
               output.parent / "sasrec.pt")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--time-epochs", type=int, default=None,
                        help="Timing probe: run N epochs, report seconds, export nothing.")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.time_epochs:
        record = train_and_export(config, max_epochs=args.time_epochs, export=False)
        per_epoch = record["train_wall_seconds"] / record["epochs_run"]
        maximum = config["sasrec"]["epochs"]
        print(json.dumps({"device": record["device"], "epochs_run": record["epochs_run"],
                          "seconds_per_epoch_incl_val": round(per_epoch, 2),
                          "max_epochs": maximum,
                          "worst_case_hours": round(per_epoch * maximum / 3600, 2),
                          "training_sequences": record["training_sequences"]}))
        return
    records = train_and_export(config)
    print(f"Exported {len(records)} users to {config['paths']['candidates']}")


if __name__ == "__main__":
    main()
