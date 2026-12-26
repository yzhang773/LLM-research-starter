"""Public Amazon review preparation and deterministic synthetic smoke fixture.

Large categories (e.g. Video_Games: ~4.6M raw reviews, 2.7 GB JSONL) are read
in a streaming two-pass fashion with pyarrow: pass one reads only the
interaction columns; review text is fetched in pass two for train rows only.
No list-of-dicts materialisation of the raw file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.common import load_config, project_path, write_json

INTERACTION_COLUMNS = ["user_id", "parent_asin", "timestamp", "rating"]
JSON_BLOCK_BYTES = 64 << 20


def iterative_k_core(reviews, k=5):
    """Repeatedly remove users/items below k, measured on unique interactions."""
    frame = reviews.copy()
    while not frame.empty:
        before = len(frame)
        user_counts = frame.groupby("user_id")["parent_asin"].nunique()
        frame = frame[frame.user_id.isin(user_counts[user_counts >= k].index)]
        item_counts = frame.groupby("parent_asin")["user_id"].nunique()
        frame = frame[frame.parent_asin.isin(item_counts[item_counts >= k].index)]
        if len(frame) == before:
            break
    return frame.reset_index(drop=True)


def leave_one_out(reviews):
    """One row per user, strict train < val < test; ties handled before k-core.

    Vectorised: one global stable sort instead of a per-user Python sort.
    Equivalent to sorting each user's group by (timestamp, parent_asin).
    """
    if reviews.empty:
        return []
    frame = reviews.sort_values(["user_id", "timestamp", "parent_asin"], kind="stable")
    frame = frame.drop_duplicates(["user_id", "timestamp"], keep="first")
    frame = frame[frame.groupby("user_id")["timestamp"].transform("size") >= 3]
    if frame.empty:
        return []
    columns = [column for column in frame.columns if column != "text"]
    records = frame[columns].to_dict("records")
    user_ids = frame.user_id.astype(str).to_numpy()
    boundaries = np.flatnonzero(user_ids[1:] != user_ids[:-1]) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(records)]])
    return [{"user_id": str(user_ids[start]), "train": records[start:end - 2],
             "val": records[end - 2], "test": records[end - 1]}
            for start, end in zip(starts.tolist(), ends.tolist())]


def build_items(training, catalog, meta_by_id, limit, neutral_rating):
    """Train-only item features with ONE groupby pass (not a scan per item).

    `training` must be in canonical order (users sorted, each user's train rows
    chronological); ties in an item's timestamps then keep that order, matching
    the former per-item stable sort.
    """
    training = training.sort_values(["parent_asin", "timestamp"], kind="stable")
    ratings = pd.to_numeric(training["rating"], errors="coerce")
    averages = ratings.groupby(training["parent_asin"]).mean().dropna().to_dict()
    texts = training["text"] if "text" in training else pd.Series(index=training.index, dtype=object)
    nonempty = texts.map(lambda text: isinstance(text, str) and bool(text.strip()))
    latest = texts[nonempty].groupby(training.loc[nonempty, "parent_asin"]).last().to_dict()
    items = {}
    for asin in catalog:
        source = meta_by_id.get(asin, {})
        items[asin] = {
            "parent_asin": asin, "title": source.get("title") or asin,
            "average_rating": float(averages[asin]) if asin in averages else neutral_rating,
            "review": latest.get(asin, "")[:limit],
            # Provenance only: this aggregate includes future/held-out reviews.
            # It MUST NOT be passed to a ranker or used as the heuristic feature.
            "public_average_rating": source.get("average_rating"),
            "feature_source": "train_only",
        }
    return items


def synthetic_data(config):
    knobs = config["data"]["synthetic"]
    n_users, n_items, length = (knobs["users"], knobs["items"], knobs["interactions_per_user"])
    rng = np.random.default_rng(config["seed"])
    reviews = []
    # Balanced cyclic windows: every item has >= k users in the default fixture.
    for user in range(n_users):
        start = (user * n_items // n_users) % n_items
        for position in range(length):
            item = (start + position) % n_items
            reviews.append({"user_id": f"u{user:04d}", "parent_asin": f"I{item:04d}",
                            "timestamp": 1000 + position * 100 + user,
                            "rating": int(rng.integers(1, 6)),
                            "text": f"Synthetic review for item {item}."})
    meta = {f"I{item:04d}": {"parent_asin": f"I{item:04d}", "title": f"Synthetic item {item}",
                             "average_rating": 4.0} for item in range(n_items)}
    return pd.DataFrame(reviews), meta, None


def _open_json(path, fields):
    """Streaming pyarrow JSONL reader that parses only `fields` (others ignored)."""
    import pyarrow as pa
    from pyarrow import json as pajson
    schema = pa.schema(fields)
    return pajson.open_json(
        path, read_options=pajson.ReadOptions(block_size=JSON_BLOCK_BYTES),
        parse_options=pajson.ParseOptions(explicit_schema=schema,
                                          unexpected_field_behavior="ignore"))


def _interaction_fields():
    import pyarrow as pa
    return [("user_id", pa.string()), ("parent_asin", pa.string()),
            ("timestamp", pa.int64()), ("rating", pa.float64())]


def read_interactions(review_path):
    """Pass 1: interaction columns only, plus file order for stable tie-breaking."""
    import pyarrow as pa
    frames, offset = [], 0
    for batch in _open_json(review_path, _interaction_fields()):
        frame = pa.Table.from_batches([batch]).to_pandas()
        frame["row"] = np.arange(offset, offset + len(frame), dtype=np.int64)
        offset += len(frame)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=INTERACTION_COLUMNS + ["row"])


def read_review_text(review_path, rows, limit):
    """Pass 2: text for the given file rows only (the deduplicated train rows).

    Emptiness is decided on the full text; stored text is truncated to `limit`.
    """
    import pyarrow as pa
    wanted = np.sort(np.asarray(rows, dtype=np.int64))
    found, offset = {}, 0
    for batch in _open_json(review_path, [("text", pa.string())]):
        size = batch.num_rows
        lo, hi = np.searchsorted(wanted, [offset, offset + size])
        if hi > lo:
            texts = batch.column(0).to_pylist()
            for row in wanted[lo:hi].tolist():
                text = texts[row - offset]
                if isinstance(text, str) and text.strip():
                    found[row] = text[:limit]
        offset += size
    return found


def read_metadata(meta_path, wanted):
    """Titles/public aggregates for catalog items only (JSONL or Parquet)."""
    import pyarrow as pa
    meta = {}
    if str(meta_path).endswith(".parquet"):
        import pyarrow.parquet as pq
        table = pq.read_table(meta_path, columns=["parent_asin", "title", "average_rating"])
        batches = table.to_batches()
    else:
        batches = _open_json(meta_path, [("parent_asin", pa.string()), ("title", pa.string()),
                                         ("average_rating", pa.float64())])
    for batch in batches:
        for row in batch.to_pylist():
            asin = row.get("parent_asin")
            if asin and asin in wanted:  # last occurrence wins, as before
                meta[asin] = row
    return meta


def load_public_data(config):
    """Download files INSIDE the pinned HF dataset; never executes dataset scripts."""
    from huggingface_hub import hf_hub_download
    data = config["data"]
    kwargs = {"repo_id": data["dataset_id"], "repo_type": "dataset",
              "revision": data["revision"], "cache_dir": str(project_path(".cache/hf"))}
    review_path = hf_hub_download(filename=data["review_file"], **kwargs)
    meta_path = hf_hub_download(filename=data["meta_file"], **kwargs)
    started = time.perf_counter()
    reviews = read_interactions(review_path)
    print(f"[data] read {len(reviews):,} raw interactions in {time.perf_counter() - started:.1f}s",
          flush=True)
    return reviews, meta_path, review_path


def prepare(config, synthetic=False):
    if synthetic:
        reviews, metadata, review_path = synthetic_data(config)
    else:
        reviews, metadata, review_path = load_public_data(config)
    raw_interactions = len(reviews)
    if "row" not in reviews:
        reviews["row"] = np.arange(len(reviews), dtype=np.int64)
    reviews = reviews.dropna(subset=["user_id", "parent_asin", "timestamp"]).copy()
    reviews["user_id"] = reviews.user_id.astype(str)
    reviews["parent_asin"] = reviews.parent_asin.astype(str)
    reviews["timestamp"] = pd.to_numeric(reviews.timestamp)
    reviews = reviews.sort_values(["user_id", "timestamp", "parent_asin"], kind="stable")
    # One earliest review per user-item. One event per user timestamp avoids
    # ambiguous val/test time ties. This is applied BEFORE iterative filtering.
    reviews = reviews.drop_duplicates(["user_id", "parent_asin"], keep="first")
    reviews = reviews.drop_duplicates(["user_id", "timestamp"], keep="first")
    reviews = iterative_k_core(reviews, config["data"]["k_core"])
    users = leave_one_out(reviews)
    train_rows = [row for user in users for row in user["train"]]
    training = pd.DataFrame(train_rows, columns=[c for c in reviews.columns if c != "text"])
    limit = config["data"]["review_max_chars"]
    if synthetic:
        text_by_row = reviews.set_index("row")["text"].to_dict()
        training["text"] = training["row"].map(text_by_row)
    else:
        started = time.perf_counter()
        text_by_row = read_review_text(review_path, training["row"].to_numpy(), limit)
        training["text"] = training["row"].map(text_by_row)
        print(f"[data] attached train-only review text in {time.perf_counter() - started:.1f}s",
              flush=True)
    catalog = sorted(reviews.parent_asin.unique().tolist())
    if not synthetic:
        metadata = read_metadata(metadata, set(catalog))
    items = build_items(training, catalog, metadata, limit, config["data"]["neutral_rating"])
    for user in users:
        for row in [*user["train"], user["val"], user["test"]]:
            row.pop("row", None)
    user_ids = sorted(user["user_id"] for user in users)
    subset = config["data"].get("eval_subset_users")
    if subset is not None:
        rng = np.random.default_rng(config["seed"])
        user_ids = sorted(rng.choice(user_ids, min(int(subset), len(user_ids)), replace=False).tolist())
    stats = {"raw_interactions": int(raw_interactions), "users": len(users), "items": len(catalog),
             "interactions": int(sum(len(u["train"]) + 2 for u in users)),
             "train_interactions": len(train_rows),
             "items_with_title": sum(asin in metadata for asin in catalog),
             "items_with_train_review": sum(bool(items[a]["review"]) for a in catalog)}
    result = {"seed": config["seed"], "synthetic": synthetic, "users": users,
              "eval_user_ids": user_ids, "items": items, "dataset": config["data"], "stats": stats,
              "protocol": "per-user chronological leave-one-out; train-only features"}
    write_json(project_path(config["paths"]["prepared"]), result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    result = prepare(load_config(args.config), args.synthetic)
    print(json.dumps({**result["stats"], "eval_users": len(result["eval_user_ids"]),
                      "synthetic": result["synthetic"]}))


if __name__ == "__main__":
    main()
