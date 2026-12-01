#!/usr/bin/env python3
"""Measure chat-template token lengths before launching verl."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]


def prompt_token_length(tokenizer, messages: list) -> int:
    """Return chat-template token count.

    Recent transformers may return a ``BatchEncoding`` (Mapping) instead of a
    bare list when ``tokenize=True``. Using ``len(batch_encoding)`` would wrongly
    count dict keys (usually 2), so always read ``input_ids``.
    """
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )
    if isinstance(encoded, Mapping):
        input_ids = encoded["input_ids"]
    else:
        input_ids = encoded
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    return len(input_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--max-prompt-length", type=int, default=4096)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    rows = pq.read_table(args.data).to_pylist()
    lengths = [prompt_token_length(tokenizer, row["prompt"]) for row in rows]
    report = {
        "rows": len(rows),
        "p50": percentile(lengths, 0.50),
        "p90": percentile(lengths, 0.90),
        "p95": percentile(lengths, 0.95),
        "p99": percentile(lengths, 0.99),
        "max": max(lengths),
        "over_limit": sum(length > args.max_prompt_length for length in lengths),
        "limit": args.max_prompt_length,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
