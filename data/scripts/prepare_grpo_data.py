#!/usr/bin/env python3
"""Audit FinQA/ConvFinQA RL JSON and export deterministic verl parquet files."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "You are a helpful AI Assistant that provides well-reasoned and detailed responses. "
    "You first think about the reasoning process as an internal monologue and then provide "
    "the user with the answer. Respond in the following format:\n"
    "<think>\n...\n</think>\n<answer>\n...\n</answer>"
)


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


def prompt_key(value: str) -> str:
    return re.sub(r"\s+", " ", normalize_text(value).lower()).strip()


def question_key(value: str) -> str:
    return prompt_key(value).strip(" .?")


def last_question(instruction: str) -> str:
    matches = re.findall(
        r"(?:^|\n)Question:\s*(.*?)(?=\n(?:Answer|Question):|\Z)",
        instruction,
        flags=re.DOTALL,
    )
    return normalize_text(matches[-1]) if matches else ""


def canonical_answer(value: Any) -> tuple[str, Any]:
    text = prompt_key(str(value)).replace(",", "").replace("$", "").replace(" ", "")
    try:
        if text.endswith("%"):
            return "number", round(float(text[:-1]) / 100.0, 8)
        return "number", round(float(text), 8)
    except ValueError:
        return "text", text


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array: {path}")
    return data


def official_finqa_by_id(dataset_dir: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(dataset_dir.glob("*.json")):
        split = path.stem
        for item in load_json(path):
            result[item["id"]] = {
                "split": split,
                "answer": item["qa"].get("answer"),
                "exe_ans": item["qa"].get("exe_ans"),
                "program": item["qa"].get("program"),
                "native_id": item["id"],
            }
    return result


def official_conv_candidates(dataset_dir: Path) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for path in sorted(dataset_dir.glob("*turn*.json")):
        split = path.stem
        for item in load_json(path):
            annotation = item.get("annotation", {})
            dialogue = annotation.get("cur_dial") or []
            if not dialogue:
                continue
            context = " ".join(
                str(annotation.get(key, ""))
                for key in ("amt_pre_text", "amt_table", "amt_post_text")
            )
            result[question_key(dialogue[-1])].append(
                {
                    "split": split,
                    "answer": annotation.get("exe_ans"),
                    "program": annotation.get("cur_program"),
                    "native_id": item.get("id"),
                    "context_tokens": set(prompt_key(context).split()),
                }
            )
    return result


def has_forbidden_control(text: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" and ch not in "\n\t" for ch in text)


def locate_finqa_source(instruction: str, official: dict[str, dict[str, Any]]) -> tuple[dict[str, Any] | None, str | None]:
    match = re.search(r"(?:^|\n)ID:\s*([^\n]+)", instruction)
    if not match:
        return None, "missing_finqa_id"
    native_id = normalize_text(match.group(1))
    source = official.get(native_id)
    if source is None:
        return None, "finqa_id_not_in_official_source"
    if source["split"] != "train":
        return None, f"unexpected_official_split:{source['split']}"
    return source, None


def locate_conv_source(
    instruction: str,
    answer: str,
    official: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, Any] | None, str | None]:
    question = last_question(instruction)
    if not question:
        return None, "missing_last_question"
    candidates = official.get(question_key(question), [])
    answer_key = canonical_answer(answer)
    candidates = [item for item in candidates if canonical_answer(item["answer"]) == answer_key]
    if not candidates:
        return None, "answer_not_verified_against_official_source"

    instruction_tokens = set(prompt_key(instruction).split())
    scored = []
    for item in candidates:
        context_tokens = item["context_tokens"]
        coverage = len(instruction_tokens & context_tokens) / max(1, len(context_tokens))
        scored.append((coverage, str(item["native_id"]), item))
    scored.sort(key=lambda item: (-item[0], item[1]))
    source = dict(scored[0][2])
    source.pop("context_tokens", None)
    source["context_coverage"] = round(scored[0][0], 6)
    if source["split"] != "train_turn":
        return None, f"unexpected_official_split:{source['split']}"
    return source, None


def make_verl_row(dataset: str, instruction: str, answer: str, source: dict[str, Any]) -> dict[str, Any]:
    key = prompt_key(instruction)
    uid = f"{dataset.lower()}-{sha256_text(key)[:20]}"
    return {
        "data_source": f"finr1/{dataset}",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ],
        "ability": "financial_reasoning",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {
            "uid": uid,
            "source": dataset,
            "official_split": source["split"],
            "native_id": source["native_id"],
            "program": source.get("program"),
            "question": last_question(instruction),
            "prompt_sha256": sha256_text(key),
            "prompt_chars": len(instruction),
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def split_rows(rows: list[dict[str, Any]], val_ratio: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    by_source: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        by_source[row["data_source"]].append(row)
    for source_rows in by_source.values():
        ordered = sorted(source_rows, key=lambda row: sha256_text("split-v1|" + row["extra_info"]["prompt_sha256"]))
        val_count = max(1, round(len(ordered) * val_ratio))
        val.extend(ordered[:val_count])
        train.extend(ordered[val_count:])
    train.sort(key=lambda row: row["extra_info"]["uid"])
    val.sort(key=lambda row: row["extra_info"]["uid"])
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[2]
    # Workspace must contain data-fin-r1-7b/RL_data and data-source/{FinQA,ConvFinQA}.
    root_default = Path(
        os.environ.get("FINR1_RAW_DATA_ROOT", str(repo_root / "external" / "data"))
    )
    parser.add_argument("--workspace", type=Path, default=root_default)
    parser.add_argument("--output-dir", type=Path, default=repo_root / "data" / "grpo")
    parser.add_argument("--val-ratio", type=float, default=0.10)
    args = parser.parse_args()
    if not 0.0 < args.val_ratio < 0.5:
        raise ValueError("--val-ratio must be between 0 and 0.5")

    workspace = args.workspace.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    inputs = {
        "FinQA": workspace / "data-fin-r1-7b/RL_data/FinQA_RL.json",
        "ConvFinQA": workspace / "data-fin-r1-7b/RL_data/Convfinqa_RL.json",
    }
    finqa_official = official_finqa_by_id(workspace / "data-source/FinQA/dataset")
    conv_official = official_conv_candidates(workspace / "data-source/ConvFinQA/data")

    raw_by_dataset = {name: load_json(path) for name, path in inputs.items()}
    prompt_groups: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
    for dataset, rows in raw_by_dataset.items():
        for index, row in enumerate(rows):
            instruction = normalize_text(row.get("instruction"))
            prompt_groups[(dataset, prompt_key(instruction))].append((index, row))

    conflict_keys = {
        key for key, grouped in prompt_groups.items()
        if len({canonical_answer(item.get("output")) for _, item in grouped}) > 1
    }

    accepted: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    duplicate_rows = 0
    report_sources: dict[str, dict[str, int]] = {}

    for dataset, rows in raw_by_dataset.items():
        counts: collections.Counter[str] = collections.Counter()
        seen_prompts: set[str] = set()
        for index, row in enumerate(rows):
            counts["input_rows"] += 1
            instruction = normalize_text(row.get("instruction"))
            answer = normalize_text(row.get("output"))
            key = prompt_key(instruction)
            reason = None
            if not instruction:
                reason = "empty_instruction"
            elif not answer:
                reason = "empty_answer"
            elif has_forbidden_control(instruction) or has_forbidden_control(answer):
                reason = "forbidden_control_character"
            elif (dataset, key) in conflict_keys:
                reason = "conflicting_answers_for_identical_prompt"
            elif key in seen_prompts:
                duplicate_rows += 1
                counts["deduplicated_same_answer"] += 1
                continue

            source = None
            if reason is None:
                if dataset == "FinQA":
                    source, reason = locate_finqa_source(instruction, finqa_official)
                    if source is not None and canonical_answer(answer) not in {
                        canonical_answer(source["answer"]), canonical_answer(source["exe_ans"])
                    }:
                        reason = "answer_mismatch_with_official_source"
                else:
                    source, reason = locate_conv_source(instruction, answer, conv_official)

            if reason is not None or source is None:
                counts[f"quarantine:{reason}"] += 1
                quarantine.append(
                    {
                        "dataset": dataset,
                        "row_index": index,
                        "reason": reason,
                        "instruction": instruction,
                        "answer": answer,
                    }
                )
                continue

            seen_prompts.add(key)
            accepted.append(make_verl_row(dataset, instruction, answer, source))
            counts["accepted_unique"] += 1
        report_sources[dataset] = dict(sorted(counts.items()))

    train, val = split_rows(accepted, args.val_ratio)
    train_keys = {row["extra_info"]["prompt_sha256"] for row in train}
    val_keys = {row["extra_info"]["prompt_sha256"] for row in val}
    if train_keys & val_keys:
        raise AssertionError("Prompt leakage between train and validation splits")

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install pyarrow first: python3 -m pip install pyarrow") from exc

    pq.write_table(pa.Table.from_pylist(train), output_dir / "train.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(val), output_dir / "val.parquet", compression="zstd")
    write_jsonl(output_dir / "train.jsonl", train)
    write_jsonl(output_dir / "val.jsonl", val)
    write_jsonl(output_dir / "quarantine.jsonl", quarantine)

    def source_counts(items: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(collections.Counter(row["data_source"] for row in items).items()))

    report = {
        "schema": "verl-rlhf-v1",
        "system_prompt": SYSTEM_PROMPT,
        "split_method": "source-stratified deterministic sha256, split-v1",
        "val_ratio": args.val_ratio,
        "source_reports": report_sources,
        "accepted_before_split": len(accepted),
        "deduplicated_rows": duplicate_rows,
        "quarantined_rows": len(quarantine),
        "train_rows": len(train),
        "validation_rows": len(val),
        "train_source_counts": source_counts(train),
        "validation_source_counts": source_counts(val),
        "input_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()
        },
    }
    (output_dir / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_lines = []
    for name in ("train.parquet", "val.parquet", "train.jsonl", "val.jsonl", "quarantine.jsonl", "audit_report.json"):
        path = output_dir / name
        manifest_lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
