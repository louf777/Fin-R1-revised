#!/usr/bin/env python3
"""Build SFT train splits that exclude Fin-R1 paper-eval holdouts / overlaps.

Paper logic (§5.1):
- Finance-Instruct: custom 10% test subset → remove the full deterministic 10% holdout
  from SFT training (not only the 1,000 evaluation rows).
- Ant-Finance: randomly sample ≤1,000 for testing → keep the prepared eval subset fixed,
  remove SFT rows whose question text matches any evaluation question.
- TFNS: remove the rare exact tweet collision with the valid-split eval subset.

Writes train JSON next to the original SFT files and a JSON report. Originals are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PREPARE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PREPARE_DIR))
from prepare_eval_data import (  # noqa: E402
    FINANCE_INSTRUCT_HOLDOUT_FRACTION,
    extract_reference_answer,
    finance_instruct_rows,
    normalize,
    stable_hash,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def ws(text: str | None) -> str:
    return re.sub(r'\s+', ' ', normalize(text))


def finance_holdout_indices(source_path: Path, seed: int) -> tuple[set[int], dict[str, Any]]:
    """Return every source index whose prompt belongs to the 10% eval holdout.

    ``finance_instruct_rows`` keeps one representative per clean prompt for the
    holdout ranking. Training exclusion must also drop same-prompt duplicates that
    share a holdout ``prompt_sha256``, otherwise exact prompt leakage remains.
    """
    records = json.loads(source_path.read_text(encoding='utf-8'))
    prepared: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        instruction = normalize(record['instruction'])
        input_text = normalize(record['input'])
        output = normalize(record['output'])
        reference, _ = extract_reference_answer(output)
        if not instruction or not output or not reference:
            continue
        query = instruction
        if input_text:
            query += f'\n\nInput:\n{input_text}'
        prepared.append(
            {
                'index': index,
                'prompt_sha256': stable_hash(query),
                'reference': reference,
            }
        )

    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in prepared:
        by_prompt[item['prompt_sha256']].append(item)
    conflicting = {
        prompt
        for prompt, items in by_prompt.items()
        if len({item['reference'] for item in items}) > 1
    }
    clean_unique = [items[0] for prompt, items in by_prompt.items() if prompt not in conflicting]
    clean_unique.sort(key=lambda item: stable_hash(f'{seed}|holdout|{item["prompt_sha256"]}'))
    holdout_size = round(len(clean_unique) * FINANCE_INSTRUCT_HOLDOUT_FRACTION)
    holdout = clean_unique[:holdout_size]
    holdout_prompts = {item['prompt_sha256'] for item in holdout}
    # Drop every source row that shares a holdout prompt hash (incl. same-answer dupes).
    indices = {item['index'] for item in prepared if item['prompt_sha256'] in holdout_prompts}

    eval_rows, eval_details = finance_instruct_rows(source_path, seed)
    eval_indices = {int(row['native_id'].split('-', 1)[1]) for row in eval_rows}
    eval_prompts = {row['prompt_sha256'] for row in eval_rows}
    if not eval_prompts <= holdout_prompts:
        raise RuntimeError('Finance-Instruct evaluation prompts are not a subset of the 10% holdout')
    if not eval_indices <= indices:
        raise RuntimeError('Finance-Instruct evaluation indices were not fully excluded')

    details = {
        **{k: v for k, v in eval_details.items() if k != 'source_sha256'},
        'holdout_prompt_groups': len(holdout_prompts),
        'holdout_representative_indices': sorted(item['index'] for item in holdout),
        'excluded_source_indices': sorted(indices),
        'evaluation_indices': sorted(eval_indices),
        'train_rows': len(records) - len(indices),
        'excluded_holdout_rows': len(indices),
    }
    return indices, details


def ant_question_from_sft(instruction: str) -> str | None:
    match = re.search(r'问题[:：]\s*(.+?)(?:\n|$)', instruction)
    return ws(match.group(1)) if match else None


def ant_question_from_eval(query: str) -> str | None:
    match = re.search(r'Question:\s*(.+?)(?:\n\nChoices|\n\nReturn|$)', query, flags=re.S)
    return ws(match.group(1)) if match else None


def tfns_text_from_sft(instruction: str) -> str | None:
    match = re.search(r'Text:\s*(.+)', instruction, flags=re.S)
    return ws(match.group(1)) if match else None


def tfns_text_from_eval(query: str) -> str | None:
    match = re.search(r'Text:\s*(.+?)(?:\n\nReturn|$)', query, flags=re.S)
    return ws(match.group(1)) if match else None


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        '--sft-dir',
        type=Path,
        default=Path(
            os.environ.get(
                'FINR1_SFT_DATA_DIR',
                str(repo_root / 'external' / 'data' / 'SFT_data'),
            )
        ),
    )
    parser.add_argument(
        '--eval-dir',
        type=Path,
        default=Path(os.environ.get('FINR1_EVAL_DIR', str(repo_root / 'data' / 'eval'))),
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--report-path',
        type=Path,
        default=None,
        help='Defaults to <sft-dir>/decontamination_report.json',
    )
    args = parser.parse_args()
    sft_dir: Path = args.sft_dir
    eval_dir: Path = args.eval_dir
    report_path = args.report_path or (sft_dir / 'decontamination_report.json')

    report: dict[str, Any] = {
        'protocol': (
            'Exclude Fin-R1 §5.1 evaluation material from SFT training while keeping '
            'the prepared evaluation subsets fixed (paper-aligned holdout / sampled test).'
        ),
        'seed': args.seed,
        'sft_dir': str(sft_dir),
        'eval_dir': str(eval_dir),
        'datasets': {},
    }

    # ---- Finance-Instruct ----
    finance_src = sft_dir / 'Finance_instruct_SFT.json'
    finance_records = json.loads(finance_src.read_text(encoding='utf-8'))
    holdout_indices, finance_details = finance_holdout_indices(finance_src, args.seed)
    finance_train = [
        record for index, record in enumerate(finance_records) if index not in holdout_indices
    ]
    finance_out = sft_dir / 'Finance_instruct_SFT_train.json'
    write_json(finance_out, finance_train)
    report['datasets']['finance_instruct'] = {
        **finance_details,
        'source_file': finance_src.name,
        'source_sha256': file_sha256(finance_src),
        'train_file': finance_out.name,
        'train_sha256': file_sha256(finance_out),
        'train_rows': len(finance_train),
    }

    # ---- Ant-Finance ----
    ant_src = sft_dir / 'Ant_Finance_SFT.json'
    ant_records = json.loads(ant_src.read_text(encoding='utf-8'))
    ant_eval = [
        json.loads(line)
        for line in (eval_dir / 'ant_finance_test.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    ant_eval_questions = {ant_question_from_eval(row['query']) for row in ant_eval}
    ant_eval_questions.discard(None)
    ant_removed = []
    ant_train = []
    for index, record in enumerate(ant_records):
        question = ant_question_from_sft(record['instruction'])
        if question and question in ant_eval_questions:
            ant_removed.append({'index': index, 'question': question})
        else:
            ant_train.append(record)
    ant_out = sft_dir / 'Ant_Finance_SFT_train.json'
    write_json(ant_out, ant_train)
    report['datasets']['ant_finance'] = {
        'source_file': ant_src.name,
        'source_sha256': file_sha256(ant_src),
        'train_file': ant_out.name,
        'train_sha256': file_sha256(ant_out),
        'source_rows': len(ant_records),
        'train_rows': len(ant_train),
        'removed_rows': len(ant_removed),
        'eval_rows': len(ant_eval),
        'eval_questions': len(ant_eval_questions),
        'match_key': 'normalized Chinese/English question text',
        'removed_indices': [item['index'] for item in ant_removed],
    }

    # ---- TFNS (single known collision) ----
    tfns_src = sft_dir / 'TFNS_SFT.json'
    tfns_records = json.loads(tfns_src.read_text(encoding='utf-8'))
    tfns_eval = [
        json.loads(line)
        for line in (eval_dir / 'tfns_test.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    tfns_eval_texts = {tfns_text_from_eval(row['query']) for row in tfns_eval}
    tfns_eval_texts.discard(None)
    tfns_removed = []
    tfns_train = []
    for index, record in enumerate(tfns_records):
        text = tfns_text_from_sft(record['instruction'])
        if text and text in tfns_eval_texts:
            tfns_removed.append({'index': index, 'text': text[:200]})
        else:
            tfns_train.append(record)
    tfns_out = sft_dir / 'TFNS_SFT_train.json'
    write_json(tfns_out, tfns_train)
    report['datasets']['tfns'] = {
        'source_file': tfns_src.name,
        'source_sha256': file_sha256(tfns_src),
        'train_file': tfns_out.name,
        'train_sha256': file_sha256(tfns_out),
        'source_rows': len(tfns_records),
        'train_rows': len(tfns_train),
        'removed_rows': len(tfns_removed),
        'removed': tfns_removed,
    }

    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
