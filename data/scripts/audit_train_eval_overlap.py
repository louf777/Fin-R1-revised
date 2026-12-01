#!/usr/bin/env python3
"""Fail if registered SFT train files still overlap prepared evaluation subsets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd


def normalize(value) -> str:
    if value is None:
        return ''
    return str(value).replace('\r\n', '\n').replace('\r', '\n').strip()


def ws(text: str | None) -> str:
    return re.sub(r'\s+', ' ', normalize(text))


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def finance_query(record: dict) -> str:
    instruction = normalize(record.get('instruction'))
    input_text = normalize(record.get('input'))
    query = instruction
    if input_text:
        query += f'\n\nInput:\n{input_text}'
    return query


def ant_q_sft(instruction: str) -> str | None:
    match = re.search(r'问题[:：]\s*(.+?)(?:\n|$)', instruction)
    return ws(match.group(1)) if match else None


def ant_q_eval(query: str) -> str | None:
    match = re.search(r'Question:\s*(.+?)(?:\n\nChoices|\n\nReturn|$)', query, flags=re.S)
    return ws(match.group(1)) if match else None


def tfns_sft(instruction: str) -> str | None:
    match = re.search(r'Text:\s*(.+)', instruction, flags=re.S)
    return ws(match.group(1)) if match else None


def tfns_eval(query: str) -> str | None:
    match = re.search(r'Text:\s*(.+?)(?:\n\nReturn|$)', query, flags=re.S)
    return ws(match.group(1)) if match else None


def finqa_id(instruction: str) -> str | None:
    match = re.search(r'\nID:\s*([^\n]+)\n', instruction)
    return match.group(1).strip() if match else None


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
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
    parser.add_argument(
        '--rl-train',
        type=Path,
        default=Path(os.environ.get('FINR1_GRPO_TRAIN', str(repo_root / 'data' / 'grpo' / 'train.parquet'))),
    )
    parser.add_argument(
        '--rl-val',
        type=Path,
        default=Path(os.environ.get('FINR1_GRPO_VAL', str(repo_root / 'data' / 'grpo' / 'val.parquet'))),
    )
    args = parser.parse_args()

    if not args.sft_dir.is_dir():
        print(
            f'SFT directory not found: {args.sft_dir}\n'
            'Set FINR1_SFT_DATA_DIR in environment/paths.env, or pass --sft-dir.',
            file=sys.stderr,
        )
        return 2
    info_path = args.sft_dir / 'dataset_info.json'
    if not info_path.is_file():
        print(
            f'Missing {info_path}. Copy data/sft/dataset_info.json into the SFT directory first.',
            file=sys.stderr,
        )
        return 2
    info = json.loads(info_path.read_text(encoding='utf-8'))
    evals = {
        path.stem.replace('_test', ''): [
            json.loads(line)
            for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        for path in args.eval_dir.glob('*_test.jsonl')
    }
    failures: list[str] = []
    summary: dict[str, dict] = {}

    # Finance-Instruct exact prompt hash
    finance_meta = info['finance_instruct_sft']
    finance_rows = json.loads((args.sft_dir / finance_meta['file_name']).read_text(encoding='utf-8'))
    finance_hashes = {stable_hash(finance_query(row)) for row in finance_rows}
    finance_eval_hashes = {row['prompt_sha256'] for row in evals['finance_instruct_500k']}
    finance_hit = len(finance_hashes & finance_eval_hashes)
    summary['finance_instruct'] = {
        'train_file': finance_meta['file_name'],
        'train_rows': len(finance_rows),
        'exact_prompt_overlap': finance_hit,
    }
    if finance_hit:
        failures.append(f'Finance-Instruct exact prompt overlap: {finance_hit}')

    # Ant question overlap
    ant_meta = info['ant_finance_sft']
    ant_rows = json.loads((args.sft_dir / ant_meta['file_name']).read_text(encoding='utf-8'))
    ant_qs = {ant_q_sft(row['instruction']) for row in ant_rows}
    ant_qs.discard(None)
    ant_eval_qs = {ant_q_eval(row['query']) for row in evals['ant_finance']}
    ant_eval_qs.discard(None)
    ant_hit = len(ant_qs & ant_eval_qs)
    summary['ant_finance'] = {
        'train_file': ant_meta['file_name'],
        'train_rows': len(ant_rows),
        'question_overlap': ant_hit,
    }
    if ant_hit:
        failures.append(f'Ant-Finance question overlap: {ant_hit}')

    # TFNS tweet overlap
    tfns_meta = info['tfns_sft']
    tfns_rows = json.loads((args.sft_dir / tfns_meta['file_name']).read_text(encoding='utf-8'))
    tfns_texts = {tfns_sft(row['instruction']) for row in tfns_rows}
    tfns_texts.discard(None)
    tfns_eval_texts = {tfns_eval(row['query']) for row in evals['tfns']}
    tfns_eval_texts.discard(None)
    tfns_hit = len(tfns_texts & tfns_eval_texts)
    summary['tfns'] = {
        'train_file': tfns_meta['file_name'],
        'train_rows': len(tfns_rows),
        'text_overlap': tfns_hit,
    }
    if tfns_hit:
        failures.append(f'TFNS text overlap: {tfns_hit}')

    # FinQA id overlap
    finqa_rows = json.loads((args.sft_dir / info['finqa_sft']['file_name']).read_text(encoding='utf-8'))
    finqa_ids = {finqa_id(row['instruction']) for row in finqa_rows}
    finqa_ids.discard(None)
    finqa_eval_ids = {row['native_id'] for row in evals['finqa']}
    finqa_hit = len(finqa_ids & finqa_eval_ids)
    summary['finqa'] = {'id_overlap': finqa_hit, 'train_rows': len(finqa_rows)}
    if finqa_hit:
        failures.append(f'FinQA native_id overlap: {finqa_hit}')

    # RL vs eval native_id
    for label, path in [('rl_train', args.rl_train), ('rl_val', args.rl_val)]:
        if not path.is_file():
            summary[label] = {'missing': str(path)}
            continue
        frame = pd.read_parquet(path)
        ids = {row['extra_info'].get('native_id') for _, row in frame.iterrows()}
        hits = {
            name: len(ids & {row['native_id'] for row in evals[name]})
            for name in ('finqa', 'convfinqa')
        }
        summary[label] = {'rows': len(frame), 'native_id_overlap': hits}
        for name, count in hits.items():
            if count:
                failures.append(f'{label} vs {name} native_id overlap: {count}')

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        print('AUDIT FAILED:', file=sys.stderr)
        for item in failures:
            print(f'  - {item}', file=sys.stderr)
        return 1
    print('AUDIT PASSED: no train/eval contamination on checked keys.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
