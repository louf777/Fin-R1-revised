#!/usr/bin/env python3
"""Prepare the five deterministic local subsets used by Fin-R1 paper evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

SUBSET_SIZE = 1000
FINANCE_INSTRUCT_HOLDOUT_FRACTION = 0.10


def normalize(value: Any) -> str:
    if value is None:
        return ''
    return str(value).replace('\r\n', '\n').replace('\r', '\n').strip()


def stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def stable_id(*parts: str) -> str:
    return stable_hash('|'.join(parts))[:24]


def extract_last_boxed(text: str) -> str | None:
    """Return the last complete boxed payload, including nested braces."""
    starts = list(re.finditer(r'\\boxed\s*\{', text, flags=re.IGNORECASE))
    for match in reversed(starts):
        depth = 1
        index = match.end()
        while index < len(text):
            if text[index] == '\\':
                index += 2
                continue
            if text[index] == '{':
                depth += 1
            elif text[index] == '}':
                depth -= 1
                if depth == 0:
                    return text[match.end() : index].strip()
            index += 1
    return None


def extract_reference_answer(output: str) -> tuple[str, str]:
    """Extract the final supervised answer without retaining chain-of-thought text."""
    answer_blocks = re.findall(r'<answer>\s*(.*?)\s*</answer>', output, flags=re.DOTALL | re.IGNORECASE)
    answer = answer_blocks[-1].strip() if answer_blocks else output.strip()
    boxed = extract_last_boxed(answer)
    if boxed:
        return boxed, 'last_boxed_in_answer'
    return answer, 'answer_block'


def table_to_markdown(table: list[list[Any]]) -> str:
    rows = [[normalize(cell).replace('|', '\\|') for cell in row] for row in table]
    if not rows:
        return ''
    width = max(len(row) for row in rows)
    rows = [row + [''] * (width - len(row)) for row in rows]
    header = rows[0]
    body = rows[1:]
    lines = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * width) + ' |']
    lines.extend('| ' + ' | '.join(row) + ' |' for row in body)
    return '\n'.join(lines)


def random_sample(rows: list[dict[str, Any]], size: int, seed: int) -> list[dict[str, Any]]:
    if len(rows) <= size:
        return rows
    return random.Random(seed).sample(rows, size)


def drop_conflicting_prompt_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove every row in an exact-prompt group that has contradictory reference answers."""
    answers_by_prompt: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        answers_by_prompt[row['prompt_sha256']].add(normalize(row['response']))
    conflicting = {prompt for prompt, answers in answers_by_prompt.items() if len(answers) > 1}
    clean_rows = [row for row in rows if row['prompt_sha256'] not in conflicting]
    return clean_rows, len(rows) - len(clean_rows)


def finqa_rows(data_root: Path) -> list[dict[str, Any]]:
    path = data_root / 'FinQA' / 'dataset' / 'test.json'
    records = json.loads(path.read_text(encoding='utf-8'))
    rows = []
    for record in records:
        qa = record['qa']
        query = (
            'Please answer the question based on all the information provided below.\n\n'
            f'Document: {record.get("filename", "")}\n\n'
            f'Previous text:\n{normalize(" ".join(record.get("pre_text", [])))}\n\n'
            f'Table:\n{table_to_markdown(record.get("table_ori") or record.get("table") or [])}\n\n'
            f'Following text:\n{normalize(" ".join(record.get("post_text", [])))}\n\n'
            f'Question: {normalize(qa["question"])}\n\n'
            'Reason step by step and provide the final answer.'
        )
        answer = qa.get('answer')
        if answer is None or not normalize(answer):
            answer = qa.get('exe_ans')
        rows.append(make_row('finqa', record['id'], 'test', query, answer, 'test'))
    return rows


def convfinqa_rows(data_root: Path) -> list[dict[str, Any]]:
    path = data_root / 'ConvFinQA' / 'data' / 'dev_turn.json'
    records = json.loads(path.read_text(encoding='utf-8'))
    rows = []
    for record in records:
        annotation = record['annotation']
        dialogue = annotation.get('cur_dial') or []
        # ``answer_list`` contains symbolic program operands such as A0/A1.  The
        # executed answers are the only valid natural-language conversation history.
        answers = annotation.get('exe_ans_list') or []
        turn_index = int(annotation.get('turn_ind', len(dialogue) - 1))
        if turn_index != len(dialogue) - 1:
            raise ValueError(
                f'ConvFinQA turn index {turn_index} does not match dialogue length {len(dialogue)} '
                f'for {record.get("id")}'
            )
        if len(answers) < turn_index:
            raise ValueError(f'ConvFinQA history answers are incomplete for {record.get("id")}')
        history = []
        for index, question in enumerate(dialogue[:-1]):
            history.append(f'Question: {normalize(question)}')
            if index < len(answers):
                history.append(f'Answer: {normalize(answers[index])}')
        history_text = '\n'.join(history) if history else '(none)'
        current_question = normalize(dialogue[-1]) if dialogue else ''
        query = (
            'Read the following financial report and table carefully. Use the conversation history '
            'when answering the current question. The answer may require calculation.\n\n'
            f'Previous text:\n{normalize(" ".join(record.get("pre_text", [])))}\n\n'
            f'Table:\n{table_to_markdown(record.get("table_ori") or record.get("table") or [])}\n\n'
            f'Following text:\n{normalize(" ".join(record.get("post_text", [])))}\n\n'
            f'Conversation history:\n{history_text}\n\n'
            f'Current question: {current_question}\n\n'
            'Reason step by step and provide the final answer.'
        )
        native_id = record.get('id') or f'{record.get("filename", "unknown")}-{turn_index}'
        rows.append(
            make_row(
                'convfinqa',
                native_id,
                'dev_turn',
                query,
                annotation.get('exe_ans'),
                str(annotation.get('cur_type', 'unknown')),
            )
        )
    return rows


def ant_finance_rows(data_root: Path) -> list[dict[str, Any]]:
    ant_root = data_root / 'Ant_Finance' / 'data' / 'Ant'
    rows = []
    for path in sorted(ant_root.glob('*/*.csv')):
        category = path.parent.name
        task = path.stem
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for record in csv.DictReader(handle):
                answer = normalize(record.get('answer'))
                if not answer:
                    continue
                context = normalize(record.get('context'))
                question = normalize(record.get('question'))
                choices = []
                for letter in 'ABCDEFGHIJ':
                    choice = normalize(record.get(letter))
                    if choice:
                        choices.append(f'{letter}. {choice}')
                parts = ['Answer the following Chinese financial question.']
                if context:
                    parts.append(f'Context:\n{context}')
                parts.append(f'Question:\n{question}')
                if choices:
                    parts.append('Choices:\n' + '\n'.join(choices))
                    parts.append('Return the final option letter.')
                else:
                    parts.append('Return the final judgment exactly as 是 or 否.')
                native_id = f'{category}/{task}/{normalize(record.get("id"))}'
                rows.append(
                    make_row(
                        'ant_finance',
                        native_id,
                        'public_labeled',
                        '\n\n'.join(parts),
                        answer,
                        f'{category}/{task}',
                    )
                )
    return rows


def tfns_rows(data_root: Path) -> list[dict[str, Any]]:
    path = data_root / 'TFNS' / 'sent_valid.csv'
    rows = []
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for index, record in enumerate(csv.DictReader(handle)):
            text = normalize(record['text'])
            query = (
                'Below is a finance-related tweet. Classify its sentiment.\n'
                '0 represents Bearish; 1 represents Bullish; 2 represents Neutral.\n\n'
                f'Text: {text}\n\nReturn the final numeric label.'
            )
            rows.append(make_row('tfns', f'valid-{index}', 'valid', query, normalize(record['label']), record['label']))
    return rows


def finance_instruct_rows(
    path: Path,
    seed: int,
    subset_size: int = SUBSET_SIZE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prepare a deduplicated deterministic holdout from Finance_instruct_SFT.json."""
    records = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(records, list):
        raise ValueError(f'Finance-Instruct source must be a JSON array: {path}')

    prepared = []
    invalid_rows = 0
    for index, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != {'instruction', 'input', 'output'}:
            raise ValueError(f'Unexpected Finance-Instruct schema at row {index}')
        instruction = normalize(record['instruction'])
        input_text = normalize(record['input'])
        output = normalize(record['output'])
        reference, extraction = extract_reference_answer(output)
        if not instruction or not output or not reference:
            invalid_rows += 1
            continue
        query = instruction
        if input_text:
            query += f'\n\nInput:\n{input_text}'
        prompt_sha256 = stable_hash(query)
        prepared.append(
            {
                'index': index,
                'query': query,
                'reference': reference,
                'extraction': extraction,
                'prompt_sha256': prompt_sha256,
            }
        )

    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in prepared:
        by_prompt[item['prompt_sha256']].append(item)

    conflicting_prompts = {
        prompt_sha256
        for prompt_sha256, items in by_prompt.items()
        if len({item['reference'] for item in items}) > 1
    }
    conflicting_rows = sum(len(by_prompt[prompt_sha256]) for prompt_sha256 in conflicting_prompts)
    clean_unique = [items[0] for prompt_sha256, items in by_prompt.items() if prompt_sha256 not in conflicting_prompts]
    duplicate_rows = len(prepared) - conflicting_rows - len(clean_unique)

    clean_unique.sort(key=lambda item: stable_hash(f'{seed}|holdout|{item["prompt_sha256"]}'))
    holdout_size = round(len(clean_unique) * FINANCE_INSTRUCT_HOLDOUT_FRACTION)
    if holdout_size < subset_size:
        raise ValueError(
            f'Finance-Instruct 10% clean holdout has {holdout_size} rows, fewer than requested {subset_size}'
        )
    holdout = clean_unique[:holdout_size]
    holdout.sort(key=lambda item: stable_hash(f'{seed}|eval|{item["prompt_sha256"]}'))
    selected = holdout[:subset_size]
    selected.sort(key=lambda item: stable_hash(f'{seed}|order|{item["prompt_sha256"]}'))

    rows = [
        make_row(
            'finance_instruct_500k',
            f'sft-{item["index"]}',
            'sft_deduplicated_10pct_holdout',
            item['query'],
            item['reference'],
            item['extraction'],
        )
        for item in selected
    ]
    details = {
        'source_file': path.name,
        'source_sha256': file_sha256(path),
        'source_rows': len(records),
        'invalid_rows_excluded': invalid_rows,
        'unique_prompt_groups': len(by_prompt),
        'conflicting_prompt_groups_excluded': len(conflicting_prompts),
        'conflicting_rows_excluded': conflicting_rows,
        'same_answer_duplicate_rows_deduplicated': duplicate_rows,
        'clean_unique_rows': len(clean_unique),
        'holdout_rows': len(holdout),
        'holdout_fraction_of_clean_unique': len(holdout) / len(clean_unique),
        'evaluation_rows': len(rows),
        'reference_extraction': 'last boxed value in final answer block, otherwise final answer block',
        'selection': 'seeded SHA-256 ranking without replacement',
    }
    return rows, details


def make_row(
    benchmark: str,
    native_id: str,
    source_split: str,
    query: str,
    response: Any,
    stratum: str,
) -> dict[str, Any]:
    clean_query = normalize(query)
    return {
        'id': f'{benchmark}-{stable_id(native_id)}',
        'native_id': native_id,
        'benchmark': benchmark,
        'source_split': source_split,
        'stratum': stratum,
        'query': clean_query,
        'response': normalize(response),
        'prompt_sha256': stable_hash(clean_query),
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--finance-instruct-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ant_rows, ant_conflict_rows = drop_conflicting_prompt_rows(ant_finance_rows(args.data_root))
    datasets = {
        'finqa': random_sample(finqa_rows(args.data_root), SUBSET_SIZE, args.seed),
        'convfinqa': random_sample(convfinqa_rows(args.data_root), SUBSET_SIZE, args.seed),
        'ant_finance': random_sample(ant_rows, SUBSET_SIZE, args.seed),
        'tfns': random_sample(tfns_rows(args.data_root), SUBSET_SIZE, args.seed),
    }
    finance_rows, finance_details = finance_instruct_rows(args.finance_instruct_path, args.seed)
    datasets['finance_instruct_500k'] = finance_rows

    manifest: dict[str, Any] = {
        'protocol': 'Fin-R1 JASA Section 5.1 / technical report Section 2.4',
        'seed': args.seed,
        'sample_cap_per_dataset': SUBSET_SIZE,
        'paper_disclosure_gap': (
            'The paper does not disclose exact sample IDs or a stratified split for the requested '
            'Finance_instruct_SFT.json. This implementation fixes seed 42, removes conflicting and duplicate '
            'prompts, creates a deterministic 10% holdout, and selects up to 1,000 examples from that holdout. '
            'Training must use Finance_instruct_SFT_train.json (and Ant_Finance_SFT_train.json / TFNS_SFT_train.json) '
            'produced by code-revision/scripts/build_decontaminated_sft.py so the evaluation holdout/overlaps are '
            'excluded from SFT, matching the paper\'s 10% test-subset intent.'
        ),
        'finance_instruct_holdout': finance_details,
        'data_quality': {
            'ant_finance_conflicting_prompt_rows_excluded': ant_conflict_rows,
        },
        'subsets': {},
    }
    for name, rows in datasets.items():
        path = args.output_dir / f'{name}_test.jsonl'
        write_jsonl(path, rows)
        manifest['subsets'][name] = {
            'rows': len(rows),
            'file': path.name,
            'sha256': file_sha256(path),
            'source_splits': dict(Counter(row['source_split'] for row in rows)),
            'unique_prompts': len({row['prompt_sha256'] for row in rows}),
        }

    manifest_path = args.output_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
