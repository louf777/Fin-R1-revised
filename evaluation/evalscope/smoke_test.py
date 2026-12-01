#!/usr/bin/env python3
"""Run an offline end-to-end smoke test for the Fin-R1 paper evaluation adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import evalscope.benchmarks  # noqa: F401
from evalscope import TaskConfig, run_task
from evalscope.api.registry import BENCHMARK_REGISTRY
from evalscope.models.mockllm import MockLLM

SUBSETS = ['finqa', 'convfinqa', 'ant_finance', 'tfns', 'finance_instruct_500k']
DETERMINISTIC_SUBSETS = {'ant_finance', 'tfns'}
EXPECTED_EVALUATION_VERSION = 'v1.4'


def validate_runtime() -> None:
    """Ensure the smoke test imports the bundled adapter rather than a stale installation."""
    metadata = BENCHMARK_REGISTRY.get('finr1_paper_eval')
    version = None if metadata is None else metadata.evaluation_version
    if version != EXPECTED_EVALUATION_VERSION:
        raise AssertionError(f'Expected finr1_paper_eval {EXPECTED_EVALUATION_VERSION}, loaded {version}')


def validate_prepared_data(data_dir: Path) -> None:
    """Check prepared subset integrity and ConvFinQA history answers."""
    manifest_path = data_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Missing data manifest: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    finance_details = manifest.get('finance_instruct_holdout') or {}
    if finance_details.get('source_file') != 'Finance_instruct_SFT.json':
        raise AssertionError('Finance-Instruct data was not prepared from Finance_instruct_SFT.json')
    if finance_details.get('evaluation_rows') != 1000:
        raise AssertionError(f'Unexpected Finance-Instruct sample count: {finance_details.get("evaluation_rows")}')

    for subset in SUBSETS:
        path = data_dir / f'{subset}_test.jsonl'
        if not path.is_file():
            raise FileNotFoundError(f'Missing prepared subset: {path}')
        subset_manifest = manifest['subsets'][subset]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != subset_manifest['sha256']:
            raise AssertionError(f'{subset} SHA-256 mismatch: {digest}')

        rows = [json.loads(line) for line in path.open(encoding='utf-8')]
        if len(rows) != subset_manifest['rows']:
            raise AssertionError(f'{subset} row count mismatch: {len(rows)}')
        ids = [row.get('id') for row in rows]
        if len(set(ids)) != len(ids):
            raise AssertionError(f'{subset} contains duplicate IDs')
        if any(
            row.get('query') is None
            or not str(row['query']).strip()
            or row.get('response') is None
            or not str(row['response']).strip()
            for row in rows
        ):
            raise AssertionError(f'{subset} contains an empty query or response')
        if subset == 'finance_instruct_500k':
            prompt_hashes = [row['prompt_sha256'] for row in rows]
            if len(set(prompt_hashes)) != len(prompt_hashes):
                raise AssertionError('Finance-Instruct contains duplicate prompts')
            if any(re.search(r'</?(?:think|answer)>', row['response'], flags=re.IGNORECASE) for row in rows):
                raise AssertionError('Finance-Instruct reference contains reasoning or answer tags')

    convfinqa_path = data_dir / 'convfinqa_test.jsonl'
    for line_number, line in enumerate(convfinqa_path.open(encoding='utf-8'), start=1):
        row = json.loads(line)
        if re.search(r'(?m)^Answer:\s*A\d+\s*$', row['query']):
            raise AssertionError(f'ConvFinQA symbolic history answer at line {line_number}')


def validate_outputs(output_dir: Path) -> None:
    """Verify judge routing, repeat counts, and report coverage from the smoke run."""
    review_dir = output_dir / 'reviews' / 'finr1-smoke-model'
    for subset in SUBSETS:
        path = review_dir / f'finr1_paper_eval_{subset}.jsonl'
        row = json.loads(next(path.open(encoding='utf-8')))
        score = row['sample_score']['score']
        metadata = score.get('metadata') or {}
        summary = score.get('judge_summary')
        attempts = metadata.get('judge_attempts', [])
        if subset in DETERMINISTIC_SUBSETS:
            if metadata.get('judge_skipped') is not True or attempts:
                raise AssertionError(f'{subset} did not use deterministic judge skipping')
        elif len(attempts) != 3 or not summary or summary['valid_observations'] != 3:
            raise AssertionError(f'{subset} did not produce three valid judge observations')

    report_path = output_dir / 'reports' / 'finr1-smoke-model' / 'finr1_paper_eval.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report['num'] != len(SUBSETS):
        raise AssertionError(f'Expected {len(SUBSETS)} scored samples, got {report["num"]}')
    summary = report['judge_summary']
    if summary['scored'] != 3 or summary['valid_observations'] != 9:
        raise AssertionError(f'Unexpected judge summary: {summary}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else Path(tempfile.mkdtemp(prefix='finr1-paper-eval-smoke-')).resolve()
    )
    validate_runtime()
    validate_prepared_data(data_dir)

    task_cfg = TaskConfig(
        model='finr1-smoke-model',
        eval_type='mock_llm',
        datasets=['finr1_paper_eval'],
        dataset_args={'finr1_paper_eval': {'local_path': str(data_dir), 'subset_list': SUBSETS}},
        limit=1,
        eval_batch_size=1,
        no_timestamp=True,
        work_dir=str(output_dir),
        judge={
            'strategy': 'llm',
            'models': {'model_id': 'mock-judge', 'eval_type': 'mock_llm'},
            'repeats': 3,
            'aggregation': 'majority_vote',
            'min_valid_judges': 1,
        },
    )
    with patch.object(MockLLM, 'default_output', '{"score":"1"}'):
        run_task(task_cfg)

    validate_outputs(output_dir)
    print(f'Fin-R1 smoke test passed. Artifacts: {output_dir}')


if __name__ == '__main__':
    main()
