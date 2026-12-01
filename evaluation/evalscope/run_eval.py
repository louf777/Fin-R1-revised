#!/usr/bin/env python3
"""Run the Fin-R1 paper evaluation against OpenAI-compatible model and judge APIs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from evalscope import TaskConfig, run_task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--model', default=os.getenv('FINR1_MODEL', 'fin-r1-7b'))
    parser.add_argument('--api-url', default=os.getenv('FINR1_API_URL', 'http://127.0.0.1:8801/v1'))
    parser.add_argument('--api-key', default=os.getenv('FINR1_API_KEY', 'EMPTY'))
    parser.add_argument(
        '--judge-model',
        default=os.getenv('FINR1_JUDGE_MODEL', 'Qwen2.5-72B-Instruct'),
        help='Comma-separated OpenAI-compatible judge model IDs (default: Qwen2.5-72B-Instruct)',
    )
    parser.add_argument(
        '--judge-api-url',
        default=os.getenv('FINR1_JUDGE_API_URL'),
        help='OpenAI-compatible judge base URL, including /v1',
    )
    parser.add_argument(
        '--judge-api-key',
        default=os.getenv('FINR1_JUDGE_API_KEY') or os.getenv('DASHSCOPE_API_KEY'),
        help='Judge API key; defaults to FINR1_JUDGE_API_KEY, then DASHSCOPE_API_KEY',
    )
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/finr1_paper_eval'))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--eval-batch-size', type=int, default=16)
    parser.add_argument(
        '--judge-max-tokens',
        type=int,
        default=512,
        help='Judge completion budget. Keep well below vLLM max_model_len so the prompt fits.',
    )
    parser.add_argument(
        '--judge-repeats',
        type=int,
        default=int(os.getenv('FINR1_JUDGE_REPEATS', '3')),
        help='Independent verdict calls per judge and sample (default: 3)',
    )
    parser.add_argument(
        '--judge-aggregation',
        choices=['mean', 'median', 'majority_vote'],
        default='majority_vote',
        help='Aggregate repeated and cross-judge verdicts (default: majority_vote)',
    )
    parser.add_argument(
        '--judge-min-valid-judges',
        type=int,
        help='Required valid judge models per sample; defaults to all configured judges',
    )
    parser.add_argument(
        '--judge-disable-thinking',
        action='store_true',
        help='Send enable_thinking=false to OpenAI-compatible judges such as Qwen-Plus',
    )
    parser.add_argument(
        '--judge-json-mode',
        action='store_true',
        help='Request JSON Object mode from judges that support response_format',
    )
    args = parser.parse_args()

    if not args.judge_api_url:
        parser.error('--judge-api-url or FINR1_JUDGE_API_URL is required')
    if not args.judge_api_key:
        parser.error('--judge-api-key or FINR1_JUDGE_API_KEY is required')
    if args.judge_repeats < 1:
        parser.error('--judge-repeats must be at least 1')

    judge_model_ids = [model_id.strip() for model_id in args.judge_model.split(',') if model_id.strip()]
    if not judge_model_ids:
        parser.error('--judge-model must contain at least one model ID')
    if len(judge_model_ids) != len(set(judge_model_ids)):
        parser.error('duplicate --judge-model IDs are not allowed; use --judge-repeats for repeated calls')
    min_valid_judges = len(judge_model_ids) if args.judge_min_valid_judges is None else args.judge_min_valid_judges
    if min_valid_judges < 1 or min_valid_judges > len(judge_model_ids):
        parser.error('--judge-min-valid-judges must be between 1 and the configured judge model count')

    judge_generation_config = {
        'temperature': 0.0,
        'max_tokens': args.judge_max_tokens,
        'retries': 3,
    }
    judge_extra_body = {}
    if args.judge_disable_thinking:
        judge_extra_body['enable_thinking'] = False
    if args.judge_json_mode:
        judge_extra_body['response_format'] = {'type': 'json_object'}
    if judge_extra_body:
        judge_generation_config['extra_body'] = judge_extra_body

    judge_models = [
        {
            'model_id': model_id,
            'api_url': args.judge_api_url,
            'api_key': args.judge_api_key,
            'generation_config': judge_generation_config,
        }
        for model_id in judge_model_ids
    ]

    task_cfg = TaskConfig(
        model=args.model,
        api_url=args.api_url,
        api_key=args.api_key,
        eval_type='openai_api',
        datasets=['finr1_paper_eval'],
        dataset_args={
            'finr1_paper_eval': {
                'local_path': str(args.data_dir.resolve()),
                'subset_list': ['finqa', 'convfinqa', 'ant_finance', 'tfns', 'finance_instruct_500k'],
            }
        },
        limit=args.limit,
        eval_batch_size=args.eval_batch_size,
        generation_config={
            'temperature': 0.6,
            'max_tokens': 4096,
            'seed': 42,
        },
        judge={
            'strategy': 'llm',
            'models': judge_models,
            'repeats': args.judge_repeats,
            'aggregation': args.judge_aggregation,
            'min_valid_judges': min_valid_judges,
        },
        work_dir=str(args.output_dir.resolve()),
    )
    run_task(task_cfg=task_cfg)


if __name__ == '__main__':
    main()
