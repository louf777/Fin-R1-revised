# Copyright (c) Alibaba, Inc. and its affiliates.

import re
from typing import Any, Dict, Literal, Union

from pydantic import BaseModel

from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
from evalscope.api.dataset import Sample
from evalscope.api.judge import JudgeContext, JudgeDefinition
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark
from evalscope.constants import ScoringPolicy, Tags

SUBSETS = ['finqa', 'convfinqa', 'ant_finance', 'tfns', 'finance_instruct_500k']
DETERMINISTIC_LABELS = {
    'ant_finance': frozenset([*'ABCDEFGHIJ', '是', '否']),
    'tfns': frozenset('012'),
}
LABEL_ALIASES = {'BEARISH': '0', 'BULLISH': '1', 'NEUTRAL': '2'}
LABEL_TOKEN_PATTERN = r'[A-Ja-j012是否]|bearish|bullish|neutral'

SYSTEM_PROMPT = (
    'You are a helpful AI Assistant that provides well-reasoned and detailed responses. '
    'You first think about the reasoning process as an internal monologue and then provide '
    'the user with the answer. Respond in the following format:\n'
    '<think>\n...\n</think>\n<answer>\n...\n</answer>'
)

ANSWER_JUDGE_PROMPT = """You are a scoring assistant for financial questions. I will provide you with a
<ground truth> and a <model answer>. Please determine whether the <model answer> has the
same meaning as the <ground truth> according to the following rules. If they are
consistent, assign 1; otherwise assign 0.

<ground truth>
{truth}
</ground truth>

<model answer>
{answer}
</model answer>

### Rules:
1. If the <ground truth> is a numerical value and the format of the <model answer> is
different from that of the <ground truth>, but the numerical values are the same, the
meanings are consistent. For example, 0.98 and 98% are consistent.
2. If the <ground truth> is a numerical value and the final result of the <model answer>
is consistent with the <ground truth> after rounding, the meanings are consistent. For
example, if the <ground truth> is 2 and the <model answer> is 1.98, they are consistent."""


def _extract_last_boxed(text: str) -> str | None:
    r"""Return the last complete ``\boxed{...}`` payload, including nested LaTeX braces."""
    payloads = []
    for match in re.finditer(r'\\boxed\s*\{', text):
        start = match.end() - 1
        depth = 0
        for index in range(start, len(text)):
            char = text[index]
            if char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    payloads.append(text[start + 1 : index].strip())
                    break
    return payloads[-1] if payloads else None


def _extract_deterministic_label(text: str, allowed: frozenset[str], question: str = '') -> str | None:
    """Extract only an explicit final, exact, or leading label from a classification answer."""

    def normalize_label(value: str) -> str:
        normalized_value = value.upper()
        return LABEL_ALIASES.get(normalized_value, normalized_value)

    normalized = text.strip()
    exact = re.fullmatch(
        rf'\s*(?:\*\*)?({LABEL_TOKEN_PATTERN})(?:\*\*)?(?:\s*\([012]\))?\s*[.。、:：)]?\s*',
        normalized,
        flags=re.IGNORECASE,
    )
    if exact:
        label = normalize_label(exact.group(1))
        return label if label in allowed else None

    final_pattern = re.compile(
        rf'(?:final\s+(?:answer|classification|label|sentiment\s+label|numeric\s+label)|answer|最终答案|答案|选择|分类)'
        rf'\s*[:：]?\s*(?:\*\*)?\s*(?:is\s*)?(?:\*\*)?\s*({LABEL_TOKEN_PATTERN})(?:\*\*)?',
        flags=re.IGNORECASE,
    )
    final_labels = [normalize_label(match.group(1)) for match in final_pattern.finditer(normalized)]
    if final_labels and final_labels[-1] in allowed:
        return final_labels[-1]

    leading = re.match(
        rf'^\s*(?:\*\*)?({LABEL_TOKEN_PATTERN})(?:\*\*)?(?=$|[\s.。、:：)\]])',
        normalized,
        flags=re.IGNORECASE,
    )
    if leading:
        label = normalize_label(leading.group(1))
        return label if label in allowed else None

    choices = {
        match.group(1).upper(): match.group(2).strip()
        for match in re.finditer(r'(?m)^([A-J])\.\s*(.+?)\s*$', question)
        if match.group(1).upper() in allowed
    }
    matching_choices = [
        label for label, choice in choices.items() if normalized == choice or normalized.startswith(f'{choice}\n')
    ]
    return matching_choices[0] if len(matching_choices) == 1 else None


class AnswerVerdict(BaseModel):
    score: Union[Literal[0, 1], Literal['0', '1']]


@register_benchmark(
    BenchmarkMeta(
        name='finr1_paper_eval',
        pretty_name='Fin-R1 Paper Evaluation',
        dataset_id='finr1_paper_eval_data',
        tags=[Tags.CUSTOM, Tags.REASONING, Tags.QA],
        description="""
## Overview

Fin-R1 Paper Evaluation reproduces the five-dataset evaluation protocol reported in the Fin-R1 technical report and JASA manuscript: FinQA, ConvFinQA, Ant-Finance, TFNS, and Finance-Instruct-500k.

## Task Description

- **Task Type**: Financial question answering, numerical reasoning, classification, and instruction following
- **Input**: Dataset-specific financial questions with their required context, tables, choices, or system instruction
- **Output**: A reasoned response in Fin-R1's `<think>...</think><answer>...</answer>` format
- **Domain**: Finance

## Key Features

- Uses at most 1,000 deterministically sampled examples per dataset, matching the paper's evaluation scale
- Uses a cleaned 10% deterministic holdout from the requested Finance_instruct_SFT.json before selecting 1,000 examples
- Removes duplicate prompts and entire prompt groups with conflicting final references from the Finance-Instruct source
- Extracts Finance-Instruct references from the last boxed value in the final answer block without retaining chain-of-thought
- Uses deterministic label scoring for Ant-Finance and TFNS, and answer-equivalence judging for open-ended datasets
- Keeps native IDs, source splits, sampling strata, and prompt hashes in the prepared data manifest

## Evaluation Notes

- Primary metric: answer accuracy on a 0-100 percent reporting scale
- Ant-Finance and TFNS use deterministic label matching; the other subsets use the paper's Figure 10 answer-equivalence prompt
- The recommended judge is Qwen2.5-72B-Instruct with temperature 0
- The paper does not disclose exact Finance-Instruct sample IDs; the preparation script fixes seed 42 and uses seeded SHA-256 ranking after prompt-level cleaning (not stratified sampling)
- Training must use Finance_instruct_SFT_train.json / Ant_Finance_SFT_train.json / TFNS_SFT_train.json so the evaluation holdout and overlaps are excluded; otherwise Finance-Instruct/Ant scores are not held-out
- Invalid judge replies are excluded by EvalScope and reduce the reported `Num`; verify that `Num` equals the prepared sample count before using a score
- Keep judge max_tokens well below the judge server max_model_len (default 512 vs 8192)
""",
        subset_list=SUBSETS,
        metric_list=['accuracy'],
        primary_metric='accuracy',
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template='{question}',
        system_prompt=SYSTEM_PROMPT,
        evaluation_version='v1.4',
    )
)
class FinR1PaperEvalAdapter(DefaultDataAdapter):
    """Score prepared Fin-R1 paper subsets with deterministic labels or answer-equivalence judging."""

    scoring_policy = ScoringPolicy.JUDGE_ONLY

    def load_from_disk(self, **kwargs: Any):
        return super().load_from_disk(use_local_loader=True)

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        """Map a normalized Fin-R1 evaluation record to EvalScope's sample contract."""
        return Sample(
            input=record['query'],
            target=str(record['response']),
            metadata={
                'id': record['id'],
                'native_id': record.get('native_id'),
                'benchmark': record['benchmark'],
                'source_split': record['source_split'],
                'stratum': record.get('stratum', 'default'),
                'prompt_sha256': record.get('prompt_sha256'),
            },
        )

    def extract_answer(self, prediction: str, task_state: Any) -> str:
        """Extract Fin-R1's answer block while retaining robust fallbacks for baseline models."""
        answer_blocks = re.findall(r'<answer>\s*(.*?)\s*</answer>', prediction, flags=re.DOTALL | re.IGNORECASE)
        if answer_blocks:
            answer = answer_blocks[-1].strip()
            return _extract_last_boxed(answer) or answer

        boxed = _extract_last_boxed(prediction)
        if boxed is not None:
            return boxed
        return prediction.strip()

    def judge_definition(self, context: JudgeContext) -> JudgeDefinition:
        """Declare the paper's binary semantic answer-equivalence judgment."""
        benchmark = str((context.task_state.metadata or {}).get('benchmark', ''))
        allowed = DETERMINISTIC_LABELS.get(benchmark)
        if allowed is not None:
            predicted_label = _extract_deterministic_label(
                context.filtered_prediction,
                allowed,
                context.task_state.input_text,
            )
            reference_label = context.reference.strip().upper()
            score = Score(
                value={'accuracy': float(predicted_label == reference_label)},
                extracted_prediction=context.filtered_prediction,
                prediction=context.original_prediction,
                main_score_name='accuracy',
                metadata={
                    'deterministic_label': predicted_label,
                    'reference_label': reference_label,
                },
            )
            reason = 'deterministic_label_match' if predicted_label is not None else 'unparseable_label'
            return JudgeDefinition.skip(score, reason=reason)

        prompt = ANSWER_JUDGE_PROMPT.format(
            truth=context.reference,
            answer=context.filtered_prediction,
        )
        return JudgeDefinition.numeric(
            prompt=prompt,
            schema_model=AnswerVerdict,
            metric_name='accuracy',
            score_field='score',
            main_score_name='accuracy',
        )
