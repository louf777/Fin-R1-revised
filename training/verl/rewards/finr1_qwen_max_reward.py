"""Fin-R1 format + Qwen2.5-Max accuracy reward for verl GRPO.

Paper §4.2: R = R_format + R_accuracy, with accuracy judged by Qwen2.5-Max.
On DashScope OpenAI-compatible API the model id is ``qwen-max``.

The async ``compute_score`` signature is consumed by verl's ``naive`` RewardManager.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import sqlite3
import time
from pathlib import Path
from typing import Any


STRICT_FORMAT = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>\s*$",
    flags=re.DOTALL,
)

ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL)

# DashScope OpenAI-compatible id for Qwen2.5-Max (paper accuracy judge).
DEFAULT_JUDGE_MODEL = "qwen-max"
DEFAULT_JUDGE_API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"

JUDGE_SYSTEM_PROMPT = """Apply the user's scoring rules. For machine-readable transport,
return only one JSON object with exactly one field named \"decision\" whose integer value is
1 for consistent or 0 for inconsistent. Do not output analysis, Markdown, or extra fields.
This instruction changes only the serialization of the final judgment, not the scoring rules."""

JUDGE_PROMPT = """You are a scoring assistant for financial questions. I will provide you with a
<ground truth> and a <model answer>. Please determine whether the <model answer> has the
same meaning as the <ground truth> according to the following rules. If they are
consistent, output 1, otherwise output 0.

<ground truth>
{ground_truth}
</ground truth>

<model answer>
{model_answer}
</model answer>

### Rules:
1. If the <ground truth> is a numerical value, and the format of the <model answer> is
different from that of the <ground truth>, but the numerical values are the same, then
it is considered that the meanings are consistent. For example, if the <ground truth>
is 0.98 and the <model answer> is 98%, it is considered that the meanings are
consistent, return 1.
2. If the <ground truth> is a numerical value, and the final result of the <model answer>
is consistent with the <ground truth> after rounding, then it is considered that the
meanings are consistent. For example, if the <ground truth> is 2 and the <model answer>
is 1.98, it is considered that the meanings are consistent, return 1.
### Output Format:
Make the judgment according to the above rules, and finally put the judgment result 1 or 0
in boxed{{}}, for example, boxed{{1}} or boxed{{0}}"""

_SEMAPHORE: asyncio.Semaphore | None = None


def _format_parts(solution: str) -> tuple[float, str | None]:
    match = STRICT_FORMAT.fullmatch(solution)
    format_ok = bool(
        match
        and match.group("think").strip()
        and match.group("answer").strip()
        and solution.count("<think>") == 1
        and solution.count("</think>") == 1
        and solution.count("<answer>") == 1
        and solution.count("</answer>") == 1
    )
    answer_matches = ANSWER_BLOCK.findall(solution)
    answer = (
        answer_matches[0].strip()
        if len(answer_matches) == 1 and answer_matches[0].strip()
        else None
    )
    return float(format_ok), answer


def _parse_judgment(content: str) -> int:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict) and "decision" in parsed:
        decision = parsed["decision"]
        if decision in (0, 1) and not isinstance(decision, bool):
            return int(decision)
        if decision in ("0", "1"):
            return int(decision)

    matches = re.findall(
        r"\\?boxed\s*\{\s*([01])\s*\}",
        content,
        flags=re.IGNORECASE,
    )
    if not matches and content.strip() in {"0", "1"}:
        matches = [content.strip()]
    if not matches:
        raise ValueError(
            f"Qwen2.5-Max judge returned no parseable binary decision: {content!r}"
        )
    return int(matches[-1])


_CACHE_INITIALIZED = False


def _cache_path() -> Path:
    value = os.getenv(
        "QWEN_JUDGE_CACHE",
        "./outputs/qwen_max_judge_cache.sqlite3",
    )
    path = Path(value).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _cache_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_cache_path(), timeout=30, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def _ensure_cache_schema(conn: sqlite3.Connection) -> None:
    global _CACHE_INITIALIZED
    if _CACHE_INITIALIZED:
        return
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS judgments (
            cache_key TEXT PRIMARY KEY,
            decision INTEGER NOT NULL,
            request_model TEXT,
            response_model TEXT,
            response_id TEXT,
            raw_content TEXT,
            created_at REAL NOT NULL
        )
        """
    )
    _CACHE_INITIALIZED = True


def _cache_get(cache_key: str) -> int | None:
    conn: sqlite3.Connection | None = None
    try:
        conn = _cache_connect()
        _ensure_cache_schema(conn)
        row = conn.execute(
            "SELECT decision FROM judgments WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        return None if row is None else int(row[0])
    finally:
        if conn is not None:
            conn.close()


def _cache_put(
    cache_key: str,
    decision: int,
    request_model: str,
    response_model: str,
    response_id: str,
    raw_content: str,
) -> None:
    conn: sqlite3.Connection | None = None
    try:
        conn = _cache_connect()
        _ensure_cache_schema(conn)
        conn.execute(
            """
            INSERT OR REPLACE INTO judgments (
                cache_key, decision, request_model, response_model,
                response_id, raw_content, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                int(decision),
                request_model,
                response_model,
                response_id,
                raw_content,
                time.time(),
            ),
        )
    finally:
        if conn is not None:
            conn.close()


def _judge_api_key() -> str:
    for env_name in ("DASHSCOPE_API_KEY", "JUDGE_API_KEY"):
        value = os.getenv(env_name)
        if value is not None and value.strip() != "":
            return value.strip()

    key_file = os.getenv("DASHSCOPE_API_KEY_FILE") or os.getenv("JUDGE_API_KEY_FILE")
    if key_file:
        path = Path(key_file).expanduser()
        if path.is_file():
            lines = path.read_text(encoding="utf-8").splitlines()
            if lines and lines[0].strip():
                return lines[0].strip()

    raise RuntimeError(
        "DASHSCOPE_API_KEY (or JUDGE_API_KEY / *_FILE) is required for "
        "paper-aligned Qwen2.5-Max accuracy reward"
    )


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


async def _judge_answer(
    ground_truth: str,
    model_answer: str,
) -> tuple[int, bool]:
    api_key = _judge_api_key()
    model = os.getenv("QWEN_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    base_url = os.getenv("QWEN_API_BASE", DEFAULT_JUDGE_API_BASE).rstrip("/")

    prompt = JUDGE_PROMPT.format(
        ground_truth=ground_truth,
        model_answer=model_answer,
    )

    # Paper rules unchanged; JSON mode is transport-only for DashScope Max.
    use_json_mode = _env_flag("QWEN_JUDGE_JSON_MODE", default=True)
    cache_prefix = "judge-v4-qwen-max-json" if use_json_mode else "judge-v4-qwen-max"
    cache_key = hashlib.sha256(
        f"{cache_prefix}\0{model}\0{prompt}".encode("utf-8")
    ).hexdigest()

    cached = await asyncio.to_thread(_cache_get, cache_key)
    if cached is not None:
        return cached, True

    global _SEMAPHORE
    if _SEMAPHORE is None:
        _SEMAPHORE = asyncio.Semaphore(
            int(os.getenv("QWEN_JUDGE_MAX_CONCURRENCY", "8"))
        )

    timeout_seconds = float(os.getenv("QWEN_JUDGE_TIMEOUT", "60"))
    max_retries = int(os.getenv("QWEN_JUDGE_MAX_RETRIES", "5"))
    max_tokens = int(os.getenv("QWEN_JUDGE_MAX_TOKENS", "256"))

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        # DashScope Qwen-Max: disable thinking for stable short judgments.
        "enable_thinking": False,
    }
    if use_json_mode:
        payload["response_format"] = {"type": "json_object"}

    import aiohttp

    last_error: Exception | None = None

    async with _SEMAPHORE:
        for attempt in range(max_retries):
            try:
                timeout = aiohttp.ClientTimeout(total=timeout_seconds)
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                }

                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(
                        f"{base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    ) as response:
                        body = await response.text()

                        if response.status == 429 or response.status >= 500:
                            raise RuntimeError(
                                f"retryable HTTP {response.status}: {body[:500]}"
                            )
                        if response.status >= 400:
                            raise RuntimeError(
                                f"non-retryable HTTP {response.status}: {body[:500]}"
                            )

                        data = json.loads(body)
                        content = data["choices"][0]["message"]["content"]

                        try:
                            decision = _parse_judgment(content)
                        except ValueError as exc:
                            finish_reason = data["choices"][0].get("finish_reason", "")
                            raise ValueError(
                                f"{exc}; finish_reason={finish_reason!r}, "
                                f"max_tokens={max_tokens}"
                            ) from exc

                        await asyncio.to_thread(
                            _cache_put,
                            cache_key,
                            decision,
                            model,
                            str(data.get("model", "")),
                            str(data.get("id", data.get("request_id", ""))),
                            content,
                        )
                        return decision, False

            except Exception as exc:
                last_error = exc
                if "non-retryable" in str(exc) or attempt + 1 >= max_retries:
                    break
                await asyncio.sleep(min(16.0, 2.0**attempt) + random.random() * 0.25)

    raise RuntimeError(
        f"Qwen2.5-Max judge failed after {max_retries} attempts "
        f"(endpoint={base_url}, model={model})"
    ) from last_error


async def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> dict[str, float]:
    """Return Fin-R1's R_format + R_accuracy, each in {0, 1}."""

    del data_source, extra_info

    format_reward, answer = _format_parts(str(solution_str))

    if answer is None:
        accuracy_reward, cache_hit = 0, False
    else:
        accuracy_reward, cache_hit = await _judge_answer(str(ground_truth), answer)

    total = format_reward + float(accuracy_reward)

    return {
        "score": total,
        "format_reward": format_reward,
        "accuracy_reward": float(accuracy_reward),
        "answer_extracted": float(answer is not None),
        "judge_cache_hit": float(cache_hit),
    }


__all__ = [
    "JUDGE_PROMPT",
    "JUDGE_SYSTEM_PROMPT",
    "compute_score",
]
