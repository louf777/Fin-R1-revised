#!/usr/bin/env python3
"""Call DashScope Qwen2.5-Max once to verify credentials, parsing and caching."""

from __future__ import annotations

import asyncio
import json

from rewards.finr1_qwen_max_reward import compute_score


async def main() -> None:
    result = await compute_score(
        data_source="finr1/smoke",
        solution_str="<think>0.98 equals 98 percent.</think><answer>98%</answer>",
        ground_truth="0.98",
        extra_info={"uid": "judge-smoke"},
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["score"] != 2.0:
        raise SystemExit(
            "Unexpected Qwen2.5-Max judgment; expected total reward 2.0"
        )


if __name__ == "__main__":
    asyncio.run(main())
