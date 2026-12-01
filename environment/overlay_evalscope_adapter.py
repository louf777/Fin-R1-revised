#!/usr/bin/env python3
"""Copy the Fin-R1 benchmark adapter into the installed EvalScope package."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main() -> None:
    try:
        import evalscope.benchmarks as benchmarks
    except ImportError as exc:
        raise SystemExit(
            "EvalScope is not installed in this interpreter. "
            "Run bash evaluation/evalscope/install.sh first."
        ) from exc

    repo_root = Path(__file__).resolve().parents[1]
    source = repo_root / "evaluation" / "evalscope" / "adapter" / "finr1_paper_eval"
    destination = Path(benchmarks.__file__).resolve().parent / "finr1_paper_eval"
    if not source.is_dir():
        raise SystemExit(f"Adapter source is missing: {source}")
    shutil.copytree(source, destination, dirs_exist_ok=True)
    print(f"Installed finr1_paper_eval adapter into {destination}")


if __name__ == "__main__":
    sys.exit(main())
