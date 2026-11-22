"""CLI: python -m mm_eval [--json] [--prompts ...]."""

from __future__ import annotations

import argparse
import sys

from .config import BenchmarkConfig
from .report import to_json, to_markdown
from .runner import run_grid

DEFAULT_PROMPTS = [
    "describe the chart in the image and report the peak value",
    "read the table and compare the two columns",
    "what is the error in the diagram and how should it be fixed?",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mm_eval",
        description="Benchmark decoding x quantisation configurations for multimodal LLMs.",
    )
    parser.add_argument("--prompt", action="append", default=None, help="prompt text (repeatable)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a Markdown table")
    parser.add_argument("--params-b", type=float, default=7.0, help="model size in billions of parameters")
    args = parser.parse_args(argv)

    prompts = args.prompt if args.prompt else DEFAULT_PROMPTS
    records = run_grid(prompts, bench=BenchmarkConfig(model_params_b=args.params_b))
    if args.json:
        print(to_json(records))
    else:
        print(to_markdown(records, title=f"Decoding x quantisation ({args.params_b:g}B params)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
