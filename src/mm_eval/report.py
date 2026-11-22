"""Render benchmark records as Markdown or JSON."""

from __future__ import annotations

import json
from typing import Iterable, Sequence

from .runner import BenchRecord, records_to_dicts


def to_markdown(records: Sequence[BenchRecord], title: str = "Inference benchmark") -> str:
    lines = [
        f"### {title}",
        "",
        "| decoding | quant | memory (GB) | p50 (ms) | p95 (ms) | quality |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        lines.append(
            f"| {r.decoding} | {r.quant} | {r.memory_gb:.2f} | {r.p50_ms:.1f} | "
            f"{r.p95_ms:.1f} | {r.quality:.3f} |"
        )
    return "\n".join(lines)


def to_json(records: Iterable[BenchRecord], indent: int = 2) -> str:
    return json.dumps(records_to_dicts(records), indent=indent, ensure_ascii=False)
