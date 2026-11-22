"""Latency, memory and quality metrics."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile; q in [0, 100]."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (q / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize_latency(samples: Iterable[float]) -> dict:
    values = [float(s) for s in samples]
    return {
        "mean_ms": round(mean(values), 2),
        "p50_ms": round(percentile(values, 50), 2),
        "p95_ms": round(percentile(values, 95), 2),
        "min_ms": round(min(values), 2),
        "max_ms": round(max(values), 2),
        "runs": len(values),
    }


def agreement_rate(reference: Sequence[int], candidate: Sequence[int]) -> float:
    """Token-level agreement between a reference and a candidate generation."""
    if not reference:
        return 1.0
    n = min(len(reference), len(candidate))
    matches = sum(1 for i in range(n) if reference[i] == candidate[i])
    return matches / len(reference)
