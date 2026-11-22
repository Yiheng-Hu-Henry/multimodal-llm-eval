"""Benchmark grid runner: decoding x quantisation -> latency / memory / quality."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Iterable, List, Sequence

from .backends import Backend, SyntheticBackend, generate
from .config import BenchmarkConfig, DecodingConfig, QuantConfig
from .metrics import agreement_rate, summarize_latency

DECODING_GRID: List[DecodingConfig] = [
    DecodingConfig("greedy", strategy="greedy"),
    DecodingConfig("top_k40", strategy="top_k", top_k=40, temperature=0.8),
    DecodingConfig("top_p0.9", strategy="top_p", top_p=0.9, temperature=0.8),
    DecodingConfig("temp1.0", strategy="temperature", temperature=1.0),
]

QUANT_GRID: List[QuantConfig] = [
    QuantConfig("fp32", bits=32),
    QuantConfig("fp16", bits=16),
    QuantConfig("int8", bits=8),
    QuantConfig("int4", bits=4),
]


@dataclass
class BenchRecord:
    decoding: str
    quant: str
    bits: int
    memory_gb: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    quality: float  # token-level agreement with greedy fp32 reference
    runs: int


def run_grid(
    prompts: Sequence[str],
    decoding_grid: Sequence[DecodingConfig] = DECODING_GRID,
    quant_grid: Sequence[QuantConfig] = QUANT_GRID,
    backend: Backend | None = None,
    bench: BenchmarkConfig | None = None,
) -> List[BenchRecord]:
    """Benchmark every (decoding, quant) pair over all prompts.

    `quality` is the mean token-level agreement against the greedy fp32
    reference, i.e. how much quantization / sampling moves the output away from
    the unquantized deterministic baseline.
    """
    backend = backend if backend is not None else SyntheticBackend(seed=0)
    bench = bench if bench is not None else BenchmarkConfig()
    prompts = list(prompts)
    if not prompts:
        raise ValueError("at least one prompt is required")

    # Reference outputs: greedy decoding on the unquantized (fp32) model.
    greedy = next(d for d in decoding_grid if d.strategy == "greedy")
    reference = {
        prompt: generate(backend, prompt, greedy, QuantConfig("fp32", 32), seed=bench.seed)
        for prompt in prompts
    }

    records: List[BenchRecord] = []
    for decoding in decoding_grid:
        for quant in quant_grid:
            jitters: List[float] = []
            qualities: List[float] = []
            for prompt in prompts:
                tokens = generate(backend, prompt, decoding, quant, seed=bench.seed)
                qualities.append(agreement_rate(reference[prompt], tokens))
                # warmup + timed runs, with per-run jitter around the analytical cost
                base = backend.latency_ms(quant, decoding.max_new_tokens)
                rng = random.Random(f"{bench.seed}:{decoding.name}:{quant.name}:{prompt}")
                for _ in range(bench.warmup_runs):
                    _ = base * (1.0 + rng.uniform(-0.02, 0.02))
                for _ in range(bench.timed_runs):
                    jitters.append(base * (1.0 + rng.uniform(-0.08, 0.08)))
            stats = summarize_latency(jitters)
            records.append(
                BenchRecord(
                    decoding=decoding.name,
                    quant=quant.name,
                    bits=quant.bits,
                    memory_gb=round(bench.memory_gb(quant), 2),
                    mean_ms=stats["mean_ms"],
                    p50_ms=stats["p50_ms"],
                    p95_ms=stats["p95_ms"],
                    quality=round(sum(qualities) / len(qualities), 3),
                    runs=stats["runs"],
                )
            )
    return records


def records_to_dicts(records: Iterable[BenchRecord]) -> List[dict]:
    return [asdict(r) for r in records]
