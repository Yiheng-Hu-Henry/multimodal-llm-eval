"""Backends and quantisation simulation.

`SyntheticBackend` produces deterministic logits from a prompt hash and a
simulated cost model, so the whole benchmark harness can run on a CPU without
any model weights. Real checkpoints plug in by implementing the `Backend`
protocol.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Protocol, Sequence

from .config import DecodingConfig, QuantConfig
from .decoding import select_token


class Backend(Protocol):
    vocab_size: int

    def logits(self, prompt: str, step: int) -> list[float]:
        """Logits for the next token given the prompt and decoding step."""

    def latency_ms(self, quant: QuantConfig, tokens: int) -> float:
        """Wall-clock latency for generating `tokens` tokens under `quant`."""


def _stable_seed(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def quantize_vector(values: Sequence[float], bits: int) -> list[float]:
    """Symmetric per-tensor quantisation followed by dequantisation."""
    if bits >= 16:
        return list(values)
    qmax = float(2 ** (bits - 1) - 1)
    peak = max(abs(v) for v in values) or 1.0
    scale = peak / qmax
    return [round(v / scale) * scale for v in values]


@dataclass
class SyntheticBackend:
    """Deterministic logits + a simple analytical latency model.

    `latency_ms` is linear in generated tokens and scales with the bit width of
    the weights: bf16 = 1.00x, int8 = 0.62x, int4 = 0.45x. The factors are
    illustrative numbers for a single-GPU weight-bandwidth bound, not a
    measurement; swap in a real backend to get measured numbers.
    """

    vocab_size: int = 8
    seed: int = 0
    ms_per_token_fp16: float = 42.0

    LATENCY_FACTOR = {32: 1.70, 16: 1.00, 8: 0.62, 4: 0.45}

    def logits(self, prompt: str, step: int) -> list[float]:
        local = random.Random(_stable_seed(f"{self.seed}:{prompt}:{step}"))
        return [round(local.gauss(0.0, 1.0), 6) for _ in range(self.vocab_size)]

    def latency_ms(self, quant: QuantConfig, tokens: int) -> float:
        return self.ms_per_token_fp16 * self.LATENCY_FACTOR[quant.bits] * tokens


def generate(
    backend: Backend,
    prompt: str,
    decoding: DecodingConfig,
    quant: QuantConfig,
    seed: int = 0,
) -> list[int]:
    """Run autoregressive decoding and return the generated token ids."""
    rng = random.Random(seed)
    tokens: list[int] = []
    for step in range(decoding.max_new_tokens):
        raw = backend.logits(prompt, step)
        logits = quantize_vector(raw, quant.bits)
        tokens.append(select_token(logits, decoding, rng))
    return tokens
