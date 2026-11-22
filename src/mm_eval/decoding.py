"""Token selection strategies operating on a logits vector (stdlib only)."""

from __future__ import annotations

import math
import random
from typing import List, Sequence

from .config import DecodingConfig


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [x / temperature for x in logits]
    peak = max(scaled)
    exps = [math.exp(x - peak) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def _top_k_indices(logits: Sequence[float], k: int) -> List[int]:
    k = max(1, min(k, len(logits)))
    return sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:k]


def _nucleus_indices(probs: Sequence[float], top_p: float) -> List[int]:
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
    kept: List[int] = []
    cumulative = 0.0
    for idx in order:
        kept.append(idx)
        cumulative += probs[idx]
        if cumulative >= top_p - 1e-12:
            break
    return kept


def _sample(probs: Sequence[float], indices: Sequence[int], rng: random.Random) -> int:
    weights = [probs[i] for i in indices]
    total = sum(weights)
    if total <= 0:
        return indices[0]
    threshold = rng.random() * total
    acc = 0.0
    for i, w in zip(indices, weights):
        acc += w
        if acc >= threshold:
            return i
    return indices[-1]


def select_token(logits: Sequence[float], cfg: DecodingConfig, rng: random.Random) -> int:
    """Pick the next token id from logits according to the decoding config."""
    if cfg.strategy == "greedy":
        return max(range(len(logits)), key=lambda i: (logits[i], -i))

    if cfg.strategy == "temperature":
        probs = softmax(logits, cfg.temperature)
        return _sample(probs, list(range(len(logits))), rng)

    if cfg.strategy == "top_k":
        keep = _top_k_indices(logits, cfg.top_k)
        sub = [logits[i] for i in keep]
        probs = softmax(sub, cfg.temperature)
        return keep[_sample(probs, list(range(len(keep))), rng)]

    # top_p (nucleus) sampling
    probs = softmax(logits, cfg.temperature)
    keep = _nucleus_indices(probs, cfg.top_p)
    return _sample(probs, keep, rng)
