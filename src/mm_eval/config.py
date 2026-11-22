"""Configuration objects for multimodal LLM inference evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

# Memory (GB) needed to hold one parameter for each bit width.
BYTES_PER_PARAM = {32: 4.0, 16: 2.0, 8: 1.0, 4: 0.5}


@dataclass(frozen=True)
class DecodingConfig:
    name: str
    strategy: str = "greedy"  # greedy | temperature | top_k | top_p
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 24

    def __post_init__(self) -> None:
        if self.strategy not in {"greedy", "temperature", "top_k", "top_p"}:
            raise ValueError(f"unknown decoding strategy: {self.strategy}")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.strategy == "top_k" and self.top_k <= 0:
            raise ValueError("top_k must be positive for top_k sampling")
        if self.strategy == "top_p" and not (0 < self.top_p <= 1):
            raise ValueError("top_p must be in (0, 1]")


@dataclass(frozen=True)
class QuantConfig:
    name: str
    bits: int = 16  # 32 / 16 = unquantized weights, 8 / 4 = symmetric quantization
    group_size: int = 0  # 0 = per-tensor (synthetic backend uses per-vector scale)

    def __post_init__(self) -> None:
        if self.bits not in BYTES_PER_PARAM:
            raise ValueError(f"unsupported bit width: {self.bits}")

    @property
    def quantized(self) -> bool:
        return self.bits < 16


@dataclass(frozen=True)
class BenchmarkConfig:
    model_params_b: float = 7.0
    sequence_len: int = 128
    warmup_runs: int = 2
    timed_runs: int = 5
    seed: int = 0
    extra: dict = field(default_factory=dict)

    def memory_gb(self, quant: QuantConfig) -> float:
        return self.model_params_b * BYTES_PER_PARAM[quant.bits]
