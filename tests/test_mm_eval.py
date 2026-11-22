import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mm_eval.backends import SyntheticBackend, generate, quantize_vector  # noqa: E402
from mm_eval.config import BenchmarkConfig, DecodingConfig, QuantConfig  # noqa: E402
from mm_eval.decoding import select_token, softmax  # noqa: E402
from mm_eval.metrics import agreement_rate, percentile, summarize_latency  # noqa: E402
from mm_eval.report import to_json, to_markdown  # noqa: E402
from mm_eval.runner import QUANT_GRID, run_grid  # noqa: E402

GREEDY = DecodingConfig("greedy", strategy="greedy")


class DecodingTests(unittest.TestCase):
    def test_softmax_normalises(self):
        probs = softmax([1.0, 2.0, 3.0], temperature=1.0)
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertGreater(probs[2], probs[0])

    def test_softmax_temperature_sharpens(self):
        cold = softmax([1.0, 2.0, 3.0], temperature=0.1)
        self.assertGreater(cold[2], softmax([1.0, 2.0, 3.0], temperature=1.0)[2])

    def test_greedy_picks_argmax(self):
        import random

        self.assertEqual(select_token([0.1, 0.9, 0.3], GREEDY, random.Random(0)), 1)

    def test_top_k_stays_inside_top_k(self):
        import random

        logits = [0.0, 5.0, 1.0, 4.0, 2.0]
        cfg = DecodingConfig("k2", strategy="top_k", top_k=2, temperature=0.7)
        rng = random.Random(42)
        seen = {select_token(logits, cfg, rng) for _ in range(50)}
        self.assertTrue(seen <= {1, 3}, seen)

    def test_top_p_stays_inside_nucleus(self):
        import random

        # p = 0.5 for token 0, 0.3 for token 1, 0.2 for token 2 -> top_p=0.6 keeps {0, 1}
        logits = [1.6094, 1.20397, 0.51083]
        cfg = DecodingConfig("nuc", strategy="top_p", top_p=0.6, temperature=1.0)
        rng = random.Random(7)
        seen = {select_token(logits, cfg, rng) for _ in range(80)}
        self.assertTrue(seen <= {0, 1}, seen)

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            DecodingConfig("bad", strategy="top_k", top_k=0)
        with self.assertRaises(ValueError):
            DecodingConfig("bad", strategy="top_p", top_p=0.0)
        with self.assertRaises(ValueError):
            QuantConfig("bad", bits=3)


class QuantizationTests(unittest.TestCase):
    def test_no_quantization_at_16_bits_or_more(self):
        values = [0.1234, -1.5, 2.75]
        self.assertEqual(quantize_vector(values, 16), values)
        self.assertEqual(quantize_vector(values, 32), values)

    def test_int4_error_is_larger_than_int8(self):
        values = [0.13, -1.47, 2.71, 0.05]
        err8 = sum(abs(a - b) for a, b in zip(values, quantize_vector(values, 8)))
        err4 = sum(abs(a - b) for a, b in zip(values, quantize_vector(values, 4)))
        self.assertLess(err8, err4)
        self.assertLess(err8, 0.05)

    def test_quantized_values_are_symmetric(self):
        out = quantize_vector([1.0, -1.0, 0.5], 4)
        self.assertAlmostEqual(out[0], -out[1])
        self.assertAlmostEqual(out[0], 1.0)


class GenerationTests(unittest.TestCase):
    def test_generation_is_deterministic(self):
        backend = SyntheticBackend(seed=0)
        a = generate(backend, "p", GREEDY, QuantConfig("fp32", 32), seed=1)
        b = generate(backend, "p", GREEDY, QuantConfig("fp32", 32), seed=1)
        self.assertEqual(a, b)
        self.assertEqual(len(a), GREEDY.max_new_tokens)

    def test_greedy_ignores_seed(self):
        backend = SyntheticBackend(seed=0)
        a = generate(backend, "p", GREEDY, QuantConfig("int8", 8), seed=1)
        b = generate(backend, "p", GREEDY, QuantConfig("int8", 8), seed=2)
        self.assertEqual(a, b)

    def test_sampling_depends_on_seed(self):
        backend = SyntheticBackend(seed=0)
        cfg = DecodingConfig("temp", strategy="temperature", temperature=1.5)
        seqs = {
            tuple(generate(backend, "p", cfg, QuantConfig("fp32", 32), seed=s))
            for s in range(6)
        }
        self.assertGreater(len(seqs), 1)


class MetricTests(unittest.TestCase):
    def test_percentile(self):
        self.assertAlmostEqual(percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(percentile([10], 95), 10)

    def test_summarize_latency(self):
        s = summarize_latency([10, 20, 30])
        self.assertAlmostEqual(s["mean_ms"], 20.0)
        self.assertEqual(s["runs"], 3)

    def test_agreement_rate(self):
        self.assertEqual(agreement_rate([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(agreement_rate([1, 2, 3, 4], [1, 0, 3, 0]), 0.5)


class RunnerTests(unittest.TestCase):
    def test_grid_covers_all_pairs(self):
        records = run_grid(
            ["p1", "p2"],
            decoding_grid=[GREEDY, DecodingConfig("t", strategy="temperature", temperature=0.8)],
            quant_grid=QUANT_GRID,
            bench=BenchmarkConfig(model_params_b=7.0, warmup_runs=1, timed_runs=2),
        )
        self.assertEqual(len(records), 2 * len(QUANT_GRID))

    def test_memory_scales_with_bits(self):
        records = run_grid(["p"], bench=BenchmarkConfig(model_params_b=7.0, timed_runs=1, warmup_runs=0))
        memory = {r.quant: r.memory_gb for r in records if r.decoding == "greedy"}
        self.assertEqual(memory["fp32"], 28.0)
        self.assertEqual(memory["fp16"], 14.0)
        self.assertEqual(memory["int8"], 7.0)
        self.assertEqual(memory["int4"], 3.5)

    def test_greedy_fp16_matches_reference(self):
        records = run_grid(["p"], bench=BenchmarkConfig(timed_runs=1, warmup_runs=0))
        fp16 = next(r for r in records if r.decoding == "greedy" and r.quant == "fp16")
        self.assertEqual(fp16.quality, 1.0)

    def test_int4_quality_is_not_better_than_int8(self):
        records = run_grid(
            ["a", "b", "c", "d"],
            decoding_grid=[GREEDY],
            bench=BenchmarkConfig(timed_runs=1, warmup_runs=0),
        )
        quality = {r.quant: r.quality for r in records}
        self.assertLessEqual(quality["int4"], quality["int8"])
        self.assertLessEqual(quality["int8"], quality["fp16"])

    def test_latency_drops_as_bits_drop(self):
        records = run_grid(["p"], decoding_grid=[GREEDY], bench=BenchmarkConfig(timed_runs=1, warmup_runs=0))
        latency = {r.quant: r.p50_ms for r in records}
        self.assertGreater(latency["fp32"], latency["fp16"])
        self.assertGreater(latency["fp16"], latency["int8"])
        self.assertGreater(latency["int8"], latency["int4"])

    def test_reports_render(self):
        records = run_grid(["p"], bench=BenchmarkConfig(timed_runs=1, warmup_runs=0))
        md = to_markdown(records)
        self.assertIn("| decoding | quant |", md)
        self.assertIn("int4", md)
        js = to_json(records)
        self.assertIn('"quality"', js)


if __name__ == "__main__":
    unittest.main()
