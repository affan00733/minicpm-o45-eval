import tempfile
import unittest
from pathlib import Path

from livex_eval.capacity import (
    context_windows,
    kv_bytes_per_token,
    memory_sessions,
    min_context_for_minutes,
    session_capacity,
    tokens_per_second,
)
from livex_eval.fixture import read_wav_f32, write_session
from livex_eval.gates import chunk_rtf, summarize_rows
from livex_eval.gguf_layout import inspect
from livex_eval.host import assess
from livex_eval.latency import component_sketch_ms, rtx4090_duplex_budget
from livex_eval.run import build
from livex_eval.scorecard import CRITERIA, overall, verdict, weight_sum
from livex_eval.sources import ABLATION, RTF


class BudgetTest(unittest.TestCase):
    def test_chunk_wait_is_added_to_pipeline(self):
        budget = rtx4090_duplex_budget()
        self.assertEqual(budget.chunk_s, 1.0)
        self.assertEqual(budget.mean_chunk_align_ms, 500.0)
        self.assertAlmostEqual(
            budget.mean_e2e_first_audio_ms,
            budget.pipeline_ttft_ms + budget.mean_chunk_align_ms,
        )
        self.assertFalse(budget.meets_livex_target)
        self.assertGreater(budget.gap_vs_target_mean, 4.0)

    def test_component_sketch_is_below_published_ttft(self):
        # The README bound includes overlap and queueing the sum leaves out.
        self.assertLess(component_sketch_ms(), 550.0)
        self.assertGreater(component_sketch_ms(), 300.0)

    def test_pytorch_misses_realtime_and_llamacpp_makes_it(self):
        self.assertGreater(RTF["pytorch_int4_4090"]["rtf"], 1.0)
        self.assertLess(RTF["llamacpp_int4_4090"]["rtf"], 1.0)


class CapacityTest(unittest.TestCase):
    def test_kv_layout(self):
        # 2 (K,V) * 36 layers * 8 heads * 128 dim * 2 bytes
        self.assertEqual(kv_bytes_per_token(), 147456)

    def test_one_fps_lasts_through_a_short_visit_and_five_fps_does_not(self):
        slow = session_capacity(1.0)
        fast = session_capacity(5.0)
        self.assertGreater(slow.lifetime_min, 8.0)
        self.assertLess(fast.lifetime_min, 3.0)
        self.assertEqual(tokens_per_second(1.0), 64 + 10 + 4)

    def test_memory_allows_more_than_one_short_session_on_48gb(self):
        # 5 minutes at 1 fps is a few GB of KV, not another copy of the weights.
        from livex_eval.capacity import kv_gb_for_minutes

        kv = kv_gb_for_minutes(5.0)
        self.assertGreater(kv, 2.0)
        self.assertLess(kv, 6.0)
        self.assertGreaterEqual(memory_sessions(48.0, 11.0, kv), 4)


class ScorecardTest(unittest.TestCase):
    def test_weights_and_verdict(self):
        self.assertAlmostEqual(weight_sum(), 1.0)
        self.assertEqual(verdict(), "pilot")
        self.assertGreaterEqual(overall(), 3.0)
        self.assertLess(overall(), 4.2)
        for item in CRITERIA:
            self.assertGreaterEqual(item.score, 1.0)
            self.assertLessEqual(item.score, 5.0)

    def test_shrinking_the_chunk_drops_control_metrics(self):
        self.assertLess(ABLATION[0.2]["mmlu"], ABLATION[1.0]["mmlu"])
        self.assertLess(ABLATION[0.2]["ifeval"], ABLATION[1.0]["ifeval"] * 0.5)
        self.assertLess(ABLATION[0.1]["mmlu"], ABLATION[0.2]["mmlu"])


class ReportPayloadTest(unittest.TestCase):
    def test_payload_matches_the_recommendation(self):
        payload = build()
        self.assertFalse(payload["method"]["ran_model"])
        self.assertEqual(payload["recommendation"]["decision"], "pilot")
        self.assertEqual(payload["latency"]["rtx4090"]["mean_e2e_first_audio_ms"], 1050.0)
        self.assertGreaterEqual(payload["capacity"]["min_context_for_5min_at_1fps"], 23000)
        names = {row["name"] for row in payload["capacity"]["context_windows_at_1fps"]}
        self.assertEqual(names, {"model_max", "cli_default", "comni_example"})
        self.assertEqual(len(payload["scenarios"]), 10)
        self.assertTrue(payload["realtime_gate"]["llamacpp_int4_is_realtime"])
        self.assertFalse(payload["realtime_gate"]["pytorch_int4_is_realtime"])


class ContextFlagTest(unittest.TestCase):
    def test_cli_default_dies_inside_a_minute_and_the_max_does_not(self):
        windows = {row["name"]: row for row in context_windows(1.0)}
        self.assertLess(windows["cli_default"]["lifetime_s"], 60.0)
        self.assertGreater(windows["model_max"]["lifetime_min"], 8.0)
        self.assertLess(windows["comni_example"]["lifetime_min"], 2.0)
        self.assertGreaterEqual(min_context_for_minutes(5.0), 23000)
        self.assertLessEqual(min_context_for_minutes(5.0), 24000)


class HostRuleTest(unittest.TestCase):
    def test_base_m4_is_refused_and_m4_max_is_not(self):
        base = assess(
            {
                "system": "Darwin",
                "machine": "arm64",
                "python": "3.12.0",
                "chip": "Apple M4",
                "mem_gb": 24.0,
                "nvidia_smi": False,
                "gpu_name": None,
                "vram_gb": None,
            }
        )
        self.assertFalse(base["can_run_weights"])
        maxed = assess(
            {
                "system": "Darwin",
                "machine": "arm64",
                "python": "3.12.0",
                "chip": "Apple M4 Max",
                "mem_gb": 36.0,
                "nvidia_smi": False,
                "gpu_name": None,
                "vram_gb": None,
            }
        )
        self.assertTrue(maxed["can_run_llamacpp"])
        self.assertFalse(maxed["can_run_pytorch_demo"])

    def test_4090_is_llamacpp_and_a100_can_run_the_pytorch_demo(self):
        small = assess(
            {
                "system": "Linux",
                "machine": "x86_64",
                "python": "3.11.0",
                "chip": None,
                "mem_gb": 64.0,
                "nvidia_smi": True,
                "gpu_name": "NVIDIA GeForce RTX 4090",
                "vram_gb": 24.0,
            }
        )
        self.assertTrue(small["can_run_llamacpp"])
        self.assertFalse(small["can_run_pytorch_demo"])
        big = assess(
            {
                "system": "Linux",
                "machine": "x86_64",
                "python": "3.11.0",
                "chip": None,
                "mem_gb": 128.0,
                "nvidia_smi": True,
                "gpu_name": "NVIDIA A100",
                "vram_gb": 80.0,
            }
        )
        self.assertTrue(big["can_run_pytorch_demo"])


class GateAndFixtureTest(unittest.TestCase):
    def test_a_slow_chunk_fails_realtime(self):
        self.assertLess(chunk_rtf(65, 200), 1.0)
        summary = summarize_rows(
            [
                {"prefill_ms": 400, "generate_ms": 700, "is_listen": False},
                {"prefill_ms": 50, "generate_ms": 100, "is_listen": True},
            ]
        )
        self.assertFalse(summary["keeps_realtime"])
        self.assertGreater(summary["worst_rtf"], 1.0)

    def test_fixture_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = write_session(Path(tmp), seconds=2)
            samples, rate = read_wav_f32(Path(info["session_wav"]))
            self.assertEqual(rate, 16000)
            self.assertEqual(len(samples), 32000)
            header = Path(info["frames"][0]).read_bytes().split(b"\n", 3)[0]
            self.assertEqual(header, b"P6")
            layout = inspect(Path(tmp))
            self.assertFalse(layout["ready"])
            self.assertGreater(len(layout["missing"]), 0)


if __name__ == "__main__":
    unittest.main()
