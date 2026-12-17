"""Assemble the evaluation and write results/eval_results.json."""

from __future__ import annotations

import json
from pathlib import Path

from .capacity import (
    context_windows,
    gpu_fits,
    kv_bytes_per_token,
    min_context_for_minutes,
    session_capacity,
)
from .latency import m4max_duplex_budget, rtx4090_duplex_budget, turnbased_sketch_ms
from .scenarios import SCENARIOS
from .scorecard import CRITERIA, overall, verdict, verdict_line, weight_sum
from .sources import ABLATION, FULL_DUPLEX_MAC_NOTE, LICENSE, PAPER_URL, QUALITY, RTF, SPEECH_WER


def _ablation_drop(metric: str, src: float, dst: float) -> dict:
    base = ABLATION[src][metric]
    other = ABLATION[dst][metric]
    return {
        "metric": metric,
        "at_1_0s": base,
        "at_shorter": other,
        "shorter_s": dst,
        "relative_change": round((other - base) / base, 3) if base else None,
    }


def build() -> dict:
    cap_1 = session_capacity(1.0)
    cap_5 = session_capacity(5.0)
    return {
        "model": "MiniCPM-o 4.5",
        "paper": PAPER_URL,
        "license": LICENSE,
        "method": {
            "ran_model": False,
            "machine": "Apple M4, 24GB unified memory, 10 GPU cores",
            "why_not_run": FULL_DUPLEX_MAC_NOTE,
            "what_this_is": (
                "Cited figures from the technical report and llama.cpp-omni, "
                "combined into a latency budget, a context budget, and a product rubric."
            ),
        },
        "latency": {
            "rtx4090": rtx4090_duplex_budget().to_dict(),
            "m4max": m4max_duplex_budget().to_dict(),
            "turnbased_audio_sketch_ms": turnbased_sketch_ms(),
        },
        "capacity": {
            "kv_bytes_per_token": kv_bytes_per_token(),
            "fps_1": cap_1.to_dict(),
            "fps_5": cap_5.to_dict(),
            "context_windows_at_1fps": context_windows(1.0),
            "min_context_for_5min_at_1fps": min_context_for_minutes(5.0, fps=1.0),
            "gpus": [item.to_dict() for item in gpu_fits(5.0)],
        },
        "ablation_vs_1s": [
            _ablation_drop(metric, 1.0, 0.2)
            for metric in ("mmlu", "ifeval", "sdqa", "advbench", "alpaca_eval")
        ] + [
            _ablation_drop(metric, 1.0, 0.1)
            for metric in ("mmlu", "ifeval")
        ],
        "speech_tail_gap": {
            "fixed_en_wer": SPEECH_WER["fixed_interleave_en"],
            "tail_en_wer": SPEECH_WER["tail_en"],
            "wer_increase": round(SPEECH_WER["tail_en"] - SPEECH_WER["fixed_interleave_en"], 2),
        },
        "quality_anchors": QUALITY,
        "realtime_gate": {
            "pytorch_int4_rtf": RTF["pytorch_int4_4090"]["rtf"],
            "llamacpp_int4_rtf": RTF["llamacpp_int4_4090"]["rtf"],
            "pytorch_int4_is_realtime": RTF["pytorch_int4_4090"]["rtf"] < 1.0,
            "llamacpp_int4_is_realtime": RTF["llamacpp_int4_4090"]["rtf"] < 1.0,
        },
        "scorecard": {
            "weights_sum": weight_sum(),
            "overall": overall(),
            "verdict": verdict(),
            "verdict_line": verdict_line(),
            "criteria": [item.to_dict() for item in CRITERIA],
        },
        "scenarios": [item.to_dict() for item in SCENARIOS],
        "recommendation": {
            "decision": verdict(),
            "use_for": [
                "Duplex see/listen/speak on a branded Moments or hologram pilot",
                "Reference-audio voice of that character",
                "Close-range visual comments, with facts spoken from AgentFlow",
            ],
            "keep_outside": [
                "Talking-head, lip-sync, and hologram rendering",
                "Catalog, price, inventory, ticketing, and wayfinding tools",
                "Languages other than English and Chinese on the speech path",
                "The sub-200ms animation budget",
            ],
            "pilot_gates": [
                "Barge-in audible stop under 700ms on RTX 6000, INT4 llama.cpp-omni",
                "Close-range object family correct at 448; far signage not answered from duplex",
                "Price and inventory digits come only from the tool result",
                "10-minute idle aisle produces no unsolicited speech",
                "Two 5-minute sessions share one 48GB GPU without dropping realtime",
                "Brand-voice clip passes an internal listening check, including a mid-sentence correction",
            ],
        },
    }


def write(path: Path) -> dict:
    payload = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    payload = write(root / "results" / "eval_results.json")
    latency = payload["latency"]["rtx4090"]
    cap = payload["capacity"]["fps_1"]
    card = payload["scorecard"]
    print(f"verdict: {card['verdict']}  overall: {card['overall']} / 5")
    print(
        "rtx4090 mean first audio: "
        f"{latency['mean_e2e_first_audio_ms']} ms "
        f"(pipeline {latency['pipeline_ttft_ms']} + align {latency['mean_chunk_align_ms']})"
    )
    print(
        f"context at 1 fps: {cap['lifetime_min']} min, "
        f"{cap['tokens_per_s']} tok/s, {cap['kv_mb_per_min']} MB/min KV"
    )
    print(f"wrote {root / 'results' / 'eval_results.json'}")


if __name__ == "__main__":
    main()
