"""Latency budget for a LiveX turn, built only from published stage times.

The 1.0s Omni-Flow chunk is a wait in front of the published first-audio
pipeline. Those two delays add. This file does not measure a running model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .sources import (
    DUPLEX_CHUNK_S,
    PIPELINE_TTFT_4090_MS,
    PIPELINE_TTFT_M4MAX_MS,
    PREFILL_AUDIO_ONLY_MS,
    PREFILL_VISION_AUDIO_MS,
)


# LiveX AI Engineer posting: realtime avatar serving target.
LIVEX_E2E_TARGET_MS = 200.0

# A listening pose can start from a tiny voice-activity detector.
# That path is outside MiniCPM and can spend the 200ms budget.
LISTENING_POSE_BUDGET_MS = 200.0


@dataclass(frozen=True)
class LatencyBudget:
    chunk_s: float
    pipeline_ttft_ms: float
    pipeline_source: str
    mean_chunk_align_ms: float
    worst_chunk_align_ms: float
    component_sketch_ms: float | None
    mean_e2e_first_audio_ms: float
    worst_e2e_first_audio_ms: float
    barge_in_low_ms: float
    barge_in_high_ms: float
    livex_target_ms: float
    meets_livex_target: bool
    gap_vs_target_mean: float

    def to_dict(self) -> dict:
        return asdict(self)


def component_sketch_ms() -> float:
    """README stage times on an RTX 4090, F16, before vocoder overlap.

    Prefill of vision plus audio is about 65ms, three LLM tokens are about
    115ms, and 25 speech tokens are about 215ms.
    """
    return PREFILL_VISION_AUDIO_MS + 115.0 + 215.0


def budget_for(
    pipeline_ttft_ms: float,
    pipeline_source: str,
    chunk_s: float = DUPLEX_CHUNK_S.value,
    sketch_ms: float | None = None,
) -> LatencyBudget:
    """Chunk alignment is uniform on [0, chunk]. Mean wait is half a chunk.

    Barge-in bound: the interrupt is perceived on a chunk boundary, and TAIL
    may already have queued about one chunk of speech. Low end is one chunk.
    High end is the chunk wait plus one queued chunk of playback.
    """
    mean_align = 0.5 * chunk_s * 1000.0
    worst_align = chunk_s * 1000.0
    mean_e2e = pipeline_ttft_ms + mean_align
    worst_e2e = pipeline_ttft_ms + worst_align
    barge_low = chunk_s * 1000.0
    barge_high = 2.0 * chunk_s * 1000.0
    return LatencyBudget(
        chunk_s=chunk_s,
        pipeline_ttft_ms=pipeline_ttft_ms,
        pipeline_source=pipeline_source,
        mean_chunk_align_ms=mean_align,
        worst_chunk_align_ms=worst_align,
        component_sketch_ms=None if sketch_ms is None else round(sketch_ms, 1),
        mean_e2e_first_audio_ms=round(mean_e2e, 1),
        worst_e2e_first_audio_ms=round(worst_e2e, 1),
        barge_in_low_ms=barge_low,
        barge_in_high_ms=barge_high,
        livex_target_ms=LIVEX_E2E_TARGET_MS,
        meets_livex_target=mean_e2e <= LIVEX_E2E_TARGET_MS,
        gap_vs_target_mean=round(mean_e2e / LIVEX_E2E_TARGET_MS, 2),
    )


def rtx4090_duplex_budget() -> LatencyBudget:
    return budget_for(
        PIPELINE_TTFT_4090_MS.value,
        PIPELINE_TTFT_4090_MS.source,
        sketch_ms=component_sketch_ms(),
    )


def m4max_duplex_budget() -> LatencyBudget:
    return budget_for(PIPELINE_TTFT_M4MAX_MS.value, PIPELINE_TTFT_M4MAX_MS.source)


def turnbased_sketch_ms() -> float:
    """Audio-only prefill plus the same first-speech sketch, without chunk wait.

    Replaces the 65ms vision-and-audio prefill with the published 21ms
    audio-only prefill. This is a sketch, not a measured turn.
    """
    swapped = component_sketch_ms() - PREFILL_VISION_AUDIO_MS + PREFILL_AUDIO_ONLY_MS
    return round(swapped, 1)
