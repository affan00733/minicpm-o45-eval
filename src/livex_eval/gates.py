"""Turn per-chunk timings into the realtime gate.

A duplex chunk is 1.0s of new audio and one frame. If prefill plus generate
takes longer than that second, the stream falls behind. This is the same
comparison as a real-time factor under 1.
"""

from __future__ import annotations


CHUNK_MS = 1000.0


def chunk_rtf(prefill_ms: float, generate_ms: float, chunk_ms: float = CHUNK_MS) -> float:
    if chunk_ms <= 0:
        raise ValueError("chunk_ms must be positive")
    return (prefill_ms + generate_ms) / chunk_ms


def summarize_rows(rows: list[dict], chunk_ms: float = CHUNK_MS) -> dict:
    if not rows:
        return {"chunks": 0, "keeps_realtime": False, "reason": "no chunks"}
    scored = []
    for row in rows:
        rtf = chunk_rtf(float(row["prefill_ms"]), float(row["generate_ms"]), chunk_ms)
        scored.append({**row, "rtf": round(rtf, 3)})
    rtfs = [item["rtf"] for item in scored]
    worst = max(rtfs)
    speak = [item for item in scored if not item.get("is_listen", True)]
    return {
        "chunks": len(scored),
        "mean_rtf": round(sum(rtfs) / len(rtfs), 3),
        "worst_rtf": round(worst, 3),
        "keeps_realtime": worst < 1.0,
        "speak_chunks": len(speak),
        "listen_chunks": len(scored) - len(speak),
        "rows": scored,
    }
