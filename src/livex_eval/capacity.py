"""How long a duplex session lasts, and how many fit on one GPU.

KV bytes use the Appendix A shape of the Qwen3-8B backbone:
36 layers, 8 KV heads, 128 head dim, bf16 keys and values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .sources import (
    AUDIO_TOKENS_PER_S,
    CLI_DEFAULT_CONTEXT,
    COMNI_EXAMPLE_CONTEXT,
    CONTEXT_LENGTH,
    DUPLEX_CHUNK_S,
    HEAD_DIM,
    LLM_TEXT_TOKENS_PER_S,
    N_KV_HEADS,
    N_LAYERS,
    RTF,
    VISUAL_TOKENS_PER_SLICE,
)


def kv_bytes_per_token(dtype_bytes: int = 2) -> int:
    # K and V, per layer, per KV head.
    return 2 * N_LAYERS * N_KV_HEADS * HEAD_DIM * dtype_bytes


def tokens_per_second(fps: float, speaking: bool = True, slices_per_frame: int = 1) -> float:
    """New LLM tokens per second of duplex time.

    Duplex resolution is 448, which is one SigLIP slice (64 tokens) per frame.
    Audio is 10 tokens/s. Speech tokens stay in the decoder, not the LLM.
    """
    visual = fps * slices_per_frame * VISUAL_TOKENS_PER_SLICE
    text = LLM_TEXT_TOKENS_PER_S.value if speaking else 1.0 / DUPLEX_CHUNK_S.value
    return visual + AUDIO_TOKENS_PER_S + text


def context_lifetime_s(fps: float, speaking: bool = True) -> float:
    rate = tokens_per_second(fps, speaking=speaking)
    if rate <= 0:
        raise ValueError("token rate must be positive")
    return CONTEXT_LENGTH / rate


@dataclass(frozen=True)
class SessionCapacity:
    fps: float
    tokens_per_s: float
    lifetime_s: float
    lifetime_min: float
    kv_bytes_per_token: int
    kv_mb_per_min: float
    kv_gb_at_lifetime: float

    def to_dict(self) -> dict:
        return asdict(self)


def session_capacity(fps: float, speaking: bool = True) -> SessionCapacity:
    rate = tokens_per_second(fps, speaking=speaking)
    life = CONTEXT_LENGTH / rate
    kv = kv_bytes_per_token()
    return SessionCapacity(
        fps=fps,
        tokens_per_s=round(rate, 2),
        lifetime_s=round(life, 1),
        lifetime_min=round(life / 60.0, 2),
        kv_bytes_per_token=kv,
        kv_mb_per_min=round(rate * kv * 60.0 / (1024 * 1024), 1),
        kv_gb_at_lifetime=round(life * rate * kv / (1024 ** 3), 2),
    )


def lifetime_for_context(n_ctx: int, fps: float = 1.0, speaking: bool = True) -> dict:
    """How long `n_ctx` lasts at this duplex token rate.

    Appendix A lists a 40,960 maximum. The llama.cpp-omni CLI defaults to
    4,096, and the Comni example config sets 8,192. The 8.75 minute figure
    is the maximum, and only if the process is started with that window.
    """
    rate = tokens_per_second(fps, speaking=speaking)
    seconds = n_ctx / rate
    return {
        "tokens": n_ctx,
        "fps": fps,
        "tokens_per_s": round(rate, 2),
        "lifetime_s": round(seconds, 1),
        "lifetime_min": round(seconds / 60.0, 2),
    }


def context_windows(fps: float = 1.0) -> list[dict]:
    named = (
        ("model_max", CONTEXT_LENGTH, "Paper Appendix A"),
        ("cli_default", CLI_DEFAULT_CONTEXT, "llama.cpp-omni README, --ctx-size default"),
        ("comni_example", COMNI_EXAMPLE_CONTEXT, "llama.cpp-omni README, Comni config.json example"),
    )
    rows = []
    for name, n_ctx, source in named:
        row = lifetime_for_context(n_ctx, fps=fps)
        row["name"] = name
        row["source"] = source
        rows.append(row)
    return rows


def min_context_for_minutes(minutes: float, fps: float = 1.0) -> int:
    rate = tokens_per_second(fps, speaking=True)
    return int(rate * minutes * 60.0)


def kv_gb_for_minutes(minutes: float, fps: float = 1.0) -> float:
    rate = tokens_per_second(fps, speaking=True)
    kv = kv_bytes_per_token()
    tokens = rate * minutes * 60.0
    return tokens * kv / (1024 ** 3)


@dataclass(frozen=True)
class GpuFit:
    name: str
    vram_gb: float
    weight_gb: float
    session_minutes: float
    kv_gb_per_session: float
    memory_sessions: int
    compute_note: str

    def to_dict(self) -> dict:
        return asdict(self)


def memory_sessions(vram_gb: float, weight_gb: float, kv_gb: float, overhead_gb: float = 2.0) -> int:
    usable = vram_gb - weight_gb - overhead_gb
    if kv_gb <= 0 or usable <= 0:
        return 0
    return int(usable // kv_gb)


def gpu_fits(session_minutes: float = 5.0) -> list[GpuFit]:
    """Weights are shared. KV is per session.

    Compute note uses the published INT4 RTF of 0.21 on an RTX 4090:
    a single stream uses about a fifth of that GPU if the runtime can
    actually share it. The official demo pins one worker to one GPU.
    """
    kv = kv_gb_for_minutes(session_minutes, fps=1.0)
    rtf = RTF["llamacpp_int4_4090"]["rtf"]
    streams_if_linear = round(1.0 / rtf, 1)
    note = (
        f"llama.cpp-omni INT4 RTF {rtf} on an RTX 4090 is one stream: "
        "one second of work finished in {rtf}s. "
        f"Dividing 1 by that RTF gives {streams_if_linear}, which is spare time, "
        "not a measured number of concurrent sessions. "
        "The PyTorch demo pins one worker to one GPU. "
        "PyTorch INT4 RTF is 1.26, which misses realtime. "
        "The memory counts assume --ctx-size is large enough to hold the session."
    )
    specs = [
        ("RTX 4090 (paper bench)", 24.0, 11.0),
        ("RTX 6000 class 48GB (LiveX edge class)", 48.0, 11.0),
        ("A100 80GB (LiveX cloud class)", 80.0, 11.0),
    ]
    fits = []
    for name, vram, weight in specs:
        fits.append(
            GpuFit(
                name=name,
                vram_gb=vram,
                weight_gb=weight,
                session_minutes=session_minutes,
                kv_gb_per_session=round(kv, 2),
                memory_sessions=memory_sessions(vram, weight, kv),
                compute_note=note,
            )
        )
    return fits
