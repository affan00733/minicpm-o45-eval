"""Duplex loop using the public MiniCPM-o 4.5 PyTorch API.

Imported torch only inside `run`, so a laptop can import this module.
Table 12 of the paper: PyTorch INT4 on an RTX 4090 is RTF 1.26, and BF16
OOMs. This path checks that the published loop runs. The latency gate for
the pilot is llama.cpp-omni, documented in RUN_ON_GPU.md.
"""

from __future__ import annotations

import time
from pathlib import Path

from .fixture import read_wav_f32


def _chunks(samples: list[float], rate: int, frames: list[Path], chunk_s: float = 1.0):
    width = int(rate * chunk_s)
    count = min(len(frames), len(samples) // width)
    for index in range(count):
        yield index, samples[index * width : (index + 1) * width], frames[index]


def run(model_id: str, ref_wav: Path, session_wav: Path, frames: list[Path]) -> list[dict]:
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModel

    samples, rate = read_wav_f32(session_wav)
    ref, ref_rate = read_wav_f32(ref_wav)
    if rate != 16000 or ref_rate != 16000:
        raise ValueError("fixtures must be 16kHz, which is the model's audio rate")

    model = AutoModel.from_pretrained(
        model_id,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        init_vision=True,
        init_audio=True,
        init_tts=True,
    )
    model.eval().cuda()
    model.init_tts()
    model = model.as_duplex()
    model.prepare(
        prefix_system_prompt="Streaming Omni Conversation.",
        ref_audio=np.asarray(ref, dtype=np.float32),
        prompt_wav_path=str(ref_wav),
    )

    rows = []
    for index, audio, frame_path in _chunks(samples, rate, frames):
        frame = Image.open(frame_path).convert("RGB")
        waveform = np.asarray(audio, dtype=np.float32)
        started = time.perf_counter()
        model.streaming_prefill(
            audio_waveform=waveform,
            frame_list=[frame],
            max_slice_nums=1,
            batch_vision_feed=False,
        )
        prefill_ms = (time.perf_counter() - started) * 1000.0
        gen_started = time.perf_counter()
        result = model.streaming_generate(
            prompt_wav_path=str(ref_wav),
            max_new_speak_tokens_per_chunk=20,
            decode_mode="sampling",
        )
        gen_ms = (time.perf_counter() - gen_started) * 1000.0
        audio_out = result.get("audio_waveform")
        rows.append(
            {
                "chunk": index,
                "prefill_ms": round(prefill_ms, 1),
                "generate_ms": round(gen_ms, 1),
                "is_listen": bool(result.get("is_listen")),
                "text": result.get("text") or "",
                "audio_samples": 0 if audio_out is None else int(len(audio_out)),
            }
        )
    return rows
