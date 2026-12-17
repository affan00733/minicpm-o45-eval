"""Synthetic 16kHz audio and 448px frames, written with the standard library.

The tones are not a voice. They give a CUDA host valid files to feed the
duplex loop without a camera. A real pilot still needs a person on camera.
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path


SAMPLE_RATE = 16000
FRAME_SIZE = 448


def write_tone(path: Path, seconds: float, freq: float = 220.0, rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(seconds * rate)
    with wave.open(str(path), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        frames = bytearray()
        for index in range(count):
            value = int(6000 * math.sin(2.0 * math.pi * freq * index / rate))
            frames += struct.pack("<h", value)
        handle.writeframes(frames)


def write_frame(path: Path, size: int = FRAME_SIZE, rgb: tuple[int, int, int] = (32, 48, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"P6\n{size} {size}\n255\n".encode("ascii")
    pixel = bytes(rgb)
    path.write_bytes(header + pixel * (size * size))


def write_session(root: Path, seconds: int = 8) -> dict:
    """One reference tone plus `seconds` chunks of audio and one frame each."""
    root.mkdir(parents=True, exist_ok=True)
    ref = root / "ref.wav"
    session = root / "session.wav"
    write_tone(ref, seconds=3.0, freq=180.0)
    write_tone(session, seconds=float(seconds), freq=240.0)
    frames = []
    for index in range(seconds):
        frame = root / f"frame_{index:03d}.ppm"
        shade = 40 + (index * 20) % 180
        write_frame(frame, rgb=(shade, 60, 90))
        frames.append(str(frame))
    return {
        "sample_rate": SAMPLE_RATE,
        "frame_size": FRAME_SIZE,
        "chunk_s": 1.0,
        "seconds": seconds,
        "ref_wav": str(ref),
        "session_wav": str(session),
        "frames": frames,
    }


def read_wav_f32(path: Path) -> tuple[list[float], int]:
    with wave.open(str(path), "r") as handle:
        if handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError(f"{path} must be mono 16-bit PCM")
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    count = len(raw) // 2
    ints = struct.unpack("<" + "h" * count, raw)
    return [sample / 32768.0 for sample in ints], rate
