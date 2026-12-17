"""Check a MiniCPM-o 4.5 GGUF directory against the llama.cpp-omni layout."""

from __future__ import annotations

from pathlib import Path


REQUIRED = (
    "audio/MiniCPM-o-4_5-audio-F16.gguf",
    "tts/MiniCPM-o-4_5-tts-F16.gguf",
    "tts/MiniCPM-o-4_5-projector-F16.gguf",
    "vision/MiniCPM-o-4_5-vision-F16.gguf",
    "token2wav-gguf/encoder.gguf",
    "token2wav-gguf/flow_matching.gguf",
    "token2wav-gguf/flow_extra.gguf",
    "token2wav-gguf/hifigan2.gguf",
    "token2wav-gguf/prompt_cache.gguf",
)


def inspect(model_dir: Path) -> dict:
    missing = [rel for rel in REQUIRED if not (model_dir / rel).is_file()]
    llms = sorted(path.name for path in model_dir.glob("MiniCPM-o-4_5-*.gguf"))
    return {
        "model_dir": str(model_dir),
        "llm_files": llms,
        "missing": missing,
        "ready": bool(llms) and not missing,
    }
