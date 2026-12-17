"""Numbers taken from the MiniCPM-o 4.5 technical report and runtime notes.

Every constant here is a citation, not a measurement from this machine.
The latency and memory modules only combine these figures.
"""

from __future__ import annotations

from dataclasses import dataclass


PAPER_URL = "https://arxiv.org/abs/2604.27393"
PAPER_HTML = "https://arxiv.org/html/2604.27393"
MODEL_URL = "https://huggingface.co/openbmb/MiniCPM-o-4_5"
RUNTIME_URL = "https://github.com/openbmb/llama.cpp-omni"
DEMO_URL = "https://github.com/OpenBMB/MiniCPM-o-Demo"


@dataclass(frozen=True)
class Cited:
    value: float
    unit: str
    source: str
    note: str


# Section 3.3, Table 1. Chunk size chosen after ablation.
DUPLEX_CHUNK_S = Cited(
    1.0,
    "s",
    "Paper §3.3, Table 1",
    "1.0s explicit Listen-Speak is the operating point. 0.2s and 0.1s drop control quality.",
)

# Model card and llama.cpp-omni: speak-or-listen decision rate in duplex.
DUPLEX_DECISION_HZ = Cited(
    1.0,
    "Hz",
    "Model card; llama.cpp-omni proactive mechanism",
    "The backbone decides whether to speak once per second.",
)

# Section 2. Duplex vision is capped; turn-based keeps high resolution.
DUPLEX_MAX_RESOLUTION = 448
TURNBASED_MAX_RESOLUTION = 2240
VISUAL_TOKENS_PER_SLICE = 64
AUDIO_TOKENS_PER_S = 10
LLM_TEXT_TOKENS_PER_S = Cited(
    4.0,
    "tokens/s",
    "Paper §2",
    "Duplex text decode is 3–4 tokens/s, matching speech rate. 4 is the upper end.",
)

# Appendix A.
CONTEXT_LENGTH = 40960
# llama.cpp-omni README: -c / --ctx-size default, and the Comni config example.
CLI_DEFAULT_CONTEXT = 4096
COMNI_EXAMPLE_CONTEXT = 8192
N_LAYERS = 36
N_KV_HEADS = 8
HEAD_DIM = 128
PARAMS_B = 9.34
SPEECH_TOKEN_HZ = 25

# Table 1 ablation, explicit boundary, Listen-Speak control.
# These are the paper's raw table values. They are not on the usual 0–100 MMLU scale.
ABLATION = {
    1.0: {"advbench": 0.98, "alpaca_eval": 3.56, "ifeval": 0.29, "sdqa": 0.36, "mmlu": 0.65},
    0.2: {"advbench": 0.81, "alpaca_eval": 1.22, "ifeval": 0.10, "sdqa": 0.09, "mmlu": 0.45},
    0.1: {"advbench": 0.67, "alpaca_eval": 2.40, "ifeval": 0.10, "sdqa": 0.13, "mmlu": 0.32},
}

# Table 11. vLLM on one RTX 4090. TTFT uses 64 visual frames. Throughput is text-only.
VLLM_4090 = {
    "minicpm_bf16": {"tok_s": 154.3, "ttft_s": 0.59, "gb": 19.0},
    "minicpm_int4": {"tok_s": 212.3, "ttft_s": 0.58, "gb": 11.0},
    "qwen3_omni_bf16": {"tok_s": None, "ttft_s": None, "gb": None, "oom": True},
    "qwen3_omni_int4": {"tok_s": 147.8, "ttft_s": 0.98, "gb": 20.3},
}

# Table 12. Real-time factor. Below 1.0 means the stack keeps up with the stream.
RTF = {
    "pytorch_bf16_4090": {"rtf": None, "gb": None, "oom": True},
    "pytorch_int4_4090": {"rtf": 1.26, "gb": 14.0, "oom": False},
    "llamacpp_fp16_4090": {"rtf": 0.27, "gb": 19.0, "oom": False},
    "llamacpp_int4_4090": {"rtf": 0.21, "gb": 11.0, "oom": False},
    "pytorch_bf16_spark": {"rtf": 2.43, "gb": 26.0, "oom": False},
    "pytorch_int4_spark": {"rtf": 1.27, "gb": 14.0, "oom": False},
    "llamacpp_fp16_spark": {"rtf": 0.46, "gb": 19.0, "oom": False},
    "llamacpp_int4_spark": {"rtf": 0.20, "gb": 11.0, "oom": False},
}

# llama.cpp-omni README, RTX 4090, F16. First-audio pipeline, not the 1s chunk wait.
PIPELINE_TTFT_4090_MS = Cited(
    550.0,
    "ms",
    "llama.cpp-omni README, RTX 4090 F16",
    "Published upper bound on first audio. Component sketch sums to about 395ms before vocoder overlap.",
)
PREFILL_VISION_AUDIO_MS = 65.0
PREFILL_AUDIO_ONLY_MS = 21.0
LLM_MS_PER_TOKEN_4090 = 38.0
TTS_MS_PER_TOKEN_4090 = 8.5
TOKEN2WAV_RTF_4090 = 0.15

# llama.cpp-omni README, Apple M4 Max.
PIPELINE_TTFT_M4MAX_MS = Cited(
    650.0,
    "ms",
    "llama.cpp-omni README, M4 Max",
    "First audio upper bound. Token2Wav RTF is about 0.47 on that chip.",
)

# Table 10. Duplex interleaving costs English intelligibility.
SPEECH_WER = {
    "no_interleave_en": 2.70,
    "fixed_interleave_en": 2.38,
    "tail_en": 3.93,
    "no_interleave_zh_cer": 1.44,
    "fixed_interleave_zh_cer": 0.86,
    "tail_zh_cer": 1.04,
}

# Selected quality anchors, instruct mode, paper Tables 2, 4, 5, 7, 8.
QUALITY = {
    "opencompass": {"minicpm": 77.6, "gemini_25_flash": 78.5, "qwen3_omni": 75.7},
    "mmmu": {"minicpm": 67.6, "gemini_25_flash": 76.3},
    "hallusionbench": {"minicpm": 63.2, "gemini_25_flash": 59.1},
    "mmhal_hallrate": {"minicpm": 24.3, "gemini_25_flash": 23.9},
    "omnidocbench_en": {"minicpm": 0.109, "gemini_25_flash": 0.214},
    "librispeech_clean_wer": {"minicpm": 1.4, "qwen3_omni": 1.2},
    "wenetspeech_meeting_cer": {"minicpm": 5.7},
    "seedtts_en_wer": {"minicpm": 2.38, "cosyvoice2": 2.57, "qwen3_omni": 3.39},
    "seedtts_zh_cer": {"minicpm": 0.86, "cosyvoice2": 1.45},
    "longtts_en_wer": {"minicpm": 3.37, "cosyvoice2": 14.80, "qwen3_omni": 17.33},
    "omni_avg": {"minicpm": 68.5, "gemini_25_flash": 63.6, "qwen3_omni": 63.7},
    "livesports_win": {"minicpm": 54.4, "livecc": 41.5, "streamingvlm": 45.6},
}

LICENSE = "Apache-2.0"
PYTORCH_DEMO_VRAM_GB = 28
FULL_DUPLEX_MAC_NOTE = (
    "Official full-duplex omni streaming calls for an M4 Max with 24GB, "
    "or an NVIDIA GPU with 12GB for the quantized runtime. "
    "The PyTorch demo asks for 28GB."
)
