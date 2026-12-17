"""Which machines can load MiniCPM-o 4.5, from the published requirements.

Full-duplex omni on Apple Silicon is specified for an M4 Max with 24GB.
The quantized NVIDIA runtime is specified from 12GB. The PyTorch demo asks
for Linux and 28GB. A base M4, including one with 24GB, is outside that list.
"""

from __future__ import annotations

import platform
import shutil
import subprocess


LLAMACPP_MIN_VRAM_GB = 12.0
PYTORCH_DEMO_VRAM_GB = 28.0
APPLE_FULL_DUPLEX_MIN_GB = 24.0


def _mem_gb() -> float | None:
    if platform.system() != "Darwin":
        try:
            pages = int(subprocess.check_output(["getconf", "_PHYS_PAGES"], text=True).strip())
            page = int(subprocess.check_output(["getconf", "PAGE_SIZE"], text=True).strip())
            return round(pages * page / (1024 ** 3), 1)
        except (OSError, subprocess.CalledProcessError, ValueError):
            return None
    try:
        raw = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return round(int(raw) / (1024 ** 3), 1)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def _apple_chip() -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _nvidia() -> tuple[str | None, float | None]:
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None, None
    try:
        raw = subprocess.check_output(
            [binary, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        return None, None
    if not raw:
        return None, None
    name, mem = (part.strip() for part in raw[0].split(",", 1))
    try:
        vram = round(float(mem) / 1024.0, 1)
    except ValueError:
        vram = None
    return name, vram


def collect() -> dict:
    gpu_name, vram = _nvidia()
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "chip": _apple_chip(),
        "mem_gb": _mem_gb(),
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "gpu_name": gpu_name,
        "vram_gb": vram,
    }


def _apple_full_duplex(info: dict) -> bool:
    chip = info.get("chip") or ""
    mem = info.get("mem_gb") or 0
    # Model card: M4 Max with at least 24GB for full-duplex omni. "M4" alone is not Max.
    return "Max" in chip and mem >= APPLE_FULL_DUPLEX_MIN_GB


def assess(info: dict | None = None) -> dict:
    facts = collect() if info is None else dict(info)
    vram = facts.get("vram_gb") or 0
    nvidia = bool(facts.get("nvidia_smi")) and vram >= LLAMACPP_MIN_VRAM_GB
    apple = _apple_full_duplex(facts)
    pytorch = facts.get("system") == "Linux" and vram >= PYTORCH_DEMO_VRAM_GB
    if nvidia:
        reason = (
            f"{facts.get('gpu_name') or 'NVIDIA GPU'} has {vram}GB. "
            "llama.cpp-omni INT4 is the runtime to time. "
            "PyTorch BF16 on a 24GB card OOMs in the paper's Table 12."
        )
    elif apple:
        reason = (
            f"{facts.get('chip')} with {facts.get('mem_gb')}GB meets the model card's "
            "Apple full-duplex bar (M4 Max, 24GB) via llama.cpp-omni Metal."
        )
    elif facts.get("system") == "Darwin":
        reason = (
            f"This Mac is {facts.get('chip') or 'Apple Silicon'} with {facts.get('mem_gb')}GB. "
            "Full-duplex omni on Apple Silicon is specified for an M4 Max with 24GB. "
            "Run the weights on Linux with an NVIDIA GPU of at least 12GB, "
            "or on an M4 Max."
        )
    else:
        reason = (
            "No NVIDIA GPU with at least 12GB was detected. "
            "The stdlib evaluation still runs. The weights do not."
        )
    facts.update(
        {
            "can_run_llamacpp": nvidia or apple,
            "can_run_pytorch_demo": pytorch,
            "can_run_weights": nvidia or apple,
            "reason": reason,
        }
    )
    return facts
