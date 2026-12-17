#!/usr/bin/env python3
"""Compatibility entry. The host check and the GPU run live in run_gpu_bench.py."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


TARGET = Path(__file__).with_name("run_gpu_bench.py")


if __name__ == "__main__":
    sys.argv[0] = str(TARGET)
    runpy.run_path(str(TARGET), run_name="__main__")
