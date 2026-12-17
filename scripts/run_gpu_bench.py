#!/usr/bin/env python3
"""Host check, synthetic fixture, and the optional weight run.

With no flags this writes results/gpu_bench.json and does not load a model.
On a machine that cannot run the weights, that file says so and points at
RUN_ON_GPU.md. Pass --run only on a listed host.

  python3 scripts/run_gpu_bench.py
  python3 scripts/run_gpu_bench.py --run --backend pytorch
  python3 scripts/run_gpu_bench.py --run --backend llamacpp --model-dir /path/to/gguf --binary /path/to/llama-omni-cli
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from livex_eval.fixture import write_session  # noqa: E402
from livex_eval.gates import summarize_rows  # noqa: E402
from livex_eval.gguf_layout import inspect  # noqa: E402
from livex_eval.host import assess  # noqa: E402


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _llamacpp(binary: Path, model_dir: Path, frame: Path) -> dict:
    layout = inspect(model_dir)
    out: dict = {"layout": layout, "commands": []}
    if not binary.is_file():
        out["error"] = f"binary not found: {binary}"
        return out
    help_run = subprocess.run(
        [str(binary), "--help"],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    help_text = (help_run.stdout or "") + (help_run.stderr or "")
    out["help_exit_code"] = help_run.returncode
    out["help_has_bench_vision"] = "--bench-vision" in help_text
    if layout["ready"] and out["help_has_bench_vision"]:
        llm = model_dir / layout["llm_files"][0]
        cmd = [str(binary), "-m", str(llm), "--bench-vision", str(frame)]
        bench = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=600)
        out["bench_vision_exit_code"] = bench.returncode
        out["bench_vision_tail"] = ((bench.stdout or "") + (bench.stderr or ""))[-4000:]
        out["commands"].append(cmd)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the host and optionally time MiniCPM-o 4.5")
    parser.add_argument("--run", action="store_true", help="Load weights. Refused when the host is not eligible.")
    parser.add_argument("--backend", choices=("pytorch", "llamacpp"), default="pytorch")
    parser.add_argument("--model", default="openbmb/MiniCPM-o-4_5")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--binary", type=Path, default=None)
    parser.add_argument("--seconds", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "gpu_bench.json")
    parser.add_argument("--fixture", type=Path, default=ROOT / "fixtures" / "synthetic")
    args = parser.parse_args(argv)

    host = assess()
    fixture = write_session(args.fixture, seconds=args.seconds)
    ref_wav = Path(fixture["ref_wav"])
    session_wav = Path(fixture["session_wav"])
    frames = [Path(item) for item in fixture["frames"]]
    recorded = dict(fixture)
    recorded["ref_wav"] = _rel(ref_wav)
    recorded["session_wav"] = _rel(session_wav)
    recorded["frames"] = [_rel(item) for item in frames]
    payload: dict = {
        "ran_model": False,
        "host": host,
        "fixture": recorded,
        "read": "RUN_ON_GPU.md",
    }

    if not args.run:
        payload["note"] = "Host check only. Pass --run on a machine listed in RUN_ON_GPU.md."
        _write(args.out, payload)
        print(host["reason"])
        print(f"wrote {args.out}")
        return 0

    if not host["can_run_weights"]:
        payload["error"] = host["reason"]
        _write(args.out, payload)
        print(host["reason"], file=sys.stderr)
        return 2

    if args.backend == "pytorch":
        if not host["can_run_pytorch_demo"]:
            payload["error"] = (
                "PyTorch duplex demo is specified for Linux with 28GB. "
                "This host can run llama.cpp-omni. Re-run with --backend llamacpp. "
                "Table 12: PyTorch BF16 OOMs on an RTX 4090, and PyTorch INT4 is RTF 1.26."
            )
            _write(args.out, payload)
            print(payload["error"], file=sys.stderr)
            return 2
        from livex_eval.pytorch_bench import run as run_pytorch

        rows = run_pytorch(args.model, ref_wav, session_wav, frames)
        payload["ran_model"] = True
        payload["backend"] = "pytorch"
        payload["model"] = args.model
        payload["summary"] = summarize_rows(rows)
        payload["note"] = (
            "PyTorch loop only. The pilot latency gate is llama.cpp-omni INT4, "
            "because Table 12 shows PyTorch INT4 at RTF 1.26 on an RTX 4090."
        )
    else:
        if args.model_dir is None or args.binary is None:
            payload["error"] = "llamacpp backend needs --model-dir and --binary"
            _write(args.out, payload)
            print(payload["error"], file=sys.stderr)
            return 2
        details = _llamacpp(args.binary, args.model_dir, frames[0])
        payload["backend"] = "llamacpp"
        payload["llamacpp"] = details
        payload["ran_model"] = "bench_vision_exit_code" in details and details["bench_vision_exit_code"] == 0
        payload["note"] = (
            "Documented llama.cpp-omni checks: GGUF layout, --help, and --bench-vision "
            "when that flag exists. Full duplex audio is the Comni demo in RUN_ON_GPU.md. "
            "Start the server with --ctx-size 40960. The CLI default of 4096 lasts under a minute."
        )

    _write(args.out, payload)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
