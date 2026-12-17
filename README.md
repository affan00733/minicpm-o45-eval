# MiniCPM-o 4.5 for LiveX conversational avatars

Evaluation of [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5) as the see / listen / speak layer for a LiveX real-time avatar.

The written report is [REPORT.md](REPORT.md). Read that first. The decision is a pilot: duplex perception and a cloned voice on llama.cpp-omni INT4, with AgentFlow owning facts and the existing renderer owning the face.

How to load the weights, and which machines can, is [RUN_ON_GPU.md](RUN_ON_GPU.md). A base Apple M4 cannot. The script checks the host and exits before any download.

## Reproduce the published-number model

Python 3.10+ standard library only.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
PYTHONPATH=src python3 -m livex_eval.run
python3 scripts/run_gpu_bench.py
```

`livex_eval.run` writes `results/eval_results.json` (latency budget, context windows, score). `run_gpu_bench.py` writes `results/gpu_bench.json` and a synthetic 16kHz fixture. Neither command downloads or executes the weights.

## On a GPU machine

Follow [RUN_ON_GPU.md](RUN_ON_GPU.md). Short form, after the GGUF files and `llama-omni-cli` exist:

```bash
python3 scripts/run_gpu_bench.py --run --backend llamacpp \
  --model-dir /abs/path/to/MiniCPM-o-4_5-gguf \
  --binary /abs/path/to/llama.cpp-omni/build/bin/llama-omni-cli
```

PyTorch duplex (`--run --backend pytorch`) is limited to Linux with 28GB, and the paper's Table 12 says that path misses realtime on an RTX 4090. The pilot gate is llama.cpp-omni INT4, started with `--ctx-size 40960`. The CLI default of 4096 lasts 52.5 seconds at the duplex token rate.
