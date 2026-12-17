# Running the weights

The report's latency math does not come from a loaded model. This file is how to load one, and on which machine. `python3 scripts/run_gpu_bench.py` with no flags is safe everywhere: it records the host and writes a 16kHz fixture. It does not download weights.

## Which machine

| Host | Full-duplex weights | What to run |
| --- | --- | --- |
| Linux, NVIDIA, 12GB or more | llama.cpp-omni INT4 | The pilot path. Paper Table 12: RTF 0.21, 11GB, RTX 4090. |
| Linux, NVIDIA, 28GB or more | PyTorch duplex API | `scripts/run_gpu_bench.py --run --backend pytorch`. Official demo bar. |
| Linux, RTX 4090 24GB | llama.cpp only | Table 12: PyTorch BF16 OOMs here. PyTorch INT4 is RTF 1.26, slower than the stream. |
| Apple M4 Max, 24GB | llama.cpp-omni Metal | Model card's Apple full-duplex bar. |
| Base Apple M4, any RAM including 24GB | No | Not an M4 Max. Run the stdlib checks only. |

LiveX edge boxes in the GTC write-up are RTX 6000 class. That machine is the one that matters. A 4090 reproduces the paper's table.

## 1. Confirm the host

From this repo:

```bash
python3 scripts/run_gpu_bench.py
```

`results/gpu_bench.json` has `can_run_weights` and `can_run_pytorch_demo`. If both are false, stop. Do not install the GPU requirements on that machine.

The same command writes `fixtures/synthetic/`: `ref.wav`, `session.wav`, and one 448×448 PPM frame per second. Those files are a tone and a flat image, so the loop has legal input. They are not a visitor.

## 2. Pilot runtime: llama.cpp-omni

Weights, from the model card's GGUF repo `openbmb/MiniCPM-o-4_5-gguf`. The directory must look like this:

```text
MiniCPM-o-4_5-gguf/
  MiniCPM-o-4_5-Q4_K_M.gguf
  audio/MiniCPM-o-4_5-audio-F16.gguf
  tts/MiniCPM-o-4_5-tts-F16.gguf
  tts/MiniCPM-o-4_5-projector-F16.gguf
  vision/MiniCPM-o-4_5-vision-F16.gguf
  token2wav-gguf/encoder.gguf
  token2wav-gguf/flow_matching.gguf
  token2wav-gguf/flow_extra.gguf
  token2wav-gguf/hifigan2.gguf
  token2wav-gguf/prompt_cache.gguf
```

Build the engine the README in [OpenBMB/llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni) describes. That README's duplex web demo clones `https://github.com/tc-mb/llama.cpp-omni` at `feat/web-demo`, then [OpenBMB/MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) at branch `Comni`.

```bash
git clone https://github.com/tc-mb/llama.cpp-omni.git
cd llama.cpp-omni
git checkout feat/web-demo
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-omni-server --target llama-omni-cli -j
```

Check the GGUF tree and the vision bench from this repo. `--ctx-size` does not belong on the vision bench. It belongs on the server, below.

```bash
python3 scripts/run_gpu_bench.py --run --backend llamacpp \
  --model-dir /abs/path/to/MiniCPM-o-4_5-gguf \
  --binary /abs/path/to/llama.cpp-omni/build/bin/llama-omni-cli
```

The CLI default context is 4096 tokens. At 78 tokens/s that is 52.5 seconds, not the 8.75 minutes of the model maximum. A 5-minute speaking session needs at least 23,400 tokens. The documented CLI flag is:

```bash
./build/bin/llama-omni-cli \
  -m /abs/path/to/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf \
  --ref-audio fixtures/synthetic/ref.wav \
  --ctx-size 40960 \
  -ngl 99
```

For a person on camera, the Comni demo is the full duplex UI. In its `config.json` set `"backend": "cpp"`, point `llamacpp_root` and `model_dir` at the paths above, set `llm_model` to `MiniCPM-o-4_5-Q4_K_M.gguf`, and set `ctx_size` to `40960`. The example file ships 8192, which is 1.75 minutes. The README forwards that field to the server as `--ctx-size`. Then:

```bash
CUDA_VISIBLE_DEVICES=0 bash start_all.sh
```

Open `https://localhost:8040/` and accept the local certificate. Camera and mic stay blocked if you fall back to plain HTTP.

## 3. PyTorch loop, 28GB Linux only

This exercises the API published on the model card. It is not the latency gate.

```bash
python3 -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install -r requirements-gpu.txt
python3 scripts/run_gpu_bench.py --run --backend pytorch
```

The script feeds `fixtures/synthetic` through `streaming_prefill` and `streaming_generate`, one 1.0s chunk at a time, 448px, `max_slice_nums=1`. Results land in `results/gpu_bench.json`. `summary.keeps_realtime` is true only when every chunk finishes in under 1000ms. On a 4090 the paper says this PyTorch path does not.

## 4. What to bring back

- `results/gpu_bench.json`
- Whether `summary.keeps_realtime` was true, and on which GPU
- The `--ctx-size` the server actually used
- One duplex recording for the six gates in `REPORT.md` (barge-in duck, idle aisle, price lock, far sign, brand voice, two sessions)

The stdlib scorecard does not change when the weights run. It is the published-number model. The JSON above is the measurement that replaces the 1050ms sum.
