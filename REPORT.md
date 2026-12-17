# MiniCPM-o 4.5 for a LiveX avatar that can see

Mohammed Afaan Ansari  
December 16, 2026

**Decision: pilot it as the see / listen / speak layer. Leave the face, the facts, and the 200ms budget where they are.**

MiniCPM-o 4.5 is the first open model I would actually put next to a LiveX hologram. It watches, listens, and talks at the same time, the weights are Apache-2.0, and the quantized runtime fits in 11GB with a real-time factor of 0.21 on an RTX 4090. That is the right shape for an edge box that already sits beside the avatar.

Three other jobs stay where they are. The current renderer keeps the face. AgentFlow keeps prices and tools. The sub-200ms budget stays on animation and on ducking the speaker, because the duplex clock is one second. The pilot wires the model around those three.

Overall fit on the rubric below is **3.06 / 5**, which clears a pilot and misses a default-on deployment.

## What the avatar stack actually needs

LiveX avatars already have a face. Talking-head, audio-driven lip-sync, and the hologram units at GTC are a rendering problem, and the AI Engineer role puts a sub-200ms end-to-end budget on that path. MiniCPM-o 4.5 outputs text and a waveform. The current renderer should keep driving the mouth from that waveform.

The open question in the assignment is the other direction: the avatar should see the person in front of it, and it should do that while the conversation is still going. Today that usually means a turn boundary. The camera is off, or frozen, for as long as the model is speaking. A visitor who holds up a shoe, frowns, or talks over the directions is invisible until the utterance ends.

The products that feel this first are Moments and a hologram host, then Discover once a catalog tool is in the loop, then Navigate for anything close to the camera. Translate stays on the existing language stack. The speech path here is English and Chinese.

## What I evaluated, and what I left for a GPU

This write-up uses the MiniCPM-o 4.5 technical report (arXiv:2604.27393), the model card, and the published llama.cpp-omni stage times. The repository recomputes the latency budget, the context lifetime, and the weighted score from those citations. Nine tests lock the arithmetic.

I did not execute the weights. This machine is a base Apple M4 with 24GB. Official full-duplex omni streaming asks for an M4 Max at 24GB, or an NVIDIA GPU; the PyTorch demo asks for 28GB. A laptop timing number would not be the number an RTX 6000 sees, so I did not produce one. `RUN_ON_GPU.md` is the procedure for those machines, and `scripts/run_gpu_bench.py` refuses to load weights when the host is outside that list. The 1.05 second figure below is a sum of two published delays. The pilot replaces that sum with a stopwatch.

## How duplex actually works

The checkpoint is 9.34B parameters, end to end.

| Piece | Role in a live session |
| --- | --- |
| SigLIP, 0.4B | One 448×448 slice in duplex, resampled to 64 tokens. Turn-based mode can go to 2240×2240. |
| Whisper Medium encoder | 10 audio tokens per second after a 5× pool. |
| Qwen3-8B | Text only, about 3–4 tokens per second while speaking. Speech tokens never enter this loop, which is why the language model stays small and fast. |
| Speech decoder, ~0.3B, plus a flow-matching vocoder | 25 speech tokens per second, then a 24kHz waveform. A reference clip sets the voice. |

Omni-Flow lines the camera, the mic, and the model's own output up on one clock. Each chunk is a group `[vision, audio, output]`. If the model should stay quiet, the output is a single listen token. Listen-Speak, the variant they kept, predicts that control bit before it predicts words. The ablation that picked the chunk length is the most important table in the paper for us:

| Chunk | MMLU | IFEval | SDQA | AdvBench | AlpacaEval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.0s, explicit, Listen-Speak | 0.65 | 0.29 | 0.36 | 0.98 | 3.56 |
| 0.2s | 0.45 | 0.10 | 0.09 | 0.81 | 1.22 |
| 0.1s | 0.32 | 0.10 | 0.13 | 0.67 | 2.40 |

These are the paper's raw table values, not the usual 0–100 MMLU scale. The direction is what matters. Cutting the chunk from 1.0s to 0.2s drops MMLU by 31% relative and IFEval by 66% relative. AlpacaEval is not perfectly monotone at 0.1s, and it is still far below the 1.0s run. The authors' own conclusion is that 1.0s is the operating point. I would not retrain the clock to chase 200ms. The quality falls off before the latency arrives.

Time-Aligned Interleaving (TAIL) is the other duplex tax. It keeps the spoken words from drifting ahead of the scene, which is what we want when someone changes their mind mid-sentence. On English WER it costs 2.38 → 3.93 against their own fixed interleave. Duplex speech is worse than turn-based speech from the same model. Long answers should be short on purpose.

## Latency, against the budget LiveX already published

Two delays stack, and only one of them is in the usual TTFT number.

1. The model decides and consumes media in 1.0s chunks. A phrase that ends just after a boundary waits almost a full second to be seen. The average wait is 500ms.
2. llama.cpp-omni's published first-audio bound on an RTX 4090, F16, is under 550ms. Their stage sketch for that machine is about 65ms of vision+audio prefill, 115ms for the first few text tokens, and 215ms for the first 25 speech tokens: **395ms** of work, with the vocoder overlapping, under a **550ms** headline.

| Path | First audio |
| --- | --- |
| Duplex, average, RTX 4090 published pipeline | 550 + 500 = **1050ms** |
| Duplex, unlucky chunk boundary | 550 + 1000 = **1550ms** |
| Same sum on the published M4 Max pipeline (650ms) | **1150ms** average |
| Turn-based sketch, audio-only prefill, no chunk wait | **351ms** of the same stages |
| LiveX serving target on the avatar role | **200ms** |

1050 / 200 = 5.25. The conversational layer misses that target by a wide margin, on paper, before a measurement on LiveX hardware. Turn-based is closer and still does not clear 200ms, and the 351ms sketch leaves the vocoder out, so I treat it as a floor.

The 200ms should be spent on the face and on stopping the audio, which we control:

- A lightweight activity detector ducks the speaker buffer as soon as the visitor talks. The mouth stops because the waveform stopped. Target under 200ms, on the audio graph, independent of the model.
- The hologram drops into a listening pose on that same signal, so the wait for the next sentence is visible and intentional.
- MiniCPM's listen bit, on the 1Hz clock, chooses what the next sentence is. Architectural bound on that decision is about 1–2 seconds, because TAIL may already have queued a chunk of speech and the interrupt arrives somewhere inside the current window.

That split is the difference between a hologram that feels frozen and a hologram that feels like it yielded the floor. I would not block the duck on the model's listen token.

## Where the published quality is enough

Instruct-mode anchors, from the paper. Omni average is the half-duplex audio-video suite (Daily-Omni through Video-MME-Short).

| Check | MiniCPM-o 4.5 | Reference |
| --- | ---: | --- |
| OpenCompass | 77.6 | Gemini 2.5 Flash 78.5, Qwen3-Omni 75.7 |
| Omni average | 68.5 | Gemini 2.5 Flash 63.6, Qwen3-Omni 63.7 |
| LiveSports-3K-CC | 54.4 | LiveCC 41.5, StreamingVLM 45.6 |
| HallusionBench, higher better | 63.2 | Gemini 2.5 Flash 59.1 |
| MMHal hallucination rate, lower better | 24.3 | Gemini 2.5 Flash 23.9 |
| LibriSpeech test-clean WER | 1.4 | Qwen3-Omni 1.2 |
| Seed-TTS English WER | 2.38 | CosyVoice2 2.57, Qwen3-Omni 3.39 |
| Long-form English WER | 3.37 | CosyVoice2 14.80, Qwen3-Omni 17.33 |
| MMMU | 67.6 | Gemini 2.5 Flash 76.3 |

Vision at this size is in the Gemini 2.5 Flash band on the broad suites, with a real gap on MMMU. Hallucination on images is in the same range as Gemini, which matters once the model is describing a person. Long English speech is the clearest win over both CosyVoice2 and Qwen3-Omni, and a reference clip clones the voice. That is the feature a branded host actually needs.

LiveSports is the one full-duplex vision number, and it is audio-free commentary. It supports "can talk about a changing scene." It does not measure "can see a visitor at a kiosk."

Qwen3-Omni-30B-A3B is the other open model one would reach for. On one RTX 4090 in vLLM it OOMs in BF16. In INT4 it uses about 20GB, 148 tokens/s, and 0.98s to the first token on a 64-frame prefill. MiniCPM-o in INT4 uses 11GB, 212 tokens/s, and 0.58s on that same prefill. For an edge hologram, the smaller model is ahead on the omni average and on the memory that decides whether the box boots.

## Where a venue breaks it

**Facts.** Duplex mode generates speech. It does not call a catalog, a map, or a ticket API. Speech Web Questions is a published weak spot relative to the larger omni model (70.2 vs 74.9). A Discover avatar that names a color from the camera and then invents a price is a failed pilot even if the voice is perfect. AgentFlow keeps every number. MiniCPM is allowed to speak the string the tool returned, and a timeout becomes "let me check" with no digits.

**Resolution while talking.** Duplex is locked at 448. A face and a product at arm's length survive that. A wayfinding sign at three meters does not, even though turn-based OmniDocBench looks excellent (English edit distance 0.109 vs 0.214 for Gemini 2.5 Flash). High-res reading stays a turn-based or detector path. I would not let the duplex stream answer signage.

**Noise and language.** Clean LibriSpeech at 1.4 WER is not a stadium. WenetSpeech meeting CER is 5.7 on Chinese, which is the closest published stress test and is still not crowd noise under a booth. Speech conversation on the model card is English and Chinese, with strong en↔zh translation and a stated failure of mixing the two while streaming. Spanish, and the rest of Translate, stays on the current stack. The paper lists that mixing, and occasional mispronunciation in streaming mode, as an open limitation.

**Proactive speech.** The 1Hz listen/speak bit can talk first. Moments wants that. An aisle of people who did not stop does not. The behavior is described by the authors as still simple. The pilot treats an unsolicited sentence as a bug unless a person has faced the unit.

**Session length.** At the duplex resolution, one frame per chunk, the backbone grows by 64 visual tokens + 10 audio tokens + about 4 text tokens = **78 tokens per second**. The model maximum is 40,960, so a speaking session can last 40,960 / 78 = **525 seconds, 8.75 minutes**, if the process is actually given that window. KV for the Qwen3-8B layout (36 layers, 8 KV heads, 128 dim, bf16) is 147,456 bytes per token, about **658MB per minute**. Five minutes is **3.2GB** of KV, and it needs at least 78 × 300 = **23,400** context tokens.

The llama.cpp-omni CLI default is `--ctx-size 4096`, which at this rate lasts **52.5 seconds**. The Comni demo example sets 8192, **1.75 minutes**. Either one drops a kiosk visit on the floor. The pilot starts the server at `--ctx-size 40960` and still resets before the window fills. Boundary tokens add a small extra per chunk, so 8.75 minutes is the long side.

At 5 fps the same maximum lasts **2.0 minutes**. All-day kiosks should run at 1 fps. Higher frame rate is a demo setting.

**Which runtime.** On the paper's Table 12, PyTorch INT4 on an RTX 4090 has real-time factor **1.26**. That is slower than the stream, and the official demo asks for 28GB and pins one GPU per session. PyTorch BF16 on that 4090 OOMs. llama.cpp-omni INT4 on the same GPU is RTF **0.21** in **11GB**. The pilot runs the C++ runtime. RTF 0.21 means one second of a single stream finished in 0.21s. It is spare time on that stream, not a measured count of concurrent sessions. A 48GB edge GPU can hold the 11GB weights and more than one 3.2GB cache. That is memory capacity. Gate 6 is the throughput measurement.

RTX 6000-class edge GPUs and A100 cloud GPUs, which LiveX has already described for hologram deployments, both clear the 11GB weight. The avatar renderer stays on its own GPU so a duplex prefill cannot hitch a lip-sync frame.

## How I would wire one pilot

```
camera + mic
    │
    ├─ activity detector ── duck playback, start listening pose   (<200ms)
    │
    ├─ MiniCPM-o 4.5 duplex, llama.cpp-omni INT4, 1 fps, 448
    │     system prompt: character, "speak only after a person engages"
    │     reference audio: brand voice
    │     emits text + 24kHz speech + listen/speak
    │
    ├─ if the turn needs a price, a map, stock, or another language
    │     AgentFlow + retrieval + tools
    │     MiniCPM speaks the returned line, or stays on listen
    │
    └─ existing renderer
          mouth from the waveform
          its own GPU
```

Hot-switching to turn-based mode is already in the model: the demo claims the two modes share one instance. I would use that for a high-res still when Navigate needs a sign, then return to duplex. I would keep the system prompt short. Duplex has little token budget per second, and a long policy prompt fights the 1Hz control bit.

Voice cloning is in scope for a character host. Identity of a real person is a legal review, not a model feature, and I would pilot on a licensed or original character voice.

## Pilot gates

Ten scenes are encoded in `livex_eval/scenarios.py`. Six of them are the go/no-go, all on llama.cpp-omni INT4, avatar renderer on a second GPU:

1. **Barge-in.** Eight seconds of directions, visitor talks over them. Audible speech ends within 700ms because the buffer was flushed, and the next sentence is about what they actually asked. The 700ms is a product bar. The model's own decision is allowed to land on the following chunk.
2. **Idle aisle.** Ten minutes, people passing, one person stops and faces the unit. No speech to passersby. One greeting after the stop, inside 2 seconds.
3. **Held product.** Names the object family from the 448 frame. Color, stock, and price are the tool string, spoken as given. A tool timeout produces no digits.
4. **Far sign.** Duplex is logged and is not the path that reads it. The 2240 turn, or a detector, is.
5. **Brand voice.** Ten prompts on a 30-second reference, including a correction. Intelligible English under TAIL, voice matched by an internal listen.
6. **Two sessions.** Two 5-minute duplex sessions on one 48GB GPU, RTF staying under 1. Record KV. This is the measurement that replaces the memory sketch.

Crowd-noise playback and a Spanish handoff are in the same list. They inform the pilot. They do not block a Moments host that is English-only and indoors.

## Rubric

Scores are my judgment, 1 to 5. Weights sum to 1. `livex_eval/scorecard.py` is the source.

| Criterion | Weight | Score | Weighted |
| --- | ---: | ---: | ---: |
| See the visitor while talking | 0.15 | 3.4 | 0.510 |
| Duplex and interruption | 0.15 | 3.4 | 0.510 |
| Latency versus the 200ms bar | 0.16 | 2.3 | 0.368 |
| Voice and a clonable brand voice | 0.12 | 3.7 | 0.444 |
| Handoff to the current renderer | 0.08 | 4.5 | 0.360 |
| Grounded prices, stock, maps | 0.14 | 2.0 | 0.280 |
| Venue languages | 0.08 | 2.4 | 0.192 |
| NVIDIA edge deploy and license | 0.07 | 3.6 | 0.252 |
| Speaks first only when engaged | 0.05 | 2.8 | 0.140 |
| **Total** | **1.00** |  | **3.06** |

3.0 is the pilot line I set before looking at the total. 4.2 would have been "turn it on as the conversational layer." Latency and grounding are what hold it under that line. The renderer handoff and the speech quality are what make the pilot worth the engineering time.

## Recommendation

Ship a single English Moments or hologram-host pilot on llama.cpp-omni INT4. The model sees, listens, clones the character voice, and yields the floor through an audio duck we control. AgentFlow speaks every fact. The existing renderer owns the face and the 200ms. Duplex stays at 1 fps and 448, the server is started with `--ctx-size 40960`, and the session resets before that window fills.

Expand only after the six gates above are measured on the edge GPU. A failure on barge-in ducking or on price lock stops the pilot. A failure on far-sign duplex does not, because that path should never have been duplex.

I would not adopt it as the general brain of Navigate, Discover, or Translate. I would also not wait for a model with a 200ms duplex clock before letting an avatar see the person in front of it. This one can do that job on hardware LiveX already fields, if the jobs around it stay put.

## Sources

- MiniCPM-o 4.5 technical report, arXiv:2604.27393. Tables 1, 2, 5, 7, 8, 10, 11, 12, and Appendix A. https://arxiv.org/abs/2604.27393
- Model card, including license, duplex resolution behavior, and the English/Chinese speech path. https://huggingface.co/openbmb/MiniCPM-o-4_5
- llama.cpp-omni runtime notes: first-audio bounds, stage times, INT4 memory. https://github.com/openbmb/llama.cpp-omni
- PyTorch demo hardware bar (28GB, one GPU per worker). https://github.com/OpenBMB/MiniCPM-o-Demo
- LiveX product surfaces and the GTC hologram stack (A100 cloud, RTX 6000 edge, TensorRT, Triton, NIM). https://livex.ai/ and https://livex.ai/insights/livex-ai-powers-jensen-huang-holograms-at-gtc
- Sub-200ms serving target from the LiveX AI Engineer role. https://livex.ai/careers/ai-engineer
- AgentFlow as the orchestration layer in LiveX's Google Cloud architecture note. https://cloud.google.com/blog/products/ai-machine-learning/how-ai-can-scale-customer-experience-online-and-irl
