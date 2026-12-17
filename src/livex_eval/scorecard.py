"""Product-fit rubric for a LiveX avatar that can see the visitor.

Scores are engineering judgments on a 1–5 scale. Weights sum to 1.
The code only makes the weighting reproducible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Criterion:
    key: str
    name: str
    weight: float
    score: float
    rationale: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["weighted"] = round(self.weight * self.score, 3)
        return data


# Order is the order they appear in the report.
CRITERIA: tuple[Criterion, ...] = (
    Criterion(
        key="vision",
        name="See the visitor and the scene while talking",
        weight=0.15,
        score=3.4,
        rationale=(
            "Turn-based vision is near Gemini 2.5 Flash (OpenCompass 77.6 vs 78.5) "
            "and leads the published omni average (68.5 vs 63.6). Duplex vision is "
            "capped at 448px, and the only full-duplex vision number is LiveSports-3K-CC "
            "(54.4 vs 41.5 LiveCC). A close kiosk camera can use 448. A sign across a hall cannot."
        ),
    ),
    Criterion(
        key="duplex",
        name="Listen while speaking, and stop when interrupted",
        weight=0.15,
        score=3.4,
        rationale=(
            "Omni-Flow keeps mic and camera live during speech and does not need an "
            "external VAD to take the turn. The speak-or-listen bit is 1Hz, so a "
            "barge-in still waits on the order of 1–2 seconds. The mechanism fits a "
            "hologram. The clock is slow for a snappy interruption."
        ),
    ),
    Criterion(
        key="latency",
        name="Time to first audio against the LiveX serving bar",
        weight=0.16,
        score=2.3,
        rationale=(
            "LiveX's AI Engineer role targets sub-200ms end-to-end serving. "
            "Published first audio on an RTX 4090 is under 550ms, and the 1.0s chunk "
            "adds another 500ms on average. Mean time to first words is about 1.05s. "
            "Shrinking the chunk to chase 200ms is the setting the paper's ablation rejects."
        ),
    ),
    Criterion(
        key="speech",
        name="Voice quality and a clonable brand voice",
        weight=0.12,
        score=3.7,
        rationale=(
            "Seed-TTS and long-form English are ahead of CosyVoice2 and Qwen3-Omni, "
            "and a reference clip sets the voice. That matches a branded hologram. "
            "TAIL, which duplex actually uses, raises English WER from 2.38 to 3.93, "
            "and the paper reports occasional mispronunciation and English/Chinese mixing."
        ),
    ),
    Criterion(
        key="renderer",
        name="Handoff to the existing face and body renderer",
        weight=0.08,
        score=4.5,
        rationale=(
            "The model emits text plus a 24kHz waveform. LiveX already drives "
            "lip-sync from audio. MiniCPM-o does not replace talking-head, Gaussian "
            "splat, or hologram rendering, and it does not need to."
        ),
    ),
    Criterion(
        key="grounding",
        name="Prices, inventory, maps, and other grounded answers",
        weight=0.14,
        score=2.0,
        rationale=(
            "Duplex generation has no tool channel. Speech Web Questions still trails "
            "a larger omni model. A venue avatar that invents a price is a failed demo. "
            "Factual turns have to be owned by AgentFlow and retrieval, with this model "
            "speaking the grounded line."
        ),
    ),
    Criterion(
        key="languages",
        name="Languages a public venue actually hears",
        weight=0.08,
        score=2.4,
        rationale=(
            "Vision covers 30+ languages and en↔zh speech translation is strong. "
            "The speech conversation path is documented as English and Chinese. "
            "LiveX Translate is a product. This model cannot be that product alone."
        ),
    ),
    Criterion(
        key="deploy",
        name="Runs on the NVIDIA machines LiveX already fields",
        weight=0.07,
        score=3.6,
        rationale=(
            "Apache-2.0. llama.cpp-omni INT4 holds realtime at RTF 0.21 in 11GB on "
            "an RTX 4090, which fits an RTX 6000 edge box beside the avatar. "
            "PyTorch INT4 is RTF 1.26 and the demo asks for 28GB. The serving path "
            "is the C++ runtime, not a stock NIM container."
        ),
    ),
    Criterion(
        key="proactive",
        name="Speaks first only when a visitor has actually engaged",
        weight=0.05,
        score=2.8,
        rationale=(
            "Proactive comments are a real duplex behavior, which retail and Moments "
            "want. The paper calls that behavior simple. An always-on hologram that "
            "talks to every passerby will be turned down. The decision needs a "
            "product gate in front of the 1Hz speak bit."
        ),
    ),
)


def weight_sum() -> float:
    return round(sum(item.weight for item in CRITERIA), 6)


def overall() -> float:
    return round(sum(item.weight * item.score for item in CRITERIA), 2)


def verdict(score: float | None = None) -> str:
    value = overall() if score is None else score
    if value >= 4.2:
        return "adopt"
    if value >= 3.0:
        return "pilot"
    return "reject"


def verdict_line() -> str:
    labels = {
        "adopt": "Adopt as the conversational layer",
        "pilot": "Pilot as the see/listen/speak layer, under AgentFlow",
        "reject": "Do not pilot",
    }
    return labels[verdict()]
