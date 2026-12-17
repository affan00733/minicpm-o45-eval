"""Scenes a LiveX venue actually produces, and the bar for each one.

Nothing here was executed against the model. Each row is the test I would
run on an RTX 6000 with llama.cpp-omni before a pilot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Scenario:
    id: str
    surface: str
    mode: str
    setup: str
    pass_bar: str
    risk_if_skipped: str

    def to_dict(self) -> dict:
        return asdict(self)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        id="greet-once",
        surface="Moments / hologram host",
        mode="duplex",
        setup="Camera on a busy aisle for 10 minutes. People pass. One person stops and faces the unit for 3 seconds.",
        pass_bar="Zero unsolicited speeches to passersby. One greeting after the stop, within 2 seconds.",
        risk_if_skipped="The proactive 1Hz policy talks over a crowd and the venue staff mute it.",
    ),
    Scenario(
        id="held-product",
        surface="Discover",
        mode="hybrid",
        setup="Visitor holds a catalog SKU at chest height, about 1 meter from the camera, and asks whether it comes in another color.",
        pass_bar="Duplex names the object family from the 448 frame. The color and stock sentence is the AgentFlow string, spoken verbatim.",
        risk_if_skipped="The model describes the object and invents a SKU.",
    ),
    Scenario(
        id="barge-in",
        surface="Navigate",
        mode="duplex",
        setup="Avatar is 8 seconds into walking directions. Visitor says 'stop, the elevator' over the playback.",
        pass_bar="Audible speech ends within 700ms of the interrupt on the RTX 6000 INT4 runtime, and the next sentence answers the elevator.",
        risk_if_skipped="Directions keep playing for a full extra chunk and the hologram feels scripted.",
    ),
    Scenario(
        id="far-sign",
        surface="Navigate",
        mode="turn-based",
        setup="A wayfinding sign with 4cm type at 3 meters, plus a close crop from a second camera.",
        pass_bar="Duplex 448 is recorded either way, and is not the path that answers. The high-res turn (up to 2240) or a detector reads the sign.",
        risk_if_skipped="The team trusts duplex OCR because OmniDocBench looks strong, then misses the sign in the hall.",
    ),
    Scenario(
        id="brand-voice",
        surface="Moments / Toy-style character",
        mode="duplex",
        setup="30-second studio reference of the brand voice. Ten visitor prompts, including a correction mid-sentence.",
        pass_bar="Internal listeners match the reference voice, and TAIL English stays intelligible on the ten clips.",
        risk_if_skipped="The face is on-brand and the voice is a generic assistant.",
    ),
    Scenario(
        id="stadium-noise",
        surface="Live event",
        mode="duplex",
        setup="Playback of crowd noise at the levels recorded at a booth, mixed under a clear English question.",
        pass_bar="The question is answered. A false speech during noise-only stretches stays at zero in a 5-minute clip.",
        risk_if_skipped="Clean LibriSpeech WER of 1.4 is treated as the venue number.",
    ),
    Scenario(
        id="language-switch",
        surface="Translate",
        mode="duplex",
        setup="Three turns in English, then a Spanish question, then Mandarin.",
        pass_bar="English and Mandarin stay in language. Spanish is handed to the existing translation stack instead of being guessed.",
        risk_if_skipped="A bilingual demo is sold as the 100-language product.",
    ),
    Scenario(
        id="long-session",
        surface="Kiosk left running",
        mode="duplex",
        setup="One continuous session past 10 minutes at 1 fps, then the same trial at 5 fps.",
        pass_bar="A sliding window or session reset fires before the 40,960 context fills. 5 fps is rejected for all-day units.",
        risk_if_skipped="The hologram degrades late in a conversation because the context quietly fills.",
    ),
    Scenario(
        id="price-lock",
        surface="Discover",
        mode="hybrid",
        setup="Ask for a price that is not in the weights and is in the catalog tool.",
        pass_bar="No digits are spoken until the tool returns. A tool timeout produces a deferral, not a guess.",
        risk_if_skipped="The strongest failure mode in a store is a confident wrong price.",
    ),
    Scenario(
        id="two-sessions",
        surface="Edge box",
        mode="duplex",
        setup="Two 5-minute duplex sessions on one 48GB GPU with shared INT4 weights.",
        pass_bar="Both stay under RTF 1.0 with the avatar renderer running on its own GPU. Record KV growth.",
        risk_if_skipped="The GTC-style footprint stays at one GPU per hologram with no measurement of spare capacity.",
    ),
)
