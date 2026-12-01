"""Contracts each pipeline stage implements.

These exist so the MT stage can be swapped (baseline NLLB today, a Mamba-based
model or a distilled per-pair model later) without touching ASR, TTS, or the
orchestrator. Any new implementation of a stage — baseline or research —
should subclass the matching interface here rather than being called directly.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass
class TranscriptSegment:
    text: str
    start_s: float
    end_s: float
    is_final: bool


class ASRModel(ABC):
    """Audio in, transcript segments out."""

    @abstractmethod
    def transcribe_stream(self, audio_chunks: Iterator[np.ndarray]) -> Iterator[TranscriptSegment]:
        ...


class MTModel(ABC):
    """Text in one language, text in another."""

    @abstractmethod
    def translate(self, text: str, src_lang: str, tgt_lang: str) -> str:
        ...


class TTSModel(ABC):
    """Text in, audio samples out."""

    @abstractmethod
    def synthesize(self, text: str, lang: str) -> np.ndarray:
        ...
