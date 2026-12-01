"""Baseline TTS: Piper.

Piper ships one small voice model per language/locale (e.g. fr_FR-siwis-medium),
which is exactly the "download what you need" distribution model this app wants
for MT too. Voice names per launch pair are in configs/pairs/*.yaml.

TODO: pin down the exact piper-tts python API (this wraps the CLI/ONNX runtime
underneath) once the baseline implementation pass starts — interface below is
the stable contract other stages depend on regardless of that detail.
"""

import numpy as np

from pipeline.interfaces import TTSModel


class PiperTts(TTSModel):
    def __init__(self, voice_by_lang: dict[str, str]):
        """voice_by_lang: e.g. {"fr": "fr_FR-siwis-medium", "en": "en_US-amy-medium"}"""
        self.voice_by_lang = voice_by_lang

    def synthesize(self, text: str, lang: str) -> np.ndarray:
        raise NotImplementedError("Wire up piper-tts voice loading during baseline implementation.")
