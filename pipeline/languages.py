from dataclasses import dataclass
from typing import Protocol, Iterator, Literal
import numpy as np


WhisperCapabilities = Literal["unicode", "script", "numbers", "tts_model", "digits", "punctuation"]


@dataclass(frozen=True)
class Language:
    name: str 
    whisper_code: str 
    # iso_639_1: str          # e.g., "en", "fr"
    # bcp_47: str             # e.g., "en-GB", "fr-FR"
    # whisper_token: str      # e.g., "<|en|>"
    # phonemizer_lang: str    # e.g., "en-gb"
    # sample_rate: int = 16000
    capabilities: list[WhisperCapabilities] | None = None

    @classmethod
    def prefer_cer(cls) -> bool:
        """
        Returns True if the language typically prefers character error rate (CER) over word error rate (L).
        """
        return cls in {cls.ZH, cls.JA, cls.TH}  # Example for Chinese, Japanese, Thai

# Independent task interfaces (Protocols avoid rigid inheritance trees)
class ASRModel(Protocol):
    def transcribe(self, audio: np.ndarray, lang: Language) -> str: ...
    def stream_transcribe(self, chunks: Iterator[np.ndarray], lang: Language) -> Iterator[str]: ...

class MTModel(Protocol):
    def translate(self, text: str, src: Language, tgt: Language) -> str: ...

class TTSModel(Protocol):
    def synthesize(self, text: str, lang: Language) -> np.ndarray: ...


# LANGUAGE