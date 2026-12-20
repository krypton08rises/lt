"""Baseline ASR: distil-whisper via faster-whisper (CTranslate2 runtime).

TODO: transcribe_stream currently transcribes one full chunk at a time. Real
streaming needs a VAD/chunking strategy in pipeline/stream/ feeding this in
small windows with partial-result handling.
"""

from typing import Iterator

import numpy as np
from faster_whisper import WhisperModel

from pipeline.interfaces import ASRModel, TranscriptSegment

DEFAULT_MODEL = "distil-large-v3"


class WhisperAsr(ASRModel):
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cuda",
        compute_type: str = "float16",
        language: str = "en",
    ):
        self.model = WhisperModel(model_name, device=device, compute_type=compute_type)

    def transcribe_stream(
        self, audio_chunks: Iterator[np.ndarray], language: str
    ) -> Iterator[TranscriptSegment]:
        for chunk in audio_chunks:
            segments, _info = self.model.transcribe(chunk, language=language)
            for seg in segments:
                yield TranscriptSegment(
                    text=seg.text,
                    start_s=seg.start,
                    end_s=seg.end,
                    is_final=True,
                )

    def transcribe(self, audio: np.ndarray, language: str) -> str:
        segments, _info = self.model.transcribe(audio, language=language, beam_size=5)
        return " ".join(seg.text for seg in segments).strip()
