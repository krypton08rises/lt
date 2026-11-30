"""Chains ASR -> MT -> TTS for one configured language pair.

TODO: this is a placeholder for the streaming orchestration (VAD, chunk sizing,
partial-vs-final handling, latency budget per stage). Fill in once the baseline
stage implementations are working end to end on non-streaming input.
"""

from dataclasses import dataclass

from pipeline.interfaces import ASRModel, MTModel, TTSModel


@dataclass
class PairConfig:
    name: str
    languages: dict  # lang_code -> {nllb_code, asr_model, tts_voice}
    mt_model: str


class Orchestrator:
    def __init__(self, asr: ASRModel, mt: MTModel, tts: TTSModel, config: PairConfig):
        self.asr = asr
        self.mt = mt
        self.tts = tts
        self.config = config

    def run(self, audio_chunks, src_lang: str, tgt_lang: str):
        raise NotImplementedError("Streaming orchestration TODO — see module docstring.")
