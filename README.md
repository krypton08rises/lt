# lt: live translation

Speech-to-speech translation (ASR → MT → TTS). Target pairs: **English↔French** and
**English↔Spanish**. Early work in progress: there is no end-to-end pipeline yet.

## Current state

| Part | State |
|---|---|
| ASR metrics (`pipeline/asr/metrics.py`) | WER, CER, MER, WIP, WIL; tests in progress |
| ASR (`pipeline/asr/whisper_asr.py`) | Baseline faster-whisper wrapper, chunk at a time, not yet evaluated |
| MT (`pipeline/mt/nllb_mt.py`) | Baseline NLLB-200 wrapper, not yet evaluated |
| TTS (`pipeline/tts/piper_tts.py`) | Stub |
| Streaming (`pipeline/stream/orchestrator.py`) | Stub |

## Layout

```
pipeline/       ASR, MT, TTS and streaming code; interfaces and language definitions
configs/pairs/  One YAML per language pair (models, language codes, voices)
tests/          Tests
data/           Data notes; the data itself is gitignored
scripts/        Utility scripts (none yet)
research/       Experiments (not started)
training/       Training scripts (none yet)
serving/        Deployment (not started)
```

## Setup

Requires Python >=3.11. The baseline models default to a CUDA GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
