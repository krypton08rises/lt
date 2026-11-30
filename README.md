# lt — live translation

Live speech-to-speech translation app. Launch scope: **English↔French** and **English↔Spanish**.
More language pairs get added after the launch pairs have a solid baseline and optimized inference.

This project is deliberately both a product build and a research/learning vehicle: after the
baseline ships, the plan is to experiment with alternative MT architectures (e.g. Mamba), train
and fine-tune models locally, and get hands-on with Triton (kernel authoring) and JAX.

## Build order

1. **Baseline accuracy** — off-the-shelf pretrained checkpoints, wired into a working
   ASR → MT → TTS pipeline. Goal: correctness signal and a per-stage latency profile, fast.
2. **Hardware** — decided only after the baseline profile shows where time actually goes.
3. **Inference optimization** — CUDA / C++ / Triton, applied only to the stage(s) profiling
   identifies as the bottleneck. Prefer existing optimized runtimes (CTranslate2, TensorRT,
   NVIDIA Triton Inference Server) over hand-written kernels unless a genuinely bespoke op
   justifies one.
4. **Fine-tune / distill / compress per pair** — once baseline + hardware + optimization are
   settled, shrink each language pair into its own small downloadable model (this is also where
   Mamba and other architecture experiments plug in, on the MT side).
5. **Personalization** — MT vocabulary/domain adapters per user (lightweight, LoRA-style) and
   ASR accent adaptation. Voice cloning for TTS output is explicitly *not* in scope.

## Layout

```
pipeline/           Shipping baseline pipeline (ASR → MT → TTS), framework: PyTorch
  interfaces.py      ASRModel / MTModel / TTSModel contracts — this is what makes the MT
                      component swappable (baseline NLLB today, Mamba or another
                      architecture later) without touching ASR, TTS, or serving code.
  asr/               Speech recognition (baseline: distil-whisper via faster-whisper)
  mt/                Machine translation (baseline: NLLB-200 distilled)
  tts/               Speech synthesis (baseline: Piper — chosen because its distribution
                      model, small per-language downloadable voice packs, is exactly the
                      distribution model this app wants for MT too)
  stream/            VAD / chunking / orchestration across the three stages

configs/pairs/       One YAML per launch pair, listing per-language ASR/TTS checkpoints and
                      the shared MT model + language codes. Add a new file here to add a pair.

research/            Experiments that have NOT graduated into the shipping pipeline: Mamba
                      MT architectures, custom Triton kernels, JAX experiments. Nothing in
                      here is a dependency of pipeline/. Code only moves into pipeline/ once
                      it beats baseline on the accuracy/latency profile.

training/            Local workstation training/fine-tuning/distillation scripts. Budgeted
                      for the local GPU (20GB VRAM) — see training/local/README.md.

serving/             Deployment: NVIDIA Triton Inference Server configs, export scripts
                      (TensorRT etc.), once there's something worth serving optimized.

data/                Datasets and data prep scripts. Actual data is gitignored.

scripts/             One-off utility scripts (dataset download, checkpoint conversion, etc).
```

## Setup

Requires Python >=3.11 and a CUDA-capable GPU for anything beyond CPU smoke-testing.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"       # baseline + dev tooling
pip install -e ".[research]"  # + triton, jax, mamba-ssm — only needed for research/ work
```

Local GPU: RTX 4000 SFF Ada, 20GB VRAM, CUDA 12.9. This caps local-training experiments to
roughly tens-to-low-hundreds of millions of params for full fine-tuning (more with LoRA/adapters
on a frozen base) — see `training/local/README.md`.
