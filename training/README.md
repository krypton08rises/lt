# training

Fine-tuning, distillation, and per-pair compression scripts — separate from `research/`
(new architectures) and `pipeline/` (shipping inference code).

- `local/` — scripts sized for the local workstation GPU. See `local/README.md` for the
  VRAM budget.

Typical flow once baseline is validated: fine-tune the baseline MT model (or a research
architecture) per language pair, then distill/quantize into a small model sized for
per-pair app download.
