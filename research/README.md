# research

Experiments that have not graduated into `pipeline/`. Nothing here is a dependency of the
shipping baseline — code moves into `pipeline/` only once it beats baseline on the
accuracy/latency profile established during the baseline phase.

- `mamba_mt/` — alternative MT architectures (starting with Mamba/SSM) as a drop-in
  replacement for the baseline NLLB `MTModel` (see `pipeline/interfaces.py`).
- `kernels/` — custom Triton kernels. Learning-oriented as much as performance-oriented;
  see the root README's build order for when kernel work is actually warranted (only after
  baseline profiling identifies a real bottleneck).

Install with `pip install -e ".[research]"` (adds `triton`, `jax`, `mamba-ssm`).
