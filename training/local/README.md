# training/local

Scripts meant to run on the local workstation: RTX 4000 SFF Ada, 20GB VRAM, CUDA 12.9.

Budget rule of thumb: full fine-tuning fits comfortably up to roughly tens-to-low-hundreds
of millions of dense params (accounting for optimizer states + activations + batch size).
Larger frozen bases are fine if tuned with LoRA/adapters instead of full fine-tuning.
Anything past that budget needs rented/cloud compute — not a target for this directory.
