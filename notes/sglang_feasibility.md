# SGLang feasibility check (Phase 1, E1 design note)

**Decision: DROPPED.** Per blueprint §7 E1 instruction ("vLLM (+SGLang if it actually fits in 6GB — if not, drop it and say so explicitly") and `configs/gates.yaml`'s explicit ~30-minute feasibility budget.

## What happened

`pip install sglang` was attempted (latest version at time of check, 0.5.16, `requires_python >=3.10`). The install ran for **over 70 minutes** (08:23–09:33 UTC, 2026-07-28) before the process died with:

```
pip._vendor.urllib3.exceptions.ProtocolError: ("Connection broken: OSError(28, 'No space left on device')", OSError(28, 'No space left on device'))
```

Checked disk state after the failure: `df -h /` shows 938G available (2% used) — the WSL virtual disk was **not** actually out of space at check time, so this was most likely a transient WSL2 dynamic-VHDX allocation hiccup during a period of heavy concurrent I/O (SGLang's large dependency downloads running alongside E0b's vLLM GPU writes), not a persistent capacity problem. Not re-attempted.

## Why not retried

- Already **2-4x over** the ~30-minute budget this repo's own gate criteria set for this exact check.
- SGLang's dependency tree is known to lean more heavily on custom-compiled CUDA kernels (sgl-kernel, its own FlashInfer-adjacent ops) than vLLM's already-substantial one. This environment has the GPU driver via WSL2 passthrough but **no full CUDA toolkit (`nvcc`)** — this is the exact class of problem that required disabling vLLM's FlashInfer sampler (`VLLM_USE_FLASHINFER_SAMPLER=0`, see README's "Environment setup" gotchas) for a *lighter* dependency than SGLang typically pulls in. There is no specific evidence SGLang would hit this (the install never got far enough to test kernel JIT compilation), but the prior is strong enough, combined with the budget already being exceeded, to not sink further time into it.

## Consequence for E1/E2

vLLM vs HF is the cross-engine comparison for all of Phase 1, as planned as the fallback in blueprint's own risk register ("SGLang won't fit 6GB... Matrix degrades to vLLM-versions × configs × HF; claim narrows to cross-version/config. Weaker, alive"). This is stated explicitly here rather than silently omitted.
