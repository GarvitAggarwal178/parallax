# Parallax — Training↔Inference Divergence Conformance Harness

**Status: Phase 0 (kill-switch week) only.** This repo currently contains the
Phase 0 repro and gate decision, not the full baseline matrix (Phase 1) or
the dose-response study (Phase 2). See `architecture.md` for the full
project blueprint.

## The claim

> A harness that tells you whether your training-inference mismatch actually
> *matters*: it measures trainer↔rollout logprob divergence with defensible
> statistics, localizes its sources by controlled ablation, and places the
> result on a measured dose-response curve from divergence magnitude to
> gradient corruption — reproducible on a single consumer GPU.

Not claimed: the first mismatch measurement tool, a fix for the mismatch, a
training framework, a paper.

## Competitive map

| Artifact | What it does | What it doesn't do |
|---|---|---|
| rollout-diff (verl discussion #5984 / `rylinjames/easyinference`) | Per-token logprob deltas, pairwise engine comparison, coarse position-bucket histogram of outliers | Not an official verl feature — third-party CLI. No clustered stats/CIs, no real per-position curves (only an outlier histogram), no cross-engine matrix, vibes-based 0.01 threshold |
| NeMo-RL `gen_kl_error` | K3 KL estimator, single scalar per training microbatch | No position resolution, no clustering, no cross-engine concept at all — it's an in-loop training diagnostic, not a standalone measurement tool |

(Full competitive map incl. Miles, sail-sg, TRL TIS/MIS, batch-invariant modes: `architecture.md` §3.)

## Scope statement

Dense models ≤1B params, single consumer GPU (Ampere-class), vLLM + SGLang vs
HF transformers reference, pre-FA3 stacks. Out of measurement reach: MoE
routing mismatch, multi-GPU parallelism effects, Hopper-only kernel paths,
production-scale batch dynamics. The taxonomy and methodology generalize;
the measurements stop at the stated boundary.

## Divergence taxonomy

1. Semantic/API mismatch (raw vs processed logprobs, temperature application point, tokenization)
2. Numerical/kernel (bf16/fp16/fp32, attention backend, reduction order, eager vs CUDA-graph)
3. Sampling-transform (where temp/top-p/top-k is applied, whether trainer replicates it)
4. Batch-composition dependence
5. Adapter-serving (LoRA vs merged-weight serving) — not measured in Phase 0
6. Staleness/weight-sync — acknowledged, not measured (needs live async infra)

Phase 0 measures classes 1–3 only (a single-request, offline repro). Classes
4–6 are Phase 1+ territory.

## Environment setup (manual steps)

Verified on this machine on 2026-07-27 — all of the following were already
satisfied, no action needed:

- WSL2 with an Ubuntu distro installed and GPU passthrough working
  (`nvidia-smi` inside WSL sees the GPU).
- NVIDIA driver installed on the Windows host (596.08 / CUDA 13.2 at time of
  writing).
- Python 3.10–3.14 available inside WSL (vLLM 0.26.0 requires
  `>=3.10,<3.15`).

If starting from a machine where these are **not** already true:
1. `wsl --install -d Ubuntu` from an elevated Windows terminal, reboot if prompted.
2. Install the NVIDIA driver on **Windows** (not inside WSL) — WSL2 uses the
   host driver via passthrough. Get it from nvidia.com, not apt.
3. Inside WSL: confirm `nvidia-smi` works before installing anything else.
   If it doesn't, the driver/WSL kernel is the problem, not this repo.

## Setup (from scratch)

```bash
# inside WSL Ubuntu
sudo apt-get update
sudo apt-get install -y python3.14-venv python3.14-dev build-essential cmake ninja-build

mkdir -p ~/parallax && cd ~/parallax
python3.14 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install vllm            # pulls a compatible torch automatically
pip install pandas pyarrow numpy pyyaml datasets
```

Two WSL2-specific gotchas hit during setup on this machine, both handled by
`scripts/run_phase0.sh` already:

- **`python3.14-dev` is required**, not just `python3.14-venv`. Without it,
  vLLM's Triton JIT compile fails with a `gcc`/`Python.h`-not-found error the
  first time it tries to build a CUDA extension at engine-init time (not at
  `pip install` time, so this surfaces late).
- **`VLLM_WSL2_ENABLE_PIN_MEMORY=1` must be set**, or vLLM's `LLM(...)`
  constructor raises `RuntimeError: UVA is not available`. vLLM conservatively
  disables pinned memory under WSL2 by default (driver/vendor-dependent
  support per NVIDIA's CUDA-on-WSL docs) unless this env var opts in; it's
  gated internally on WSL2 kernel >=4.19.121, which any current WSL2 install
  satisfies.
- **`VLLM_USE_FLASHINFER_SAMPLER=0` must be set** for any sampling config
  with `top_p < 1.0`. FlashInfer's top-k/top-p sampler JIT-compiles a CUDA
  kernel via `nvcc` on first use; this machine (and most WSL2 setups) only
  has the GPU driver passed through, not the full CUDA toolkit, so the JIT
  compile fails with `Could not find nvcc`. Disabling it falls back to
  vLLM's native sampler — no toolkit install needed.

Model weights (`Qwen/Qwen2.5-0.5B-Instruct`) and the prompt dataset
(`tatsu-lab/alpaca`) download automatically on first run via the HF Hub —
both are ungated, no token required.

## Running the Phase 0 repro

```bash
cd ~/parallax
bash scripts/run_phase0.sh
```

This runs, in order: Stage A capture (vLLM, 3 sampling configs x
{raw,processed} logprobs_mode, plus 3 noise-floor repeats), Stage B
recompute (HF transformers, teacher-forced, same token sequences), Stage C
analysis (merges, computes calibration check + per-token deltas + K3 KL +
per-position curves + prompt-clustered bootstrap CIs + the gate decision).

Every stage script is independently runnable and reproducible from
`configs/phase0.yaml` + its CLI args alone — see each script's docstring.
Output: `reports/phase0/gate_decision.json` and per-config
`reports/phase0/<name>/merged.parquet`.

## Repo layout

```
configs/phase0.yaml       Single source of config for the whole Phase 0 repro
common/repro.py           Seeding, config hashing, env/version metadata
common/sampling_transform.py  Temperature+top-p logit processing (mirrors vLLM's "processed" semantics)
common/stats.py           Prompt-clustered bootstrap CI (never token-level)
scripts/01_capture_vllm.py    Stage A
scripts/02_recompute_hf.py    Stage B
scripts/03_analyze.py         Stage C + gate decision
scripts/run_phase0.sh         Driver — runs the whole repro end to end
notes/A1_literature_check.md  A1 resolution (rollout-diff / gen_kl_error source read)
architecture.md               Full project blueprint, authoritative (v3)
guardrails.md                 Failure patterns, engineering rules, kill triggers
fix_list.md                   Prioritized outstanding work (Phase 1.9)
```

## Gate verdict

**PROCEED_TO_PHASE_1.** Run on 2026-07-27, `Qwen/Qwen2.5-0.5B-Instruct`, bf16, 200 prompts from `tatsu-lab/alpaca`, seed 12345. Full numbers: `reports/phase0/gate_decision.json`.

**Calibration check (mandatory, reported first):** vLLM raw vs processed logprobs at the same sampled token. Control (temp=1.0, top_p=1.0, no transform expected): mean gap 0.0297. Worst non-control (temp=0.3, top_p=0.95): mean gap 0.3051 — a 10.3x jump. The known TRL #4159 gap is clearly detected; pipeline validated, not a finding.

**Headline cross-engine divergence** (vLLM processed vs HF raw teacher-forced, the trainer-native comparison — no synthetic top-p reapplied):

| config | mean abs delta (95% CI) | K3 KL estimate |
|---|---|---|
| temp=1.0, top_p=1.0 | 0.0231 (0.0217, 0.0245) | 0.00090 |
| temp=0.7, top_p=0.9 | 0.1702 (0.1585, 0.1813) | 0.02742 |
| temp=0.3, top_p=0.95 | 0.3068 (0.2854, 0.3290) | 0.08923 |

**Important caveat on the headline table above:** most of its growth across configs is the *sampling-transform gap itself* (the same effect the calibration check already measures), not novel numerical/kernel divergence — a naive trainer that doesn't replicate top-p/temperature would see exactly this. The secondary "apples-to-apples" metric (`reports/phase0/gate_decision.json` → `delta_apples_to_apples_finite_subset`), which reapplies the identical transform to HF's logits before comparing, isolates the pure cross-engine numerical residual and tells a much flatter story:

*95% CI, prompt-clustered bootstrap (n_boot=2000, resampling unit = prompt, not token — tokens within a prompt are autocorrelated). n=199-200 prompts per config; n_tokens=7249/9379/9371 for temp=1.0/0.7/0.3 respectively (nucleus-boundary-mismatch rows excluded, see README "Important caveat" above).*

| config | apples-to-apples delta (95% CI) | n_tokens | n_prompts |
|---|---|---|---|
| temp=1.0, top_p=1.0 | 0.0231 (0.0217, 0.0245) | 7249 | 199 |
| temp=0.7, top_p=0.9 | 0.0253 (0.0237, 0.0270) | 9379 | 200 |
| temp=0.3, top_p=0.95 | 0.0290 (0.0267, 0.0314) | 9371 | 200 |

Roughly config-invariant (~0.023–0.029) rather than the headline's 13x spread — this is the number that actually isolates taxonomy class 2 (numerical/kernel) from class 3 (sampling-transform).

**(a) Present:** yes — every config's 95% CI excludes 0 on both metrics.
**(b) Structured:** weaker than first reported — correcting an over-claim. On the headline (HF-raw) metric, delta grows clearly with token position for temp=0.3. But that growth is confounded with the sampling-transform gap (see caveat above) and isn't a clean test of the bf16-accumulation-with-position story. On the apples-to-apples metric — the one that actually isolates numerical/kernel divergence — the position-growth signal is much weaker: flat/noisy for temp=1.0 and temp=0.7 (last bucket's point estimate barely clears the first bucket's CI, if at all), and only temp=0.3 shows a real if modest trend (0.0272 at positions 0-13 → 0.0324 at positions 51-64, ~19% growth, last bucket's mean does exceed first bucket's CI). So: there IS a real, non-zero, reproducible cross-engine numerical residual (satisfies "not just noise" in the sense of being a stable, CI-excludes-zero signal across 3 independent configs) but the specific "grows with position like bf16 accumulation predicts" story is only marginally supported by this dataset and deserves real characterization with more samples in Phase 1, not a confident yes/no from Phase 0's 200 prompts.
**(c) Above noise floor:** yes — noise floor (3 independent fresh-process repeats of temp=0.7/top_p=0.9, identical seed+config) is exactly 0.0 (0 token-id mismatches across repeats, 0.0 logprob delta). Even the smaller apples-to-apples deltas (0.023–0.029) are far above this.

**Verdict stands at PROCEED_TO_PHASE_1** on the strength of (a) and (c), which are unambiguous; (b) is real but weaker than originally stated and is exactly the kind of question Phase 1's larger matrix should resolve properly.

**Major finding, investigated mechanistically (not left as a footnote):** at temp=1.0/top_p=1.0, two independent fresh vLLM processes given the identical seed and config disagree on which token gets sampled 24.0% of the time (2290/9539 tokens). At temp=0.7/top_p=0.9 and temp=0.3/top_p=0.95, 0.00% disagreement.

Investigation: (1) mismatched tokens have a meaningfully lower/more negative logprob than matched ones (mean -1.70 vs -1.10 under the model's own distribution) — consistent with tiny numeric differences flipping close, low-margin calls in a long, flat probability tail. (2) The mismatch rate is NOT flat with position — it climbs from 3.9% at positions 0-7 to 47.1% at positions 56-63. This is NOT per-step fragility growing with position; it's a cascade/absorption effect: once a sequence's first divergence happens (44% of the 200 sequences diverge at least once), the two engines are now decoding from different KV-cache contexts, and 84-97% of all *subsequent* positions in that sequence also mismatch. (3) **Ruled out `logprobs_mode` as the cause**: ran a second independent `processed_logprobs`-mode capture and compared it against both the original `processed_logprobs` and `raw_logprobs` runs. The new run is bit-identical to `raw_logprobs`, not to the original `processed_logprobs` run, despite being configured identically to the latter. So this is not a raw-vs-processed artifact at all — it's a general, seed-uncontrolled source of run-to-run nondeterminism that just happens to only matter when top_p=1.0 leaves many closely-competing candidates in play (top_p<1.0 keeps only well-separated high-probability tokens, which the same underlying numeric jitter isn't enough to flip).

**CONFIRMED**, not just consistent-with: ran two independent fresh-process captures of the same config (temp=1.0/top_p=1.0, `processed_logprobs`, identical seed) with `VLLM_BATCH_INVARIANT=1` set. Result: **0/9670 token mismatches (0.0%)**, down from 24.0% with the flag off. This directly confirms the mechanism is the kernel-level reduction-order nondeterminism the blueprint's evidence ledger already names (§2: batch-composition-dependent logprobs, Thinking Machines batch-invariant-ops, `VLLM_BATCH_INVARIANT`) — `seed=` controls the sampling PRNG, not the floating-point reduction order of the logits computation itself, and non-deterministic reduction order produces logit noise that's invisible under nucleus truncation (well-separated candidates) but decisive in a flat, wide-open distribution (many closely-competing candidates). This is now upstream-issue-worthy with a minimal, confirmed repro (Section 11: "≥1 upstream-issue-worthy anomaly logged" — satisfied), not a footnote, and a clear Phase 1 ablation axis: sweep top_p from 1.0 down to find exactly where the transition happens, and re-run the full divergence matrix under `VLLM_BATCH_INVARIANT=1` to see whether it also reduces *trainer-engine* divergence or only *engine self-variance* — this is precisely the "determinism ≠ trainer-alignment" conflation test the blueprint reserves for Phase 2 (§7 Phase 2.3b), and Phase 0 just produced the first concrete data point for it.

This result also extends the noise-floor measurement to the one sampling regime the original noise-floor config (temp=0.7/top_p=0.9) didn't cover: **at temp=1.0/top_p=1.0 specifically, the true noise floor is not 0.0 as it is elsewhere — it's 24% token-disagreement under default settings, collapsing to 0.0 under `VLLM_BATCH_INVARIANT=1`.** Any future measurement at unconstrained temperature=1.0 sampling needs `VLLM_BATCH_INVARIANT=1` (or an equivalent determinism mode) to have a trustworthy noise floor at all — otherwise gate criterion (c) at that specific config would be measuring against a noise floor an order of magnitude too optimistic.

Mismatched tokens are automatically excluded from all headline statistics above (no valid HF-side pairing), so they don't silently bias the reported numbers — but it does mean the temp=1.0 config's stats are computed over the ~76% of tokens where sampling happened to agree, with a survivorship skew toward earlier positions (sequences that diverge early drop out of later position buckets).
