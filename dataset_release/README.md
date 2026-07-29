# Parallax dataset — trainer↔rollout-engine logprob divergence

Per-token logprob dumps supporting `reports/parallax_report.md` (Parallax: measuring training↔inference logprob divergence with a floor, an oracle, and a falsification test). Anyone can redo the report's statistics from this data without a GPU — see `reproduce_headline.py` below.

**Model:** Qwen2.5-0.5B-Instruct. **Corpus:** 200 prompts, deterministic slice of `tatsu-lab/alpaca` (train split, first 200 rows). **Corpus hash:** see `manifest.json` (`corpus_hash`), computed from realized prompt text + chat-templated prompt text, not just the dataset name — changes if tokenization or the underlying dataset revision ever changes. **Hardware this was captured on:** RTX 3050, 6GB VRAM, WSL2/Ubuntu. **Engine versions, seeds, full environment per run:** `manifest.json` and the per-experiment `meta_*.json` files in the source repo (`Parallax`, this dataset's companion code repository).

## Files

| File | What it is | Key columns |
|---|---|---|
| `phase0_vllm_capture.parquet` | vLLM-side logprobs, 3 sampling configs (temp=1.0/0.7/0.3) × {raw,processed} logprobs_mode, free-running generation | `prompt_idx, token_pos, token_id, logprob, temperature, top_p, seed, engine, logprobs_mode, sampling_config` |
| `phase0_hf_recompute_<config>.parquet` | HF-side teacher-forced scoring of the vLLM-realized sequences, per sampling config | `prompt_idx, token_pos, token_id, hf_logprob_raw, hf_logprob_processed` |
| `phase1_e1_e1_fp32_cuda_temp0.7_topp0.9.parquet` | HF fp32 reference, full 200-prompt corpus | `prompt_idx, token_pos, token_id, logprob, dtype, device` |
| `phase1_e1_e1_fp64_cpu_temp0.7_topp0.9.parquet` | HF **fp64 CPU oracle**, 20-prompt subset (deliberately scoped — see report §4/§7) | same schema, `dtype=fp64, device=cpu` |
| `phase1_5_e2_factorial_vllm.parquet` | vLLM side of the 2⁵ teacher-forced factorial: 32 cells (attention backend × max_num_seqs × eager/CUDA-graph × batch_invariant × lm_head_precision), all scored on the *same* frozen corpus via teacher-forcing (no sampling) | `prompt_idx, token_pos, token_id, logprob, cell_name` — `cell_name` encodes all 5 factor levels, e.g. `attnFLASH_mns1_eagerT_bioff_headbf16` |
| `phase1_5_e2tf_hf_headbf16.parquet` / `..._headfloat32.parquet` | HF-side matched reference for the factorial, one per LM-head-precision condition | `prompt_idx, token_pos, token_id, logprob_hf, head_dtype` |

`manifest.json` (one level up) lists every file plus the corpus hash and build environment metadata.

## What is *not* included here

Per the report's explicit scope (§1, §11): no dose-response data, no version-regression data, no LoRA-serving data, no SGLang data — none of these were captured. Also not included: the within-HF (E0a) and within-vLLM (E0b) noise-floor captures and the E0c top_p-sweep captures, which live in the companion code repository (`reports/phase1/e0a/`, `reports/phase0_5/e0b/`, `reports/phase1/e0c/`) rather than this consolidated release, to keep this dataset scoped to the data needed to reproduce the report's headline numbers. The full repository (code + all raw captures + this dataset's build script) is the complete record; this release is the portion meant for GPU-free redo.

## Reproduce the headline number without a GPU

`reproduce_headline.py` (in this directory) recomputes the report's central result — the LM-head-precision effect from §8 — using only `pandas`/`numpy` on the parquet files above:

```bash
cd dataset_release
python reproduce_headline.py
```

Output:
```
n cells: bf16=16, fp32=16
bf16-head mean of cell means: 0.01824
fp32-head mean of cell means: 0.01316
lm_head_precision effect (bf16 - fp32): +0.00508
```

Matches `reports/parallax_report.md` §8 exactly (point estimate; the confidence interval requires the prompt-clustered bootstrap in `scripts/phase1_5_e2_analyze.py` in the companion repo, not reproduced here since the point is demonstrating GPU-freedom, not re-deriving the full statistical machinery — that script is itself GPU-free and runs on this same released data).

## Regenerating this release from the source repository

```bash
python dataset_release/build_dataset.py
```

Reads only already-captured data under `data/` and `reports/` in the companion repository — no new GPU runs.

## License / provenance

Prompts are from `tatsu-lab/alpaca` (subject to that dataset's own license). All logprob values are original measurements produced by this project. Model is `Qwen/Qwen2.5-0.5B-Instruct` (Qwen license), weights not included here.
