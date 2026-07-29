#!/usr/bin/env python
"""GPU-free reproduction of the report's central number (report §8):
lm_head_precision main effect from the 2^5 teacher-forced factorial.
Requires only pandas and numpy on the released parquet files -- no GPU,
no vLLM, no transformers. Run from dataset_release/: python reproduce_headline.py
"""
import numpy as np
import pandas as pd

vllm = pd.read_parquet("data/phase1_5_e2_factorial_vllm.parquet")
hf_bf16 = pd.read_parquet("data/phase1_5_e2tf_hf_headbf16.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
hf_fp32 = pd.read_parquet("data/phase1_5_e2tf_hf_headfloat32.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]

vllm["head"] = vllm["cell_name"].str.extract(r"head(bf16|fp32)")
cell_means = {}
for cell, g in vllm.groupby("cell_name"):
    hf_ref = hf_fp32 if cell.endswith("headfp32") else hf_bf16
    m = g.merge(hf_ref, on=["prompt_idx", "token_pos", "token_id"])
    cell_means[cell] = (m["logprob"] - m["logprob_hf"]).abs().mean()

bf16_cells = [v for k, v in cell_means.items() if k.endswith("headbf16")]
fp32_cells = [v for k, v in cell_means.items() if k.endswith("headfp32")]
effect = np.mean(bf16_cells) - np.mean(fp32_cells)

print(f"n cells: bf16={len(bf16_cells)}, fp32={len(fp32_cells)}")
print(f"bf16-head mean of cell means: {np.mean(bf16_cells):.5f}")
print(f"fp32-head mean of cell means: {np.mean(fp32_cells):.5f}")
print(f"lm_head_precision effect (bf16 - fp32): {effect:+.5f}")
print("Report §8 states: +0.00508, 95% CI (+0.00475, +0.00540) [CI requires the bootstrap in scripts/phase1_5_e2_analyze.py; this script reproduces the point estimate only, GPU-free, from released data]")
