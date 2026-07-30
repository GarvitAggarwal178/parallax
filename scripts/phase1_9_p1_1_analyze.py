#!/usr/bin/env python
"""Phase 1.9, P1-1: analyze the FP16 instrument check. Evaluates the
pre-registered predicate committed to configs/gates.yaml (Phase 1.9, P1-1
section) BEFORE this script computes the effect.

Pools the 2 attention backends per dtype using the TRUE prompt as the
resampling unit (carrying both backends for each resampled prompt) --
NOT (backend, prompt) as independent clusters, per this session's own
P0-5 finding that the latter is an invalid bootstrap.

vLLM side: teacher-forced logprob under processed_logprobs mode with
identity sampling params (temperature=1.0, top_p=1.0) -- per Stage C's
P1-6 audit, this is effectively a raw (untransformed) logprob.
HF side: raw logprob (log_softmax of raw logits, no transform) at the
matched dtype. Both sides untransformed -- a clean numerical-only
comparison, consistent with the existing 2^5 factorial's own metric.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.repro import run_metadata, load_config  # noqa: E402

N_BOOT = 2000
SEED = 0
NULL_BOUND = 0.002

BACKENDS = ["FLASH_ATTN", "TRITON_ATTN"]
DTYPE_MAP = {"bfloat16": "bf16", "float16": "fp16"}


def load_dtype(vllm_dtype: str) -> pd.DataFrame:
    hf_dtype = DTYPE_MAP[vllm_dtype]
    hf = pd.read_parquet(f"reports/phase1/e1/e1_{hf_dtype}_cuda_temp0.7_topp0.9.parquet")[
        ["prompt_idx", "token_pos", "token_id", "logprob"]
    ].rename(columns={"logprob": "logprob_hf"})
    frames = []
    for backend in BACKENDS:
        vllm = pd.read_parquet(f"reports/phase1_9/p1_1/p11_dtype{vllm_dtype}_attn{backend}.parquet")[
            ["prompt_idx", "token_pos", "token_id", "logprob"]
        ]
        m = vllm.merge(hf, on=["prompt_idx", "token_pos", "token_id"], how="inner")
        m["abs_log_r"] = (m["logprob"] - m["logprob_hf"]).abs()
        m["backend"] = backend
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def ci2(arr) -> tuple[float, float]:
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    bf16 = load_dtype("bfloat16")
    fp16 = load_dtype("float16")

    n_finite_bf16 = int(np.isfinite(bf16["abs_log_r"]).sum())
    n_finite_fp16 = int(np.isfinite(fp16["abs_log_r"]).sum())
    assert n_finite_bf16 == len(bf16) and n_finite_fp16 == len(fp16), "non-finite values present -- STOP, do not proceed"

    common_prompts = np.array(sorted(set(bf16["prompt_idx"].unique()) & set(fp16["prompt_idx"].unique())))
    print(f"n true prompts (common to both dtypes, both backends): {len(common_prompts)}")

    g_bf16 = bf16.groupby("prompt_idx")["abs_log_r"].agg(["sum", "count"])
    g_fp16 = fp16.groupby("prompt_idx")["abs_log_r"].agg(["sum", "count"])

    def mean_for(g, ids):
        sub = g.reindex(ids)
        return sub["sum"].sum() / sub["count"].sum()

    point_bf16 = mean_for(g_bf16, common_prompts)
    point_fp16 = mean_for(g_fp16, common_prompts)
    d_point = point_bf16 - point_fp16
    print(f"bf16 mean|log r| = {point_bf16:.5f}  (n_tokens={len(bf16)}, both backends pooled at true-prompt level)")
    print(f"fp16 mean|log r| = {point_fp16:.5f}  (n_tokens={len(fp16)}, both backends pooled at true-prompt level)")
    print(f"d = bf16 - fp16 = {d_point:+.5f}")

    # per-backend point estimates, for the robustness check the design promised
    per_backend = {}
    for backend in BACKENDS:
        b16 = bf16[bf16["backend"] == backend].groupby("prompt_idx")["abs_log_r"].agg(["sum", "count"])
        f16 = fp16[fp16["backend"] == backend].groupby("prompt_idx")["abs_log_r"].agg(["sum", "count"])
        pb = mean_for(b16, common_prompts)
        pf = mean_for(f16, common_prompts)
        per_backend[backend] = {"bf16_mean": float(pb), "fp16_mean": float(pf), "d": float(pb - pf)}
        print(f"  [{backend}] bf16={pb:.5f} fp16={pf:.5f} d={pb-pf:+.5f}")

    rng = np.random.default_rng(SEED)
    n = len(common_prompts)
    d_boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        draw = rng.choice(common_prompts, size=n, replace=True)
        d_boot[b] = mean_for(g_bf16, draw) - mean_for(g_fp16, draw)
    d_ci = ci2(d_boot)
    print(f"\nd 95% CI (paired, true-prompt-level, n={n} clusters, n_boot={N_BOOT}): {d_ci}")

    ci_lo, ci_hi = d_ci
    if ci_lo > 0:
        outcome = "PASS"
    elif ci_hi < 0:
        outcome = "ADVERSE"
    elif max(abs(ci_lo), abs(ci_hi)) < NULL_BOUND:
        outcome = "INFORMATIVE_NULL"
    else:
        outcome = "INCONCLUSIVE"

    print(f"\nPRE-REGISTERED OUTCOME (configs/gates.yaml, phase 1.9 P1-1): {outcome}")

    out = {
        "n_true_prompts": int(n),
        "bf16_mean": float(point_bf16), "fp16_mean": float(point_fp16),
        "d_point": float(d_point), "d_ci": list(d_ci),
        "per_backend": per_backend,
        "n_tokens_bf16": int(len(bf16)), "n_tokens_fp16": int(len(fp16)),
        "n_nonfinite_bf16": int(len(bf16) - n_finite_bf16), "n_nonfinite_fp16": int(len(fp16) - n_finite_fp16),
        "outcome": outcome,
        "null_bound": NULL_BOUND,
    }
    out_dir = Path("reports/phase1_9")
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config("configs/phase0.yaml")
    meta = run_metadata(config, stage="phase1_9_p1_1_analyze")
    with open(out_dir / "p1_1_fp16_instrument_check.json", "w") as f:
        json.dump({"result": out, "meta": meta}, f, indent=2, default=str)
    print(f"\nwrote {out_dir / 'p1_1_fp16_instrument_check.json'}")


if __name__ == "__main__":
    main()
