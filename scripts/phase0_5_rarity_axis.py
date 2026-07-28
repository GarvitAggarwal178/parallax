#!/usr/bin/env python
"""Phase 0.5, item 4: re-test gate criterion (b) "structured" on the rarity
axis, with prompt-clustered CIs. Bins tokens by trainer (HF-raw) logprob
into rarity buckets, reports mean |log r| per bucket with CI, and tests
for a monotone trend (rarer token -> larger divergence) via a
prompt-clustered bootstrap on the trend coefficient itself, not just
eyeballing the bucket means.

Uses reports/phase0/<config>/merged.parquet -- data already on disk.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.stats import prompt_clustered_bootstrap_mean  # noqa: E402

N_BUCKETS = 8


def trend_coefficient_ci(x: np.ndarray, y: np.ndarray, prompt_ids: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Prompt-clustered bootstrap CI on the slope of a simple OLS fit of
    y (|log r|) on x (trainer logprob, i.e. more negative = rarer)."""
    rng = np.random.default_rng(seed)
    unique_prompts = np.unique(prompt_ids)
    n_prompts = len(unique_prompts)

    prompt_to_idx = {p: i for i, p in enumerate(unique_prompts)}
    group_idx = np.array([prompt_to_idx[p] for p in prompt_ids])

    def slope_for(idx_mask_prompt_selection: np.ndarray) -> float:
        # idx_mask_prompt_selection: array of prompt-array-indices (with replacement)
        keep = np.isin(group_idx, idx_mask_prompt_selection)
        # weight repeats: count occurrences of each prompt in the resample
        counts = np.bincount(idx_mask_prompt_selection, minlength=n_prompts)
        w = counts[group_idx]
        xw = x[keep]
        yw = y[keep]
        ww = w[keep]
        # weighted OLS slope
        xbar = np.average(xw, weights=ww)
        ybar = np.average(yw, weights=ww)
        cov = np.average((xw - xbar) * (yw - ybar), weights=ww)
        var = np.average((xw - xbar) ** 2, weights=ww)
        return float(cov / var) if var > 0 else 0.0

    point = slope_for(np.arange(n_prompts))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        resample = rng.integers(0, n_prompts, size=n_prompts)
        boots[b] = slope_for(resample)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"slope": point, "ci_lo": float(lo), "ci_hi": float(hi), "n_boot": n_boot}


def main() -> None:
    out = {}
    for name in ["temp1.0_topp1.0", "temp0.7_topp0.9", "temp0.3_topp0.95"]:
        m = pd.read_parquet(f"reports/phase0/{name}/merged.parquet")
        # rarity proxy: trainer (HF-raw) logprob of the actual token. More
        # negative = rarer under the trainer's own distribution.
        m = m.copy()
        m["rarity_bucket"] = pd.qcut(m["hf_logprob_raw"], N_BUCKETS, duplicates="drop")

        bucket_stats = []
        for b, g in m.groupby("rarity_bucket", observed=True):
            stat = prompt_clustered_bootstrap_mean(g["delta"].values, g["prompt_idx"].values, n_boot=500)
            bucket_stats.append({"bucket": str(b), "bucket_mid": float(b.mid), **stat})
        bucket_stats.sort(key=lambda r: r["bucket_mid"])

        trend = trend_coefficient_ci(m["hf_logprob_raw"].values, m["delta"].values, m["prompt_idx"].values, n_boot=1000)
        # x = trainer logprob (higher = more common); slope < 0 means delta
        # rises as logprob falls, i.e. delta rises with rarity -- report
        # that orientation explicitly so "structured" isn't sign-confused.
        structured = trend["ci_hi"] < 0 or trend["ci_lo"] > 0

        out[name] = {"rarity_buckets": bucket_stats, "trend_vs_trainer_logprob": trend, "b_structured_on_rarity": bool(structured)}
        print(f"=== {name} ===")
        for r in bucket_stats:
            print(f"  logprob~{r['bucket_mid']:.2f}: mean|log r|={r['mean']:.4f}  CI=({r['ci_lo']:.4f},{r['ci_hi']:.4f})  n={r['n_tokens']}")
        print(f"  trend slope (d|log r| / d logprob_trainer) = {trend['slope']:.5f}  CI=({trend['ci_lo']:.5f},{trend['ci_hi']:.5f})")
        print(f"  (b) structured on rarity axis: {structured}")

    out_dir = Path("reports/phase0_5")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rarity_axis.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nwrote {out_dir / 'rarity_axis.json'}")


if __name__ == "__main__":
    main()
