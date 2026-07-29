#!/usr/bin/env python
"""Task 2a (post-Phase-1.5 brief): the residual. Reports the actual
divergence-minimizing and divergence-maximizing cells of the 2^5
factorial, with prompt-clustered bootstrap CIs on mean AND p99 |log r|
computed directly from the raw per-token data -- NOT derived from
variance-explained percentages, which are a different quantity (a
review-killer to conflate, per the brief's own instruction).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.repro import run_metadata, load_config, write_meta  # noqa: E402
from common.stats import prompt_clustered_bootstrap_mean  # noqa: E402


def load_cell(cell: str) -> pd.DataFrame:
    vllm = pd.read_parquet(f"reports/phase1_5/e2tf/e2tf_{cell}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob"]]
    hf_ref = "reports/phase1_5/e2tf/e2tf_hf_headfloat32.parquet" if cell.endswith("headfp32") else "reports/phase1_5/e2tf/e2tf_hf_headbf16.parquet"
    hf = pd.read_parquet(hf_ref)[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
    m = vllm.merge(hf, on=["prompt_idx", "token_pos", "token_id"], how="inner")
    m["abs_log_r"] = (m["logprob"] - m["logprob_hf"]).abs()
    return m


def p99_bootstrap_ci(values: np.ndarray, prompt_ids: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    unique_prompts = np.unique(prompt_ids)
    n_prompts = len(unique_prompts)
    by_prompt = {p: values[prompt_ids == p] for p in unique_prompts}
    point = float(np.percentile(values, 99))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        resample = rng.choice(unique_prompts, size=n_prompts, replace=True)
        pooled = np.concatenate([by_prompt[p] for p in resample])
        boots[b] = np.percentile(pooled, 99)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"p99": point, "ci_lo": float(lo), "ci_hi": float(hi), "n_boot": n_boot}


def main() -> None:
    with open("reports/phase1_5/e2_variance_decomposition.json") as f:
        d = json.load(f)
    cell_means = d["cell_means"]
    min_cell = min(cell_means, key=cell_means.get)
    max_cell = max(cell_means, key=cell_means.get)

    min_df = load_cell(min_cell)
    max_df = load_cell(max_cell)

    min_mean = prompt_clustered_bootstrap_mean(min_df["abs_log_r"].values, min_df["prompt_idx"].values, n_boot=2000)
    max_mean = prompt_clustered_bootstrap_mean(max_df["abs_log_r"].values, max_df["prompt_idx"].values, n_boot=2000)
    min_p99 = p99_bootstrap_ci(min_df["abs_log_r"].values, min_df["prompt_idx"].values)
    max_p99 = p99_bootstrap_ci(max_df["abs_log_r"].values, max_df["prompt_idx"].values)

    # Ratio and absolute difference, with bootstrap CIs computed on paired
    # resamples (resample min-cell prompts and max-cell prompts together
    # each bootstrap iteration, so the CI on the ratio/diff reflects both
    # sides' uncertainty jointly, not each marginal CI combined naively).
    rng = np.random.default_rng(0)
    n_boot = 2000
    min_prompts = min_df["prompt_idx"].unique()
    max_prompts = max_df["prompt_idx"].unique()
    min_grp = min_df.groupby("prompt_idx")["abs_log_r"].agg(["sum", "count"])
    max_grp = max_df.groupby("prompt_idx")["abs_log_r"].agg(["sum", "count"])
    ratio_boots = np.empty(n_boot)
    diff_boots = np.empty(n_boot)
    for b in range(n_boot):
        rs_min = rng.choice(min_prompts, size=len(min_prompts), replace=True)
        rs_max = rng.choice(max_prompts, size=len(max_prompts), replace=True)
        m_min = min_grp.loc[rs_min, "sum"].sum() / min_grp.loc[rs_min, "count"].sum()
        m_max = max_grp.loc[rs_max, "sum"].sum() / max_grp.loc[rs_max, "count"].sum()
        ratio_boots[b] = m_min / m_max
        diff_boots[b] = m_max - m_min
    ratio_point = min_mean["mean"] / max_mean["mean"]
    diff_point = max_mean["mean"] - min_mean["mean"]
    ratio_lo, ratio_hi = np.percentile(ratio_boots, [2.5, 97.5])
    diff_lo, diff_hi = np.percentile(diff_boots, [2.5, 97.5])

    out = {
        "min_cell": {"name": min_cell, "mean": min_mean, "p99": min_p99},
        "max_cell": {"name": max_cell, "mean": max_mean, "p99": max_p99},
        "ratio_min_over_max": {"point": float(ratio_point), "ci_lo": float(ratio_lo), "ci_hi": float(ratio_hi)},
        "absolute_diff_max_minus_min": {"point": float(diff_point), "ci_lo": float(diff_lo), "ci_hi": float(diff_hi)},
        "pct_of_worst_cell_remaining_at_best_settings": float(ratio_point * 100),
        "pct_attributable_to_tested_engineering_knobs": float((1 - ratio_point) * 100),
    }

    config = load_config("configs/phase0.yaml")
    meta = run_metadata(config, stage="phase1_5_residual", extra={"min_cell": min_cell, "max_cell": max_cell})

    out_dir = Path("reports/phase1_5")
    with open(out_dir / "residual.json", "w") as f:
        json.dump({"result": out, "meta": meta}, f, indent=2, default=str)

    print(f"MIN cell ({min_cell}): mean={min_mean['mean']:.5f} CI=({min_mean['ci_lo']:.5f},{min_mean['ci_hi']:.5f})  p99={min_p99['p99']:.5f} CI=({min_p99['ci_lo']:.5f},{min_p99['ci_hi']:.5f})")
    print(f"MAX cell ({max_cell}): mean={max_mean['mean']:.5f} CI=({max_mean['ci_lo']:.5f},{max_mean['ci_hi']:.5f})  p99={max_p99['p99']:.5f} CI=({max_p99['ci_lo']:.5f},{max_p99['ci_hi']:.5f})")
    print(f"ratio (min/max): {ratio_point:.4f}  CI=({ratio_lo:.4f},{ratio_hi:.4f})")
    print(f"absolute diff (max-min): {diff_point:.5f}  CI=({diff_lo:.5f},{diff_hi:.5f})")
    print(f"=> at best tested settings, divergence remains {ratio_point*100:.1f}% of worst-tested-config; tested knobs collectively account for {(1-ratio_point)*100:.1f}%")

    md = f"""# Task 2a: the residual

Divergence-minimizing cell (best of the 5 tested knobs, jointly): `{min_cell}`
Divergence-maximizing cell (worst): `{max_cell}`

| | mean \\|log r\\| | 95% CI | p99 \\|log r\\| | 95% CI |
|---|---|---|---|---|
| min (best settings) | {min_mean['mean']:.5f} | ({min_mean['ci_lo']:.5f}, {min_mean['ci_hi']:.5f}) | {min_p99['p99']:.5f} | ({min_p99['ci_lo']:.5f}, {min_p99['ci_hi']:.5f}) |
| max (worst settings) | {max_mean['mean']:.5f} | ({max_mean['ci_lo']:.5f}, {max_mean['ci_hi']:.5f}) | {max_p99['p99']:.5f} | ({max_p99['ci_lo']:.5f}, {max_p99['ci_hi']:.5f}) |

Ratio (min/max), paired bootstrap: **{ratio_point:.4f}**, 95% CI ({ratio_lo:.4f}, {ratio_hi:.4f})
Absolute difference (max-min): **{diff_point:.5f}**, 95% CI ({diff_lo:.5f}, {diff_hi:.5f})

**With all five tested knobs at their divergence-minimizing settings, trainer↔engine divergence remains {min_mean['mean']:.5f} (CI {min_mean['ci_lo']:.5f}, {min_mean['ci_hi']:.5f}) — {ratio_point*100:.1f}% of the worst tested configuration. Engineering configuration accounts for the remaining {(1-ratio_point)*100:.1f}%.**

Clustering unit: prompt (200 prompts per cell), 2000 bootstrap resamples. Full environment metadata: `residual.json`.

Regenerate: `python scripts/phase1_5_residual.py` (reads `reports/phase1_5/e2tf/*.parquet` and `reports/phase1_5/e2_variance_decomposition.json`, no new capture).
"""
    with open(out_dir / "residual.md", "w") as f:
        f.write(md)
    print(f"\nwrote {out_dir / 'residual.json'} and residual.md")


if __name__ == "__main__":
    main()
