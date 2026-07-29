#!/usr/bin/env python
"""Task 2c (post-Phase-1.5 brief): does rarity-concentration survive fp32
head? Same structure as Phase 0.5's rarity axis (notes: bin tokens by
trainer/HF logprob, compute mean |log r| per bin + trend slope), computed
separately for the pooled bf16-head and fp32-head cells of the teacher-
forced factorial.

Note on comparability: Phase 0.5's rarity slope (-0.520, CI -0.542 to
-0.502) was measured at temp=0.3/top_p=0.95, free-running. This uses
Phase 1.5's frozen temp=0.7/top_p=0.9 teacher-forced corpus -- different
sampling config AND different scoring method (teacher-forced vs free-
running). The comparison below is qualitative (does a real, CI-clean
rarity effect exist at all, in this data) not a claim that the slopes
should numerically match.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.repro import run_metadata, load_config  # noqa: E402
from common.stats import prompt_clustered_bootstrap_mean  # noqa: E402

N_BUCKETS = 8


def pooled_for_head(head_suffix: str) -> pd.DataFrame:
    hf_path = f"reports/phase1_5/e2tf/e2tf_hf_head{'float32' if head_suffix == 'fp32' else 'bf16'}.parquet"
    hf = pd.read_parquet(hf_path)[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
    frames = []
    for fpath in Path("reports/phase1_5/e2tf").glob(f"e2tf_attn*_head{head_suffix}.parquet"):
        cell = fpath.stem.replace("e2tf_", "")
        vllm = pd.read_parquet(fpath)[["prompt_idx", "token_pos", "token_id", "logprob"]]
        m = vllm.merge(hf, on=["prompt_idx", "token_pos", "token_id"], how="inner")
        m["abs_log_r"] = (m["logprob"] - m["logprob_hf"]).abs()
        m["global_prompt_id"] = cell + "_" + m["prompt_idx"].astype(str)
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def trend_coefficient_ci(x: np.ndarray, y: np.ndarray, prompt_ids: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    unique_prompts = np.unique(prompt_ids)
    n_prompts = len(unique_prompts)
    prompt_to_idx = {p: i for i, p in enumerate(unique_prompts)}
    group_idx = np.array([prompt_to_idx[p] for p in prompt_ids])

    def slope_for(idx_selection: np.ndarray) -> float:
        keep = np.isin(group_idx, idx_selection)
        counts = np.bincount(idx_selection, minlength=n_prompts)
        w = counts[group_idx]
        xw, yw, ww = x[keep], y[keep], w[keep]
        xbar = np.average(xw, weights=ww)
        ybar = np.average(yw, weights=ww)
        cov = np.average((xw - xbar) * (yw - ybar), weights=ww)
        var = np.average((xw - xbar) ** 2, weights=ww)
        return float(cov / var) if var > 0 else 0.0

    point = slope_for(np.arange(n_prompts))
    boots = np.array([slope_for(rng.integers(0, n_prompts, size=n_prompts)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"slope": point, "ci_lo": float(lo), "ci_hi": float(hi), "n_boot": n_boot}


def main() -> None:
    out = {}
    for head in ["bf16", "fp32"]:
        pooled = pooled_for_head(head)
        pooled = pooled.copy()
        pooled["rarity_bucket"] = pd.qcut(pooled["logprob_hf"], N_BUCKETS, duplicates="drop")

        bucket_stats = []
        for b, g in pooled.groupby("rarity_bucket", observed=True):
            s = prompt_clustered_bootstrap_mean(g["abs_log_r"].values, pd.factorize(g["global_prompt_id"])[0], n_boot=500)
            bucket_stats.append({"bucket": str(b), "bucket_mid": float(b.mid), **s})
        bucket_stats.sort(key=lambda r: r["bucket_mid"])

        trend = trend_coefficient_ci(pooled["logprob_hf"].values, pooled["abs_log_r"].values, pd.factorize(pooled["global_prompt_id"])[0], n_boot=1000)
        structured = trend["ci_hi"] < 0 or trend["ci_lo"] > 0

        out[head] = {"rarity_buckets": bucket_stats, "trend_vs_trainer_logprob": trend, "structured": bool(structured)}
        print(f"=== head={head} ===")
        for r in bucket_stats:
            print(f"  logprob~{r['bucket_mid']:.2f}: mean|log r|={r['mean']:.4f}  CI=({r['ci_lo']:.4f},{r['ci_hi']:.4f})  n={r['n_tokens']}")
        print(f"  trend slope = {trend['slope']:.5f}  CI=({trend['ci_lo']:.5f},{trend['ci_hi']:.5f})  structured={structured}")

    bf16_structured = out["bf16"]["structured"]
    fp32_structured = out["fp32"]["structured"]
    if bf16_structured and fp32_structured:
        verdict = "PERSISTS in both bf16-head and fp32-head cells -> rarity-concentration is not an LM-head-precision artifact."
    elif bf16_structured and not fp32_structured:
        verdict = "COLLAPSES in fp32-head cells -> rarity-concentration was partly LM-head precision compounding."
    else:
        verdict = "AMBIGUOUS or absent in one/both conditions -- report as-is, do not pick a side."
    print(f"\nVERDICT: {verdict}")
    out["verdict"] = verdict
    out["comparability_note"] = (
        "Phase 0.5's slope (-0.520, CI -0.542 to -0.502) was measured at "
        "temp=0.3/top_p=0.95, free-running. This is temp=0.7/top_p=0.9, "
        "teacher-forced. Different config AND different scoring method -- "
        "qualitative comparison only (does a real effect exist at all), "
        "not a claim the slopes should numerically match."
    )

    config = load_config("configs/phase0.yaml")
    meta = run_metadata(config, stage="phase1_5_rarity_by_head")
    out_dir = Path("reports/phase1_5")
    with open(out_dir / "rarity_by_head_dtype.json", "w") as f:
        json.dump({"result": out, "meta": meta}, f, indent=2, default=str)

    md_rows_bf16 = "\n".join(f"| {r['bucket_mid']:.2f} | {r['mean']:.4f} | ({r['ci_lo']:.4f}, {r['ci_hi']:.4f}) | {r['n_tokens']} |" for r in out["bf16"]["rarity_buckets"])
    md_rows_fp32 = "\n".join(f"| {r['bucket_mid']:.2f} | {r['mean']:.4f} | ({r['ci_lo']:.4f}, {r['ci_hi']:.4f}) | {r['n_tokens']} |" for r in out["fp32"]["rarity_buckets"])
    md = f"""# Task 2c: does rarity-concentration survive fp32 head?

{out['comparability_note']}

## bf16 head — trend slope {out['bf16']['trend_vs_trainer_logprob']['slope']:.5f}, CI ({out['bf16']['trend_vs_trainer_logprob']['ci_lo']:.5f}, {out['bf16']['trend_vs_trainer_logprob']['ci_hi']:.5f}), structured={out['bf16']['structured']}

| trainer logprob (bucket mid) | mean \\|log r\\| | 95% CI | n_tokens |
|---|---|---|---|
{md_rows_bf16}

## fp32 head — trend slope {out['fp32']['trend_vs_trainer_logprob']['slope']:.5f}, CI ({out['fp32']['trend_vs_trainer_logprob']['ci_lo']:.5f}, {out['fp32']['trend_vs_trainer_logprob']['ci_hi']:.5f}), structured={out['fp32']['structured']}

| trainer logprob (bucket mid) | mean \\|log r\\| | 95% CI | n_tokens |
|---|---|---|---|
{md_rows_fp32}

**VERDICT: {verdict}**

Clustering unit: prompt (sequence), pooled across the 16 cells sharing each head dtype. Regenerate: `python scripts/phase1_5_rarity_by_head.py` (existing data only, no new capture).
"""
    with open(out_dir / "rarity_by_head_dtype.md", "w") as f:
        f.write(md)
    print(f"\nwrote {out_dir / 'rarity_by_head_dtype.json'} and .md")


if __name__ == "__main__":
    main()
