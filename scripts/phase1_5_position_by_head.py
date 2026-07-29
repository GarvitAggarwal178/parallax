#!/usr/bin/env python
"""Task 2b (post-Phase-1.5 brief): does position-growth survive fp32 head?
Recomputes Phase 1's position-curve analysis separately for the 16
bf16-head cells and 16 fp32-head cells of the teacher-forced factorial,
with the same survivorship control (restrict to sequences reaching a late
position threshold) used in Phase 1. Interpretation rule fixed in advance
(configs/gates.yaml is not amended for this -- the rule is stated in the
brief itself and reproduced in the output, not decided post hoc):
  - slope persists in both -> position-growth is not the LM-head
    projection; accumulation claim strengthened.
  - slope collapses in fp32-head -> growth was LM-head precision
    compounding; Phase 1's mechanism claim weakened.
  - ambiguous (CIs overlap) -> report as ambiguous, do not pick a side.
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


def pooled_for_head(head_suffix: str) -> pd.DataFrame:
    hf_path = f"reports/phase1_5/e2tf/e2tf_hf_head{'float32' if head_suffix == 'fp32' else 'bf16'}.parquet"
    hf = pd.read_parquet(hf_path)[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
    cells = [p.name for p in Path("reports/phase1_5/e2tf").glob(f"e2tf_attn*_head{head_suffix}.parquet")]
    frames = []
    for fname in cells:
        cell = fname.replace("e2tf_", "").replace(".parquet", "")
        vllm = pd.read_parquet(f"reports/phase1_5/e2tf/{fname}")[["prompt_idx", "token_pos", "token_id", "logprob"]]
        m = vllm.merge(hf, on=["prompt_idx", "token_pos", "token_id"], how="inner")
        m["abs_log_r"] = (m["logprob"] - m["logprob_hf"]).abs()
        m["cell"] = cell
        m["global_prompt_id"] = cell + "_" + m["prompt_idx"].astype(str)
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def position_curve(df: pd.DataFrame, n_buckets: int = 8) -> list[dict]:
    max_pos = df["token_pos"].max()
    edges = np.linspace(0, max_pos + 1, n_buckets + 1)
    df = df.copy()
    df["bucket"] = pd.cut(df["token_pos"], bins=edges, right=False)
    out = []
    for b, g in df.groupby("bucket", observed=True):
        if len(g) == 0:
            continue
        s = prompt_clustered_bootstrap_mean(g["abs_log_r"].values, pd.factorize(g["global_prompt_id"])[0], n_boot=500)
        out.append({"bucket_mid": float(b.mid), **s})
    return sorted(out, key=lambda r: r["bucket_mid"])


def late_minus_early(curve: list[dict]) -> dict:
    first, last = curve[0], curve[-1]
    return {
        "first_bucket_mean": first["mean"], "first_bucket_ci": [first["ci_lo"], first["ci_hi"]],
        "last_bucket_mean": last["mean"], "last_bucket_ci": [last["ci_lo"], last["ci_hi"]],
        "non_overlapping_growth": bool(last["ci_lo"] > first["ci_hi"]),
    }


def survivorship_controlled(df: pd.DataFrame, threshold: int = 60) -> pd.DataFrame:
    max_pos_per_seq = df.groupby("global_prompt_id")["token_pos"].max()
    long_seqs = max_pos_per_seq[max_pos_per_seq >= threshold].index
    return df[df["global_prompt_id"].isin(long_seqs)]


def main() -> None:
    out = {}
    for head in ["bf16", "fp32"]:
        pooled = pooled_for_head(head)
        curve_all = position_curve(pooled)
        lme_all = late_minus_early(curve_all)

        sub = survivorship_controlled(pooled, threshold=60)
        n_long = sub["global_prompt_id"].nunique()
        n_total = pooled["global_prompt_id"].nunique()
        curve_sub = position_curve(sub, n_buckets=4) if len(sub) else []
        lme_sub = late_minus_early(curve_sub) if curve_sub else None

        out[head] = {
            "n_tokens": int(len(pooled)),
            "curve_all_sequences": curve_all,
            "late_minus_early_all": lme_all,
            "n_long_sequences": int(n_long),
            "n_total_sequences": int(n_total),
            "curve_survivorship_controlled": curve_sub,
            "late_minus_early_survivorship_controlled": lme_sub,
        }
        print(f"=== head={head} ===")
        print(f"  all-sequences: first={lme_all['first_bucket_mean']:.4f} CI={lme_all['first_bucket_ci']}  last={lme_all['last_bucket_mean']:.4f} CI={lme_all['last_bucket_ci']}  non_overlapping_growth={lme_all['non_overlapping_growth']}")
        if lme_sub:
            print(f"  survivorship-controlled (n={n_long}/{n_total} seqs reach pos>=60): first={lme_sub['first_bucket_mean']:.4f} CI={lme_sub['first_bucket_ci']}  last={lme_sub['last_bucket_mean']:.4f} CI={lme_sub['last_bucket_ci']}  non_overlapping_growth={lme_sub['non_overlapping_growth']}")

    bf16_grows = out["bf16"]["late_minus_early_survivorship_controlled"]["non_overlapping_growth"]
    fp32_grows = out["fp32"]["late_minus_early_survivorship_controlled"]["non_overlapping_growth"]
    if bf16_grows and fp32_grows:
        verdict = "PERSISTS in both bf16-head and fp32-head cells -> position-growth is NOT the LM-head projection. Accumulation claim strengthened materially."
    elif bf16_grows and not fp32_grows:
        verdict = "COLLAPSES in fp32-head cells -> growth WAS LM-head precision compounding. Phase 1's accumulation mechanism claim is substantially weakened."
    elif not bf16_grows and not fp32_grows:
        verdict = "AMBIGUOUS: growth does not clear the non-overlapping-CI bar in either condition on this survivorship-controlled subset. Report as ambiguous, do not pick a side."
    else:
        verdict = "AMBIGUOUS (unexpected pattern: grows in fp32-head but not bf16-head). Report as ambiguous, do not pick a side."
    print(f"\nVERDICT (pre-committed interpretation rule): {verdict}")
    out["verdict"] = verdict

    config = load_config("configs/phase0.yaml")
    meta = run_metadata(config, stage="phase1_5_position_by_head")
    out_dir = Path("reports/phase1_5")
    with open(out_dir / "position_by_head_dtype.json", "w") as f:
        json.dump({"result": out, "meta": meta}, f, indent=2, default=str)

    md = f"""# Task 2b: does position-growth survive fp32 head?

**Pre-committed interpretation rule** (stated before computing, not chosen after seeing the answer):
- Slope persists in both conditions -> growth is not the LM-head projection; accumulation claim strengthened.
- Slope collapses in fp32-head -> growth was LM-head precision compounding; Phase 1's mechanism claim weakened.
- Ambiguous (CIs overlap / bar not cleared in either) -> report as ambiguous, do not pick a side.

## Results (survivorship-controlled: sequences reaching position >=60 only)

| head dtype | n sequences (long/total) | first bucket | last bucket | non-overlapping growth? |
|---|---|---|---|---|
| bf16 | {out['bf16']['n_long_sequences']}/{out['bf16']['n_total_sequences']} | {out['bf16']['late_minus_early_survivorship_controlled']['first_bucket_mean']:.4f} CI {out['bf16']['late_minus_early_survivorship_controlled']['first_bucket_ci']} | {out['bf16']['late_minus_early_survivorship_controlled']['last_bucket_mean']:.4f} CI {out['bf16']['late_minus_early_survivorship_controlled']['last_bucket_ci']} | {out['bf16']['late_minus_early_survivorship_controlled']['non_overlapping_growth']} |
| fp32 | {out['fp32']['n_long_sequences']}/{out['fp32']['n_total_sequences']} | {out['fp32']['late_minus_early_survivorship_controlled']['first_bucket_mean']:.4f} CI {out['fp32']['late_minus_early_survivorship_controlled']['first_bucket_ci']} | {out['fp32']['late_minus_early_survivorship_controlled']['last_bucket_mean']:.4f} CI {out['fp32']['late_minus_early_survivorship_controlled']['last_bucket_ci']} | {out['fp32']['late_minus_early_survivorship_controlled']['non_overlapping_growth']} |

**VERDICT: {verdict}**

Clustering unit: prompt (sequence), pooled across the 16 cells sharing each head dtype. Full curves and environment metadata: `position_by_head_dtype.json`.

Regenerate: `python scripts/phase1_5_position_by_head.py` (reads existing `reports/phase1_5/e2tf/*.parquet`, no new capture).
"""
    with open(out_dir / "position_by_head_dtype.md", "w") as f:
        f.write(md)
    print(f"\nwrote {out_dir / 'position_by_head_dtype.json'} and .md")


if __name__ == "__main__":
    main()
