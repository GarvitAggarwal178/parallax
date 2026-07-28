#!/usr/bin/env python
"""Phase 1, E2 analysis: variance decomposition on the 2^4 factorial
(attention_backend x max_num_seqs x enforce_eager x batch_invariant, all
at dtype=bf16), plus the dtype-anchor sail-sg sanity check.

Method (configs/gates.yaml "variance_decomposition_method"): standard
2^4 factorial effect estimation via +-1 coding (effect = 2 x OLS
coefficient in orthogonal coding). This is an UNREPLICATED design (one
run per cell) so there is no classical error term from replication;
instead of pretending otherwise, CIs on every effect come from a
prompt-clustered bootstrap: resample prompts WITHIN each cell (its own
response is a mean over ~200 prompts' tokens), recompute all 16 cell
means, recompute every effect from that resample, repeat -> a genuine
bootstrap distribution per effect. % variance explained per effect is
the standard SS_effect / SS_total decomposition from the point-estimate
effects (Guardrails: variance decomposition, not one-at-a-time toggling).
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FACTORS = ["attn", "mns", "eager", "bi"]
LEVELS = {
    "attn": {"FLASH": -1, "TRITON": 1},
    "mns": {"1": -1, "16": 1},
    "eager": {"F": -1, "T": 1},  # F = enforce_eager False (CUDA graphs ON); T = enforce_eager True (eager, graphs OFF)
    "bi": {"off": -1, "on": 1},
}


def parse_cell(cell: str) -> dict:
    # cell like "attnFLASH_mns1_eagerT_bioff"
    parts = cell.replace("attn", "").split("_")
    attn = parts[0]
    mns = parts[1].replace("mns", "")
    eager = parts[2].replace("eager", "")
    bi = parts[3].replace("bi", "")
    return {"attn": attn, "mns": mns, "eager": eager, "bi": bi}


def all_effect_names() -> list[str]:
    names = list(FACTORS)
    for k in range(2, 5):
        for combo in combinations(FACTORS, k):
            names.append(":".join(combo))
    return names


def design_row(cell_factors: dict) -> dict:
    coded = {f: LEVELS[f][cell_factors[f]] for f in FACTORS}
    row = dict(coded)
    for k in range(2, 5):
        for combo in combinations(FACTORS, k):
            val = 1
            for f in combo:
                val *= coded[f]
            row[":".join(combo)] = val
    return row


def compute_effects(cell_means: dict[str, float]) -> dict[str, float]:
    """cell_means: cell_name -> mean response. Returns effect_name -> effect size
    (2x the orthogonal-coding OLS coefficient == standard factorial effect)."""
    cells = list(cell_means.keys())
    n = len(cells)
    effect_names = all_effect_names()
    X = np.array([[design_row(parse_cell(c))[e] for e in effect_names] for c in cells])
    y = np.array([cell_means[c] for c in cells])
    effects = {}
    for j, name in enumerate(effect_names):
        effects[name] = float(2 * np.mean(X[:, j] * y))  # orthogonal coding: coef = mean(x*y), effect=2*coef
    effects["grand_mean"] = float(np.mean(y))
    return effects


def main() -> None:
    factorial_cells = []
    for attn in ["FLASH", "TRITON"]:
        for mns in ["1", "16"]:
            for eager in ["T", "F"]:
                for bi in ["off", "on"]:
                    factorial_cells.append(f"attn{attn}_mns{mns}_eager{eager}_bi{bi}")

    cell_data = {}
    for cell in factorial_cells:
        vllm = pd.read_parquet(f"reports/phase1/e2/e2_{cell}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob"]]
        hf = pd.read_parquet(f"reports/phase1/e2/e2_hf_{cell}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
        m = vllm.merge(hf, on=["prompt_idx", "token_pos", "token_id"], how="inner")
        m["abs_log_r"] = (m["logprob"] - m["logprob_hf"]).abs()
        cell_data[cell] = m
        print(f"{cell}: n_tokens={len(m)} mean|log r|={m['abs_log_r'].mean():.4f}")

    # Point-estimate effects
    cell_means = {c: d["abs_log_r"].mean() for c, d in cell_data.items()}
    effects = compute_effects(cell_means)

    # % variance explained: SS_effect proportional to effect^2 (orthogonal design, n_cells per effect level balanced)
    n_cells = len(factorial_cells)
    effect_names = all_effect_names()
    ss = {name: (n_cells / 4) * effects[name] ** 2 for name in effect_names}  # SS = n * (effect/2)^2 * 4 = n*effect^2/4... using standard formula: SS = n_cells*effect^2/4
    ss = {name: n_cells * effects[name] ** 2 / 4 for name in effect_names}
    ss_total = sum(ss.values())
    pct_var = {name: (ss[name] / ss_total * 100 if ss_total > 0 else 0.0) for name in effect_names}

    # Bootstrap CIs on each effect: resample prompts within each cell, recompute all cell means, recompute effects
    rng = np.random.default_rng(0)
    n_boot = 1000
    boot_effects = {name: np.empty(n_boot) for name in effect_names}
    prompt_ids_per_cell = {c: d["prompt_idx"].unique() for c, d in cell_data.items()}
    for b in range(n_boot):
        boot_means = {}
        for c, d in cell_data.items():
            prompts = prompt_ids_per_cell[c]
            resample = rng.choice(prompts, size=len(prompts), replace=True)
            # mean over resampled prompts' tokens (weight by resample count)
            counts = pd.Series(resample).value_counts()
            grp = d.groupby("prompt_idx")["abs_log_r"].agg(["sum", "count"])
            grp = grp.reindex(counts.index).fillna(0)
            w = counts.reindex(grp.index).values
            boot_means[c] = float((grp["sum"].values * w).sum() / (grp["count"].values * w).sum())
        eff_b = compute_effects(boot_means)
        for name in effect_names:
            boot_effects[name][b] = eff_b[name]

    effect_results = {}
    for name in effect_names:
        lo, hi = np.percentile(boot_effects[name], [2.5, 97.5])
        effect_results[name] = {
            "effect": effects[name],
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "ci_excludes_zero": bool(lo > 0 or hi < 0),
            "pct_variance_explained": pct_var[name],
        }

    print("\n=== EFFECTS (sorted by |effect|) ===")
    for name in sorted(effect_names, key=lambda n: -abs(effects[n])):
        r = effect_results[name]
        flag = "***" if r["ci_excludes_zero"] else ""
        print(f"  {name:20s} effect={r['effect']:+.5f}  CI=({r['ci_lo']:+.5f},{r['ci_hi']:+.5f})  var%={r['pct_variance_explained']:.1f}  {flag}")

    # Dtype anchor sanity check (sail-sg FP16-reduces-divergence)
    anchors = {}
    for name, dtype in [("anchor_fp16", "fp16"), ("anchor_fp32", "fp32")]:
        vllm = pd.read_parquet(f"reports/phase1/e2/e2_{name}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob"]]
        hf = pd.read_parquet(f"reports/phase1/e2/e2_hf_{name}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
        m = vllm.merge(hf, on=["prompt_idx", "token_pos", "token_id"], how="inner")
        m["abs_log_r"] = (m["logprob"] - m["logprob_hf"]).abs()
        anchors[dtype] = float(m["abs_log_r"].mean())
    # bf16 baseline cell matching the anchors' other-factor settings: FLASH, mns1, eagerF, bioff
    bf16_baseline = cell_means["attnFLASH_mns1_eagerF_bioff"]
    anchors["bf16"] = bf16_baseline
    print("\n=== DTYPE ANCHOR SANITY CHECK (sail-sg: fp16 should show LESS cross-engine divergence than bf16) ===")
    for dt in ["fp16", "bf16", "fp32"]:
        print(f"  {dt}: mean|log r| vs dtype-matched HF = {anchors[dt]:.4f}")
    fp16_reduces = anchors["fp16"] < anchors["bf16"]
    print(f"  fp16 < bf16 (sail-sg claim holds)? {fp16_reduces}")

    out = {
        "cell_means": cell_means,
        "effects": effect_results,
        "dtype_anchors": anchors,
        "sail_sg_fp16_reduces_divergence_confirmed": bool(fp16_reduces),
    }
    out_dir = Path("reports/phase1")
    with open(out_dir / "e2_variance_decomposition.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nwrote {out_dir / 'e2_variance_decomposition.json'}")


if __name__ == "__main__":
    main()
