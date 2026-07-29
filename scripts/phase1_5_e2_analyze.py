#!/usr/bin/env python
"""Phase 1.5 analysis: variance decomposition on the teacher-forced 2^5
factorial (attention_backend x max_num_seqs x enforce_eager x
batch_invariant x lm_head_precision). Same method as Phase 1's
scripts/phase1_e2_analyze.py, extended to 5 factors (31 effects).

The lm_head_precision main effect is THE pre-registered result
(configs/gates.yaml phase 1.5 section) -- reported first, resolved
against the three pre-registered outcomes explicitly, not buried in the
full effects table.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.stats import prompt_clustered_bootstrap_mean  # noqa: E402

FACTORS = ["attn", "mns", "eager", "bi", "head"]
LEVELS = {
    "attn": {"FLASH": -1, "TRITON": 1},
    "mns": {"1": -1, "16": 1},
    "eager": {"F": -1, "T": 1},
    "bi": {"off": -1, "on": 1},
    "head": {"bf16": -1, "fp32": 1},
}

NARROW_NULL_BOUND = 0.005


def parse_cell(cell: str) -> dict:
    # e.g. "attnFLASH_mns1_eagerT_bioff_headbf16"
    parts = cell.replace("attn", "").split("_")
    return {
        "attn": parts[0],
        "mns": parts[1].replace("mns", ""),
        "eager": parts[2].replace("eager", ""),
        "bi": parts[3].replace("bi", ""),
        "head": parts[4].replace("head", ""),
    }


def all_effect_names() -> list[str]:
    names = list(FACTORS)
    for k in range(2, len(FACTORS) + 1):
        for combo in combinations(FACTORS, k):
            names.append(":".join(combo))
    return names


def design_row(cell_factors: dict) -> dict:
    coded = {f: LEVELS[f][cell_factors[f]] for f in FACTORS}
    row = dict(coded)
    for k in range(2, len(FACTORS) + 1):
        for combo in combinations(FACTORS, k):
            val = 1
            for f in combo:
                val *= coded[f]
            row[":".join(combo)] = val
    return row


def compute_effects(cell_means: dict[str, float]) -> dict[str, float]:
    cells = list(cell_means.keys())
    effect_names = all_effect_names()
    X = np.array([[design_row(parse_cell(c))[e] for e in effect_names] for c in cells])
    y = np.array([cell_means[c] for c in cells])
    effects = {name: float(2 * np.mean(X[:, j] * y)) for j, name in enumerate(effect_names)}
    effects["grand_mean"] = float(np.mean(y))
    return effects


def main() -> None:
    all_cells = []
    for attn in ["FLASH", "TRITON"]:
        for mns in ["1", "16"]:
            for eager in ["T", "F"]:
                for bi in ["off", "on"]:
                    for head in ["bf16", "fp32"]:
                        all_cells.append(f"attn{attn}_mns{mns}_eager{eager}_bi{bi}_head{head}")

    hf_bf16 = pd.read_parquet("reports/phase1_5/e2tf/e2tf_hf_headbf16.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
    hf_fp32 = pd.read_parquet("reports/phase1_5/e2tf/e2tf_hf_headfloat32.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]

    cell_data = {}
    for cell in all_cells:
        vllm = pd.read_parquet(f"reports/phase1_5/e2tf/e2tf_{cell}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob"]]
        hf_ref = hf_fp32 if cell.endswith("headfp32") else hf_bf16
        m = vllm.merge(hf_ref, on=["prompt_idx", "token_pos", "token_id"], how="inner")
        m["abs_log_r"] = (m["logprob"] - m["logprob_hf"]).abs()
        cell_data[cell] = m
        print(f"{cell}: n_tokens={len(m)} mean|log r|={m['abs_log_r'].mean():.5f}")

    cell_means = {c: d["abs_log_r"].mean() for c, d in cell_data.items()}
    effects = compute_effects(cell_means)

    n_cells = len(all_cells)
    effect_names = all_effect_names()
    ss = {name: n_cells * effects[name] ** 2 / 4 for name in effect_names}
    ss_total = sum(ss.values())
    pct_var = {name: (ss[name] / ss_total * 100 if ss_total > 0 else 0.0) for name in effect_names}

    rng = np.random.default_rng(0)
    n_boot = 2000
    boot_effects = {name: np.empty(n_boot) for name in effect_names}
    prompt_ids_per_cell = {c: d["prompt_idx"].unique() for c, d in cell_data.items()}
    for b in range(n_boot):
        boot_means = {}
        for c, d in cell_data.items():
            prompts = prompt_ids_per_cell[c]
            resample = rng.choice(prompts, size=len(prompts), replace=True)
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

    # ---- THE central pre-registered result: lm_head_precision main effect ----
    head_r = effect_results["head"]
    # "head" coded bf16=-1, fp32=+1: positive effect = fp32 has MORE divergence,
    # negative effect = fp32 REDUCES divergence (the direction the review's
    # literature predicts). Report as (bf16 - fp32) for readability: that's -effect.
    bf16_minus_fp32 = -head_r["effect"]
    bf16_minus_fp32_ci = (-head_r["ci_hi"], -head_r["ci_lo"])  # CI flips sign and order

    # A (informative pass): fp32 REDUCES divergence, i.e. bf16-fp32 is
    # confidently and meaningfully POSITIVE -> CI entirely ABOVE +bound.
    # (Earlier draft of this check had the sign inverted -- looked for CI
    # entirely below -bound, which is the "fp32 makes it worse" direction,
    # not the "fp32 collapses it" direction the pre-registration means.
    # Caught before reporting: for this run's actual CI both the buggy and
    # correct check happen to agree (neither fires), so the outcome below
    # is unaffected here, but the check itself needed fixing regardless.)
    if bf16_minus_fp32_ci[0] > NARROW_NULL_BOUND:
        outcome = "A_informative_pass"
    elif bf16_minus_fp32_ci[0] >= -NARROW_NULL_BOUND and bf16_minus_fp32_ci[1] <= NARROW_NULL_BOUND:
        outcome = "B_narrow_null_pass"
    else:
        outcome = "C_fail_and_stop"

    print("\n" + "=" * 70)
    print("CENTRAL RESULT: lm_head_precision main effect (bf16 - fp32, mean|log r|)")
    print(f"  point estimate = {bf16_minus_fp32:+.5f}")
    print(f"  95% CI = ({bf16_minus_fp32_ci[0]:+.5f}, {bf16_minus_fp32_ci[1]:+.5f})")
    print(f"  narrow-null bound = +/-{NARROW_NULL_BOUND}")
    print(f"  PRE-REGISTERED OUTCOME: {outcome}")
    print("=" * 70 + "\n")

    print("=== FULL EFFECTS TABLE (sorted by |effect|) ===")
    for name in sorted(effect_names, key=lambda n: -abs(effects[n])):
        r = effect_results[name]
        flag = "***" if r["ci_excludes_zero"] else ""
        print(f"  {name:20s} effect={r['effect']:+.5f}  CI=({r['ci_lo']:+.5f},{r['ci_hi']:+.5f})  var%={r['pct_variance_explained']:.1f}  {flag}")

    out = {
        "cell_means": cell_means,
        "effects": effect_results,
        "central_result": {
            "bf16_minus_fp32_diff": bf16_minus_fp32,
            "bf16_minus_fp32_ci": list(bf16_minus_fp32_ci),
            "narrow_null_bound": NARROW_NULL_BOUND,
            "pre_registered_outcome": outcome,
        },
    }
    out_dir = Path("reports/phase1_5")
    with open(out_dir / "e2_variance_decomposition.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"wrote {out_dir / 'e2_variance_decomposition.json'}")


if __name__ == "__main__":
    main()
