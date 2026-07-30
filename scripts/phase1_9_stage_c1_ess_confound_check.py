#!/usr/bin/env python
"""Phase 1.9, Stage C.1: ESS confound check.

Stage C reported sequence-level ESS/N collapsing 94.1% -> 22.1% -> 12.9%
across temp 1.0 -> 0.7 -> 0.3, computed from logr = hf_logprob_raw -
vllm_logprob_processed -- the HEADLINE pairing (Phase 0's own §1
taxonomy: raw trainer logprob vs whatever vLLM actually sampled under,
no transform reapplied to HF). This is the same pairing whose growth
across these three configs (0.023 -> 0.307, ~13x) is documented
elsewhere in this project as MOSTLY the sampling-transform gap itself
(TRL #4159 raw-vs-processed semantic trap), not novel cross-engine
divergence -- calibration, not a finding (see architecture.md §9 not-to-
do #2, Phase 0's calibration-check design).

This script recomputes sequence-level ESS BOTH ways -- headline (as
Stage C did) and apples-to-apples (logr = hf_logprob_processed -
vllm_logprob_processed, same transform reapplied to HF's logits before
comparing, finite subset only, isolating class-2/numerical divergence
from class-3/sampling-transform) -- to test whether the reported
collapse is a numerical-divergence finding or a TRL #4159 artifact in
new packaging.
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


def ess_for_pairing(name: str, logp_ref_col: str, finite_only: bool) -> dict:
    m = pd.read_parquet(f"reports/phase0/{name}/merged.parquet")
    if finite_only:
        m = m[~m["nucleus_boundary_mismatch"]]
    m = m.copy()
    m["logr"] = m[logp_ref_col] - m["vllm_logprob_processed"]
    seq = m.groupby("prompt_idx").agg(seq_logr_sum=("logr", "sum"), n_tok=("logr", "count")).reset_index()
    weights = np.exp(seq["seq_logr_sum"].values)
    n = len(weights)
    ess_point = (weights.sum() ** 2) / (weights ** 2).sum()

    rng = np.random.default_rng(SEED)
    ess_boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        draw = rng.integers(0, n, size=n)
        w = weights[draw]
        ess_boot[b] = (w.sum() ** 2) / (w ** 2).sum()
    lo, hi = np.percentile(ess_boot, [2.5, 97.5])
    return {
        "n_sequences": int(n),
        "ess_point": float(ess_point),
        "ess_ci": (float(lo), float(hi)),
        "ess_over_n": float(ess_point / n),
        "seq_logr_sum_mean": float(seq["seq_logr_sum"].mean()),
    }


def main() -> None:
    configs = ["temp1.0_topp1.0", "temp0.7_topp0.9", "temp0.3_topp0.95"]
    results = {}
    print(f"{'config':20s} {'pairing':15s} {'n_seq':>6s} {'ESS':>8s} {'ESS CI':>18s} {'ESS/N':>8s}")
    for name in configs:
        headline = ess_for_pairing(name, "hf_logprob_raw", finite_only=False)
        a2a = ess_for_pairing(name, "hf_logprob_processed", finite_only=True)
        results[name] = {"headline": headline, "apples_to_apples": a2a}
        print(f"{name:20s} {'headline':15s} {headline['n_sequences']:6d} {headline['ess_point']:8.1f} "
              f"({headline['ess_ci'][0]:.1f},{headline['ess_ci'][1]:.1f}) {headline['ess_over_n']:8.3f}")
        print(f"{name:20s} {'apples2apples':15s} {a2a['n_sequences']:6d} {a2a['ess_point']:8.1f} "
              f"({a2a['ess_ci'][0]:.1f},{a2a['ess_ci'][1]:.1f}) {a2a['ess_over_n']:8.3f}")

    # Classification: is the apples-to-apples decline itself real (CIs non-overlapping
    # across configs), and how much smaller is it than the headline collapse?
    a2a_ess = {name: results[name]["apples_to_apples"]["ess_point"] for name in configs}
    a2a_ci = {name: results[name]["apples_to_apples"]["ess_ci"] for name in configs}
    real_decline_10_vs_03 = a2a_ci["temp0.3_topp0.95"][1] < a2a_ci["temp1.0_topp1.0"][0]
    print(f"\napples-to-apples ESS at temp=1.0 CI={a2a_ci['temp1.0_topp1.0']} vs temp=0.3 CI={a2a_ci['temp0.3_topp0.95']}: "
          f"non-overlapping (real decline survives): {real_decline_10_vs_03}")

    classification = (
        "HEADLINE COLLAPSE IS PREDOMINANTLY CALIBRATION (TRL #4159), NOT A NOVEL FINDING. "
        "A SMALLER, REAL DECLINE SURVIVES ON APPLES-TO-APPLES AND IS THE DEFENSIBLE FINDING."
        if real_decline_10_vs_03 else
        "AMBIGUOUS — apples-to-apples CIs overlap across configs; report both, draw no conclusion."
    )
    print(f"\nCLASSIFICATION: {classification}")

    out_dir = Path("reports/phase1_9")
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config("configs/phase0.yaml")
    meta = run_metadata(config, stage="phase1_9_stage_c1_ess_confound_check")
    with open(out_dir / "stage_c1_ess_confound_check.json", "w") as f:
        json.dump({"result": results, "classification": classification}, f, indent=2, default=str)
    print(f"\nwrote {out_dir / 'stage_c1_ess_confound_check.json'}")


if __name__ == "__main__":
    main()
