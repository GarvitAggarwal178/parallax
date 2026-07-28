#!/usr/bin/env python
"""Stage C: ANALYSIS. Merges Stage A (vLLM raw+processed) and Stage B (HF
raw+processed) per-token logprobs, computes:

  1. Calibration check (mandatory, reported first): vLLM raw vs processed
     logprobs at temp != 1.0. Known, documented gap (TRL #4159). If this
     pipeline doesn't show it clearly, the pipeline has a bug -- not a
     finding, not novel (Section 9 rule #2).
  2. HEADLINE cross-engine divergence: vLLM processed vs HF raw. This is
     the trainer-native comparison -- HF's own distribution, no synthetic
     top-p mask reapplied -- which is also exactly what NeMo-RL's
     gen_kl_error compares (generation-time logprobs vs the trainer's own
     prev_logprobs, not a transform-matched pair). Most real trainers do
     NOT replicate the rollout's temperature/top_p when computing their
     own logprobs (that gap is exactly why TIS/MIS correction defaults on
     in TRL), so this is the representative real-world number.
  3. SECONDARY same-transform divergence: vLLM processed vs HF processed
     (temperature+top_p reapplied identically on the HF side). Isolates
     pure numerical/kernel divergence (taxonomy class 2) from
     sampling-transform effects (class 3) -- but only well-defined where
     both sides' top-p cutoff agrees on which tokens are in-nucleus. A
     small fraction of tokens sit exactly at that boundary and get a
     hard -inf on one side from floating-point disagreement between
     vLLM's native top-p kernel and this script's independent
     reimplementation (common/sampling_transform.py) -- itself a genuine
     micro-finding (class 1/2), not a bug, but it must not be allowed to
     turn a plain mean into Infinity. Reported as its own boundary-
     mismatch rate; the mean/CI here are computed over finite tokens only.
  4. Per-token K3 KL estimate (Schulman 2020, same formula NeMo-RL's
     gen_kl_error uses: logr = logprobs_reference - logprobs,
     kl = exp(logr) - 1 - logr), reference=HF raw, samples=vLLM processed
     -- paired with the headline metric above for the same reason.
  5. Per-position curves (does divergence grow with sequence position).
  6. Noise floor from repeated fixed-config vLLM runs.
  7. The Phase 0 gate decision.

All CIs are prompt-clustered bootstrap (Section 9 rule #6: token-level
bootstrap is invalid -- tokens are autocorrelated within a prompt).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.repro import load_config, run_metadata, write_meta  # noqa: E402
from common.stats import prompt_clustered_bootstrap_mean  # noqa: E402


def load_merged(config: dict, name: str, stageA_root: Path, stageB_root: Path) -> pd.DataFrame:
    raw = pd.read_parquet(stageA_root / f"{name}__raw_logprobs" / "logprobs.parquet")
    proc = pd.read_parquet(stageA_root / f"{name}__processed_logprobs" / "logprobs.parquet")
    hf = pd.read_parquet(stageB_root / name / "hf_logprobs.parquet")

    key = ["prompt_idx", "token_pos"]
    raw = raw[key + ["token_id", "logprob"]].rename(columns={"logprob": "vllm_logprob_raw"})
    proc = proc[key + ["token_id", "logprob"]].rename(columns={"logprob": "vllm_logprob_processed"})
    hf = hf[key + ["token_id", "hf_logprob_raw", "hf_logprob_processed"]]

    m = raw.merge(proc, on=key, suffixes=("_rawrun", "_procrun"))
    tok_mismatch = (m["token_id_rawrun"] != m["token_id_procrun"]).sum()
    m["tokens_match_raw_vs_processed_run"] = m["token_id_rawrun"] == m["token_id_procrun"]
    m = m.rename(columns={"token_id_rawrun": "token_id"}).drop(columns=["token_id_procrun"])

    m = m.merge(hf, on=key + ["token_id"], how="inner")

    if tok_mismatch:
        print(f"  [warn] {name}: {tok_mismatch} tokens differ between raw_logprobs and "
              f"processed_logprobs vLLM runs at identical seed+config -- determinism assumption broken.")

    m["calibration_gap"] = m["vllm_logprob_raw"] - m["vllm_logprob_processed"]

    # Headline: vLLM processed vs HF raw (trainer-native, no reapplied transform).
    m["delta"] = (m["vllm_logprob_processed"] - m["hf_logprob_raw"]).abs()
    logr = m["hf_logprob_raw"] - m["vllm_logprob_processed"]
    m["kl_k3"] = np.exp(logr) - 1 - logr

    # Secondary: vLLM processed vs HF processed (same-transform, nucleus-boundary
    # mismatches produce a hard -inf on the HF side -- see module docstring).
    m["nucleus_boundary_mismatch"] = ~np.isfinite(m["hf_logprob_processed"])
    m["delta_apples_to_apples"] = (m["vllm_logprob_processed"] - m["hf_logprob_processed"]).abs()
    return m


def position_curve(df: pd.DataFrame, value_col: str, n_buckets: int = 10) -> list[dict]:
    max_pos = df["token_pos"].max()
    edges = np.linspace(0, max_pos + 1, n_buckets + 1)
    df = df.copy()
    df["pos_bucket"] = pd.cut(df["token_pos"], bins=edges, right=False)
    out = []
    for bucket, g in df.groupby("pos_bucket", observed=True):
        if len(g) == 0:
            continue
        stat = prompt_clustered_bootstrap_mean(g[value_col].values, g["prompt_idx"].values, n_boot=500)
        out.append({"bucket": str(bucket), "bucket_mid": bucket.mid, **stat})
    return out


def noise_floor(config: dict, stageA_root: Path) -> dict:
    name = config["noise_floor_config"]
    n_repeats = config["noise_floor_repeats"]
    runs = [pd.read_parquet(stageA_root / f"{name}__processed_logprobs" / "logprobs.parquet")]
    for i in range(1, n_repeats + 1):
        runs.append(pd.read_parquet(stageA_root / f"{name}__processed_logprobs__repeat{i}" / "logprobs.parquet"))

    key = ["prompt_idx", "token_pos"]
    base = runs[0][key + ["token_id", "logprob"]].rename(columns={"logprob": "logprob_0", "token_id": "token_id_0"})
    deltas = []
    token_mismatches = 0
    for i, r in enumerate(runs[1:], start=1):
        r2 = r[key + ["token_id", "logprob"]].rename(columns={"logprob": f"logprob_{i}", "token_id": f"token_id_{i}"})
        m = base.merge(r2, on=key)
        token_mismatches += int((m["token_id_0"] != m[f"token_id_{i}"]).sum())
        m["abs_delta"] = (m["logprob_0"] - m[f"logprob_{i}"]).abs()
        deltas.append(m[["prompt_idx", "abs_delta"]])

    all_deltas = pd.concat(deltas, ignore_index=True)
    stat = prompt_clustered_bootstrap_mean(all_deltas["abs_delta"].values, all_deltas["prompt_idx"].values, n_boot=2000)
    stat["token_id_mismatches_across_repeats"] = token_mismatches
    stat["n_repeat_pairs"] = len(deltas)
    return stat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0.yaml")
    ap.add_argument("--stageA-root", default="data/stageA_capture")
    ap.add_argument("--stageB-root", default="data/stageB_recompute")
    ap.add_argument("--out-root", default="reports/phase0")
    args = ap.parse_args()

    config = load_config(args.config)
    stageA_root = Path(args.stageA_root)
    stageB_root = Path(args.stageB_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    per_config_results = {}
    all_merged = []
    for sc in config["sampling_configs"]:
        name = sc["name"]
        print(f"[stage C] loading + merging {name}")
        m = load_merged(config, name, stageA_root, stageB_root)
        m["sampling_config_name"] = name
        m["temperature"] = sc["temperature"]
        m["top_p"] = sc["top_p"]
        all_merged.append(m)

        cfg_dir = out_root / name
        cfg_dir.mkdir(parents=True, exist_ok=True)
        m.to_parquet(cfg_dir / "merged.parquet")

        finite = m[~m["nucleus_boundary_mismatch"]]
        result = {
            "temperature": sc["temperature"],
            "top_p": sc["top_p"],
            "calibration_gap": prompt_clustered_bootstrap_mean(m["calibration_gap"].abs().values, m["prompt_idx"].values),
            "delta": prompt_clustered_bootstrap_mean(m["delta"].values, m["prompt_idx"].values),
            "kl_k3_mean": prompt_clustered_bootstrap_mean(m["kl_k3"].values, m["prompt_idx"].values),
            "position_curve_delta": position_curve(m, "delta"),
            "nucleus_boundary_mismatch_pct": float(m["nucleus_boundary_mismatch"].mean() * 100),
            "delta_apples_to_apples_finite_subset": prompt_clustered_bootstrap_mean(finite["delta_apples_to_apples"].values, finite["prompt_idx"].values),
            "tokens_match_raw_vs_processed_run_pct": float(m["tokens_match_raw_vs_processed_run"].mean() * 100),
        }
        per_config_results[name] = result
        print(f"  calibration_gap={result['calibration_gap']['mean']:.4f}  "
              f"delta={result['delta']['mean']:.4f}  "
              f"kl_k3={result['kl_k3_mean']['mean']:.5f}  "
              f"nucleus_boundary_mismatch={result['nucleus_boundary_mismatch_pct']:.2f}%")

    print("[stage C] computing noise floor from repeated runs")
    nf = noise_floor(config, stageA_root)
    print(f"  noise_floor_mean_abs_delta={nf['mean']:.6f}  CI=({nf['ci_lo']:.6f},{nf['ci_hi']:.6f})  "
          f"token_id_mismatches={nf['token_id_mismatches_across_repeats']}")

    # ---- Calibration check verdict (report first, per instructions) ----
    control = next((r for n, r in per_config_results.items() if r["temperature"] == 1.0 and r["top_p"] == 1.0), None)
    non_control = [r for n, r in per_config_results.items() if not (r["temperature"] == 1.0 and r["top_p"] == 1.0)]
    calibration_verdict = None
    if control is not None and non_control:
        control_gap = control["calibration_gap"]["mean"]
        worst_noncontrol_gap = max(r["calibration_gap"]["mean"] for r in non_control)
        detected = worst_noncontrol_gap > max(10 * control_gap, 1e-3)
        calibration_verdict = {
            "control_gap_temp1_topp1": control_gap,
            "max_noncontrol_gap": worst_noncontrol_gap,
            "ratio": worst_noncontrol_gap / control_gap if control_gap > 0 else float("inf"),
            "detected_known_trl_4159_gap": bool(detected),
        }

    # ---- Gate decision ----
    headline_configs = [r for r in per_config_results.values()]
    max_delta = max(r["delta"]["mean"] for r in headline_configs)
    min_delta_ci_lo = min(r["delta"]["ci_lo"] for r in headline_configs)
    present = min_delta_ci_lo > 0  # 95% CI excludes 0 for every config

    # structured: does per-position mean delta grow with position? Compare
    # first-bucket vs last-bucket mean (prompt-clustered CIs) for the config
    # with the most headroom (largest overall delta).
    worst_name = max(per_config_results, key=lambda n: per_config_results[n]["delta"]["mean"])
    curve = per_config_results[worst_name]["position_curve_delta"]
    structured = None
    if len(curve) >= 2:
        first, last = curve[0], curve[-1]
        structured = {
            "config_used": worst_name,
            "first_bucket_mean": first["mean"],
            "first_bucket_ci": [first["ci_lo"], first["ci_hi"]],
            "last_bucket_mean": last["mean"],
            "last_bucket_ci": [last["ci_lo"], last["ci_hi"]],
            "grows_with_position": bool(last["mean"] > first["ci_hi"]),  # last bucket's point estimate beats first bucket's CI
        }

    above_noise_floor = min_delta_ci_lo > nf["ci_hi"]

    gate = {
        "a_present": present,
        "b_structured_grows_with_position": structured["grows_with_position"] if structured else None,
        "c_above_noise_floor": bool(above_noise_floor),
        "verdict": "PROCEED_TO_PHASE_1" if (present and above_noise_floor) else "GATE_FAILED",
        "max_delta_across_configs": max_delta,
        "noise_floor_mean": nf["mean"],
        "noise_floor_ci": [nf["ci_lo"], nf["ci_hi"]],
    }

    report = {
        "calibration_check": calibration_verdict,
        "per_config": per_config_results,
        "noise_floor": nf,
        "gate_decision": gate,
    }
    with open(out_root / "gate_decision.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    meta = run_metadata(config, stage="C_analyze")
    write_meta(meta, out_root / "meta.json")

    print("\n" + "=" * 60)
    print("CALIBRATION CHECK:", json.dumps(calibration_verdict, indent=2))
    print("GATE DECISION:", json.dumps(gate, indent=2))
    print("=" * 60)


if __name__ == "__main__":
    main()
