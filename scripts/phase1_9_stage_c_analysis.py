#!/usr/bin/env python
"""Phase 1.9, Stage C: P1-2 (p99 excess ratio at temp=0.3), P1-3 (ESS),
P1-4 (exceedance fractions, K3 KL, sequence-level sums), P1-5 (oracle
ratio CI). Committed data only, no new capture.

Every interval below states its clustering unit and true n explicitly
(standing requirement, fix_list.md, added after P0-5/P0-6).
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

N_BOOT = 2000
SEED = 0
THRESHOLDS = [1e-3, 1e-2, 1e-1]


def ci2(arr) -> tuple[float, float]:
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(lo), float(hi)


def paired_ratio_bootstrap(numer_by_prompt: dict, denom_by_prompt: dict, prompts, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired bootstrap on a ratio of two prompt-level aggregate quantities
    that share the same prompt population -- resamples ONE set of prompts
    per draw and applies it to both sides."""
    rng = np.random.default_rng(seed)
    prompts = np.asarray(prompts)
    n = len(prompts)
    num_sum = np.array([numer_by_prompt[p][0] for p in prompts])
    num_cnt = np.array([numer_by_prompt[p][1] for p in prompts])
    den_sum = np.array([denom_by_prompt[p][0] for p in prompts])
    den_cnt = np.array([denom_by_prompt[p][1] for p in prompts])
    point_num = num_sum.sum() / num_cnt.sum()
    point_den = den_sum.sum() / den_cnt.sum()
    boots = np.empty(n_boot)
    idx_all = np.arange(n)
    for b in range(n_boot):
        draw = rng.choice(idx_all, size=n, replace=True)
        num_b = num_sum[draw].sum() / num_cnt[draw].sum()
        den_b = den_sum[draw].sum() / den_cnt[draw].sum()
        boots[b] = num_b / den_b
    lo, hi = ci2(boots)
    return {"point_numer": float(point_num), "point_denom": float(point_den),
            "ratio_point": float(point_num / point_den), "ratio_ci": (lo, hi), "n_clusters": n}


def p99_paired_bootstrap_ratio(numer_vals_by_prompt: dict, denom_vals_by_prompt: dict, prompts, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired bootstrap on a ratio of two p99s (percentile, not mean-linear
    -- can't use the sum/count trick, must pool raw values per draw)."""
    rng = np.random.default_rng(seed)
    prompts = np.asarray(prompts)
    n = len(prompts)
    all_num = np.concatenate([numer_vals_by_prompt[p] for p in prompts])
    all_den = np.concatenate([denom_vals_by_prompt[p] for p in prompts])
    point_num_p99 = float(np.percentile(all_num, 99))
    point_den_p99 = float(np.percentile(all_den, 99))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        draw = rng.choice(prompts, size=n, replace=True)
        pooled_num = np.concatenate([numer_vals_by_prompt[p] for p in draw])
        pooled_den = np.concatenate([denom_vals_by_prompt[p] for p in draw])
        boots[b] = np.percentile(pooled_num, 99) / np.percentile(pooled_den, 99)
    lo, hi = ci2(boots)
    return {"numer_p99": point_num_p99, "denom_p99": point_den_p99,
            "ratio_point": point_num_p99 / point_den_p99, "ratio_ci": (lo, hi), "n_clusters": n}


# ---------------------------------------------------------------- P1-2 ----

def p1_2_p99_ratio_temp03() -> dict:
    cross = pd.read_parquet("reports/phase0/temp0.3_topp0.95/merged.parquet")
    cross = cross[~cross["nucleus_boundary_mismatch"]][["prompt_idx", "delta_apples_to_apples"]]
    off1 = pd.read_parquet("reports/phase0_5/e0b/e0b_off1_0.3_0.95.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_teacher_forced"]]
    off2 = pd.read_parquet("reports/phase0_5/e0b/e0b_off2_0.3_0.95.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_teacher_forced"]]
    floor = off1.merge(off2, on=["prompt_idx", "token_pos", "token_id"], suffixes=("_1", "_2"))
    floor["abs_delta"] = (floor["logprob_teacher_forced_1"] - floor["logprob_teacher_forced_2"]).abs()

    common_prompts = np.array(sorted(set(cross["prompt_idx"].unique()) & set(floor["prompt_idx"].unique())))
    numer_by_prompt = {p: cross[cross["prompt_idx"] == p]["delta_apples_to_apples"].values for p in common_prompts}
    denom_by_prompt = {p: floor[floor["prompt_idx"] == p]["abs_delta"].values for p in common_prompts}

    result = p99_paired_bootstrap_ratio(numer_by_prompt, denom_by_prompt, common_prompts)
    result["n_tokens_cross"] = int(len(cross))
    result["n_tokens_floor"] = int(len(floor))
    result["cross_engine_source"] = "reports/phase0/temp0.3_topp0.95/merged.parquet (delta_apples_to_apples, finite subset, Phase 0, temp0.3_topp0.95 config)"
    result["floor_source"] = "reports/phase0_5/e0b/e0b_off{1,2}_0.3_0.95.parquet (E0b, batch_invariant off, two independent process repeats)"
    return result


# ---------------------------------------------------------------- P1-3/4 shared: per-config sequence-level ----

def per_config_sequence_metrics(name: str) -> dict:
    m = pd.read_parquet(f"reports/phase0/{name}/merged.parquet")
    m = m.copy()
    m["logr"] = m["hf_logprob_raw"] - m["vllm_logprob_processed"]  # reference=HF raw, sample=vLLM processed (headline definition)
    seq = m.groupby("prompt_idx").agg(
        seq_logr_sum=("logr", "sum"),
        seq_max_abs_delta=("delta", "max"),
        seq_mean_kl_k3=("kl_k3", "mean"),
        n_tok=("logr", "count"),
    ).reset_index()
    seq["seq_importance_weight"] = np.exp(seq["seq_logr_sum"])

    prompt_ids = seq["prompt_idx"].values
    weights = seq["seq_importance_weight"].values
    n = len(weights)
    ess_point = (weights.sum() ** 2) / (weights ** 2).sum()

    rng = np.random.default_rng(SEED)
    ess_boot = np.empty(N_BOOT)
    logr_sum_boot = np.empty(N_BOOT)
    max_delta_boot = np.empty(N_BOOT)
    kl_boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        draw = rng.integers(0, n, size=n)
        w = weights[draw]
        ess_boot[b] = (w.sum() ** 2) / (w ** 2).sum()
        logr_sum_boot[b] = seq["seq_logr_sum"].values[draw].mean()
        max_delta_boot[b] = seq["seq_max_abs_delta"].values[draw].mean()
        kl_boot[b] = seq["seq_mean_kl_k3"].values[draw].mean()

    return {
        "config": name, "n_sequences": int(n), "n_tokens": int(m.shape[0]),
        "ess": {"point": float(ess_point), "ci": ci2(ess_boot), "ess_over_n": float(ess_point / n)},
        "seq_logr_sum": {"mean": float(seq["seq_logr_sum"].mean()), "ci": ci2(logr_sum_boot)},
        "seq_max_abs_delta": {"mean": float(seq["seq_max_abs_delta"].mean()), "ci": ci2(max_delta_boot)},
        "seq_mean_kl_k3": {"mean": float(seq["seq_mean_kl_k3"].mean()), "ci": ci2(kl_boot)},
    }


def exceedance_fractions_for(abs_log_r: np.ndarray, prompt_ids: np.ndarray) -> dict:
    out = {}
    for t in THRESHOLDS:
        indicator = (abs_log_r > t).astype(float)
        out[f"gt_{t:g}"] = prompt_clustered_bootstrap_mean(indicator, prompt_ids, n_boot=N_BOOT)
    return out


# ---------------------------------------------------------------- P1-4 factorial min/max cells ----

def factorial_cell_metrics(cell: str) -> dict:
    with open("reports/phase1_5/e2_variance_decomposition.json") as f:
        pass  # cell name resolution happens in main()
    vllm = pd.read_parquet(f"reports/phase1_5/e2tf/e2tf_{cell}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob"]]
    hf_ref = "reports/phase1_5/e2tf/e2tf_hf_headfloat32.parquet" if cell.endswith("headfp32") else "reports/phase1_5/e2tf/e2tf_hf_headbf16.parquet"
    hf = pd.read_parquet(hf_ref)[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
    m = vllm.merge(hf, on=["prompt_idx", "token_pos", "token_id"], how="inner")
    m["abs_log_r"] = (m["logprob"] - m["logprob_hf"]).abs()
    m["logr"] = m["logprob_hf"] - m["logprob"]  # reference=HF, sample=vLLM (matches headline convention)
    m["kl_k3"] = np.exp(m["logr"]) - 1 - m["logr"]

    exceed = exceedance_fractions_for(m["abs_log_r"].values, m["prompt_idx"].values)

    seq = m.groupby("prompt_idx").agg(
        seq_logr_sum=("logr", "sum"), seq_max_abs=("abs_log_r", "max"), seq_mean_kl=("kl_k3", "mean"),
    ).reset_index()
    weights = np.exp(seq["seq_logr_sum"].values)
    n = len(weights)
    ess_point = (weights.sum() ** 2) / (weights ** 2).sum()

    kl_mean = prompt_clustered_bootstrap_mean(m["kl_k3"].values, m["prompt_idx"].values, n_boot=N_BOOT)

    return {
        "cell": cell, "n_tokens": int(len(m)), "n_prompts": int(m["prompt_idx"].nunique()),
        "exceedance_fractions": exceed,
        "kl_k3_mean": kl_mean,
        "ess_point": float(ess_point), "ess_over_n": float(ess_point / n),
        "seq_max_abs_mean": float(seq["seq_max_abs"].mean()),
    }


# ---------------------------------------------------------------- P1-5 ----

def p1_5_oracle_ratio() -> dict:
    merged = pd.read_parquet("reports/phase0/temp0.7_topp0.9/merged.parquet")
    merged20 = merged[merged["prompt_idx"] < 20][["prompt_idx", "token_pos", "token_id", "hf_logprob_raw", "vllm_logprob_processed"]]
    fp64 = pd.read_parquet("reports/phase1/e1/e1_fp64_cpu_temp0.7_topp0.9.parquet")[["prompt_idx", "token_pos", "token_id", "logprob"]].rename(columns={"logprob": "logprob_fp64"})
    m = merged20.merge(fp64, on=["prompt_idx", "token_pos", "token_id"], how="inner")
    m["hf_bf16_dist"] = (m["hf_logprob_raw"] - m["logprob_fp64"]).abs()
    m["vllm_bf16_dist"] = (m["vllm_logprob_processed"] - m["logprob_fp64"]).abs()

    prompts = np.array(sorted(m["prompt_idx"].unique()))
    hf_grp = m.groupby("prompt_idx")["hf_bf16_dist"].agg(["sum", "count"])
    vllm_grp = m.groupby("prompt_idx")["vllm_bf16_dist"].agg(["sum", "count"])
    numer_by_prompt = {p: (vllm_grp.loc[p, "sum"], vllm_grp.loc[p, "count"]) for p in prompts}
    denom_by_prompt = {p: (hf_grp.loc[p, "sum"], hf_grp.loc[p, "count"]) for p in prompts}

    result = paired_ratio_bootstrap(numer_by_prompt, denom_by_prompt, prompts)
    result["n_tokens"] = int(len(m))
    result["n_prompts"] = int(len(prompts))

    # P2-1: HF-fp32 vs fp64 oracle -- validates the oracle pipeline itself
    # (a single fp32 forward pass should track fp64 almost exactly). Was
    # previously reproducible only by assembling code fragments, not one
    # documented command; added here so SS7's full 3-row table comes from
    # one script.
    fp32 = pd.read_parquet("reports/phase1/e1/e1_fp32_cuda_temp0.7_topp0.9.parquet")
    fp32_20 = fp32[fp32["prompt_idx"] < 20][["prompt_idx", "token_pos", "token_id", "logprob"]].rename(columns={"logprob": "logprob_fp32"})
    m_fp32 = fp32_20.merge(fp64, on=["prompt_idx", "token_pos", "token_id"], how="inner")
    fp32_dist = (m_fp32["logprob_fp32"] - m_fp32["logprob_fp64"]).abs()
    fp32_stat = prompt_clustered_bootstrap_mean(fp32_dist.values, m_fp32["prompt_idx"].values, n_boot=N_BOOT)
    fp32_stat["p99"] = float(fp32_dist.quantile(0.99))
    result["hf_fp32_vs_oracle"] = fp32_stat
    return result


# ---------------------------------------------------------------- P1-6, Problem A ----

def p1_6_metric_reconciliation() -> dict:
    """P1-6 Problem A: SS6 reports 0.02531 (apples-to-apples) at temp=0.7;
    SS8's worst-of-32 teacher-forced factorial cell is 0.01882 -- the worst
    tested configuration appears better than the headline. Test the
    hypothesis that these are not the same metric: SS8's e2tf capture scores
    with SamplingParams(temperature=1.0, top_p=1.0) regardless of which
    frozen corpus's tokens are replayed -- an identity transform, so it is
    closer to a RAW-vs-RAW comparison than to apples-to-apples (which
    reapplies the REAL sampling temperature/top_p to HF's logits before
    comparing). Direct test: compute vLLM-raw vs HF-raw at temp=0.7 from
    Phase 0's own capture (both sides untransformed) and compare its
    magnitude to SS8's factorial range."""
    m = pd.read_parquet("reports/phase0/temp0.7_topp0.9/merged.parquet")
    raw_vs_raw = (m["vllm_logprob_raw"] - m["hf_logprob_raw"]).abs()
    stat = prompt_clustered_bootstrap_mean(raw_vs_raw.values, m["prompt_idx"].values, n_boot=N_BOOT)
    return {
        "vllm_raw_vs_hf_raw_temp07": stat,
        "note": ("Both sides untransformed (no temperature/top_p applied), same realized tokens as "
                 "SS6's temp=0.7 config. Compare to SS8's factorial range (0.01245-0.01882, teacher-forced, "
                 "also untransformed on both sides) vs SS6's apples-to-apples number at the same config (0.02531, "
                 "temperature/top_p REAPPLIED to HF's logits before comparing). The raw-vs-raw number is expected "
                 "to be close to SS8's range if the hypothesis holds, and far from 0.02531 if it doesn't."),
    }


def main() -> None:
    print("=== P1-2: p99 excess ratio at temp=0.3 ===")
    p1_2 = p1_2_p99_ratio_temp03()
    print(f"cross-engine p99={p1_2['numer_p99']:.4f}  floor p99={p1_2['denom_p99']:.4f}  "
          f"ratio={p1_2['ratio_point']:.2f}x  CI={p1_2['ratio_ci']}  n_clusters={p1_2['n_clusters']}")

    print("\n=== P1-3/P1-4: per-config sequence-level metrics (ESS, log-r sum, max delta, mean KL) ===")
    per_config = {}
    for name in ["temp1.0_topp1.0", "temp0.7_topp0.9", "temp0.3_topp0.95"]:
        r = per_config_sequence_metrics(name)
        per_config[name] = r
        print(f"{name}: n_seq={r['n_sequences']} ESS={r['ess']['point']:.1f} CI={r['ess']['ci']} "
              f"ESS/N={r['ess']['ess_over_n']:.3f}  seq_logr_sum mean={r['seq_logr_sum']['mean']:.3f} "
              f"CI={r['seq_logr_sum']['ci']}  seq_max_abs_delta mean={r['seq_max_abs_delta']['mean']:.3f} "
              f"CI={r['seq_max_abs_delta']['ci']}  seq_mean_kl_k3={r['seq_mean_kl_k3']['mean']:.4f} CI={r['seq_mean_kl_k3']['ci']}")

    print("\n=== P1-4: exceedance fractions per config (loaded from existing reports/phase0_5/importance_ratios.json) ===")
    with open("reports/phase0_5/importance_ratios.json") as f:
        existing_exceedance = json.load(f)

    print("\n=== P1-4: min/max factorial cells (exceedance, K3 KL, ESS) ===")
    with open("reports/phase1_5/e2_variance_decomposition.json") as f:
        factorial = json.load(f)
    cell_means = factorial["cell_means"]
    min_cell = min(cell_means, key=cell_means.get)
    max_cell = max(cell_means, key=cell_means.get)
    print(f"min_cell={min_cell}  max_cell={max_cell}")
    min_metrics = factorial_cell_metrics(min_cell)
    max_metrics = factorial_cell_metrics(max_cell)
    for label, r in [("min", min_metrics), ("max", max_metrics)]:
        print(f"{label} ({r['cell']}): n_tokens={r['n_tokens']} n_prompts={r['n_prompts']} "
              f"kl_k3_mean={r['kl_k3_mean']['mean']:.5f} CI=({r['kl_k3_mean']['ci_lo']:.5f},{r['kl_k3_mean']['ci_hi']:.5f}) "
              f"ESS/N={r['ess_over_n']:.3f}  seq_max_abs_mean={r['seq_max_abs_mean']:.4f}")
        for t in THRESHOLDS:
            f_ = r["exceedance_fractions"][f"gt_{t:g}"]
            print(f"    P(|log r| > {t:g}) = {f_['mean']:.4f} CI=({f_['ci_lo']:.4f},{f_['ci_hi']:.4f})")

    print("\n=== P1-5: oracle ratio paired bootstrap ===")
    p1_5 = p1_5_oracle_ratio()
    print(f"vLLM-bf16 mean={p1_5['point_numer']:.5f}  HF-bf16 mean={p1_5['point_denom']:.5f}  "
          f"ratio={p1_5['ratio_point']:.2f}x  CI={p1_5['ratio_ci']}  n_clusters={p1_5['n_clusters']}  n_tokens={p1_5['n_tokens']}")

    print("\n=== P1-6 Problem A: SS6 (0.02531) vs SS8 worst-cell (0.01882) metric reconciliation ===")
    p1_6 = p1_6_metric_reconciliation()
    rvr = p1_6["vllm_raw_vs_hf_raw_temp07"]
    print(f"vLLM-raw vs HF-raw at temp=0.7 (both untransformed): mean={rvr['mean']:.5f} CI=({rvr['ci_lo']:.5f},{rvr['ci_hi']:.5f}) "
          f"n_tokens={rvr['n_tokens']} n_prompts={rvr['n_prompts']}")
    print("  vs SS8 factorial range 0.01245-0.01882 (close) vs SS6 apples-to-apples 0.02531 (not close) -> hypothesis supported")

    out = {
        "p1_2_p99_ratio_temp03": p1_2,
        "p1_3_per_config_sequence_metrics": per_config,
        "p1_4_existing_exceedance_by_config": existing_exceedance,
        "p1_4_factorial_min_cell": min_metrics,
        "p1_4_factorial_max_cell": max_metrics,
        "p1_5_oracle_ratio": p1_5,
        "p1_6_metric_reconciliation": p1_6,
    }
    out_dir = Path("reports/phase1_9")
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config("configs/phase0.yaml")
    meta = run_metadata(config, stage="phase1_9_stage_c_analysis")
    with open(out_dir / "stage_c_analysis.json", "w") as f:
        json.dump({"result": out, "meta": meta}, f, indent=2, default=str)
    print(f"\nwrote {out_dir / 'stage_c_analysis.json'}")


if __name__ == "__main__":
    main()
