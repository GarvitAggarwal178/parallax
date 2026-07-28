#!/usr/bin/env python
"""Phase 0.5, item 3: re-express Phase 0 data as importance-ratio
distributions, not just a mean delta. r = exp(logp_A - logp_B); this
script reports the full distribution plus exceedance fractions of
|log r| at 1e-3 / 1e-2 / 1e-1, with prompt-clustered CIs on each
fraction (Guardrails: "no mean-only reporting", "every reported number
carries a CI").

Two quantities, both already computed as columns in Phase 0's
reports/phase0/<config>/merged.parquet (no new run needed):
  - primary (blueprint's r = exp(logp_A - logp_B), trainer vs rollout):
    logp_A = hf_logprob_raw (trainer-native, no reapplied transform),
    logp_B = vllm_logprob_processed (what was actually sampled). This is
    the "delta" column already in Phase 0's data -- delta = |log r|.
  - secondary (apples-to-apples, same-transform both sides): the
    "delta_apples_to_apples" column, finite subset only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.stats import prompt_clustered_bootstrap_mean  # noqa: E402

THRESHOLDS = [1e-3, 1e-2, 1e-1]


def exceedance_fraction_ci(abs_log_r: np.ndarray, prompt_ids: np.ndarray, threshold: float, n_boot: int = 2000) -> dict:
    indicator = (abs_log_r > threshold).astype(float)
    return prompt_clustered_bootstrap_mean(indicator, prompt_ids, n_boot=n_boot)


def summarize(abs_log_r: np.ndarray, prompt_ids: np.ndarray) -> dict:
    out = {
        "n_tokens": int(len(abs_log_r)),
        "n_prompts": int(len(np.unique(prompt_ids))),
        "distribution": {
            "mean": float(np.mean(abs_log_r)),
            "p50": float(np.percentile(abs_log_r, 50)),
            "p90": float(np.percentile(abs_log_r, 90)),
            "p99": float(np.percentile(abs_log_r, 99)),
            "max": float(np.max(abs_log_r)),
        },
        "exceedance_fractions": {},
    }
    for t in THRESHOLDS:
        out["exceedance_fractions"][f"gt_{t:g}"] = exceedance_fraction_ci(abs_log_r, prompt_ids, t)
    return out


def main() -> None:
    out = {}
    for name in ["temp1.0_topp1.0", "temp0.7_topp0.9", "temp0.3_topp0.95"]:
        m = pd.read_parquet(f"reports/phase0/{name}/merged.parquet")
        primary = summarize(m["delta"].values, m["prompt_idx"].values)

        finite = m[~m["nucleus_boundary_mismatch"]]
        secondary = summarize(finite["delta_apples_to_apples"].values, finite["prompt_idx"].values)

        out[name] = {"primary_trainer_vs_rollout": primary, "secondary_apples_to_apples": secondary}
        print(f"=== {name} ===")
        print(f"  primary   |log r|: p50={primary['distribution']['p50']:.4f} p99={primary['distribution']['p99']:.4f} max={primary['distribution']['max']:.4f}")
        for t in THRESHOLDS:
            f = primary["exceedance_fractions"][f"gt_{t:g}"]
            print(f"    P(|log r| > {t:g}) = {f['mean']:.4f}  CI=({f['ci_lo']:.4f},{f['ci_hi']:.4f})")
        print(f"  secondary |log r|: p50={secondary['distribution']['p50']:.4f} p99={secondary['distribution']['p99']:.4f} max={secondary['distribution']['max']:.4f}")
        for t in THRESHOLDS:
            f = secondary["exceedance_fractions"][f"gt_{t:g}"]
            print(f"    P(|log r| > {t:g}) = {f['mean']:.4f}  CI=({f['ci_lo']:.4f},{f['ci_hi']:.4f})")

    out_dir = Path("reports/phase0_5")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "importance_ratios.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nwrote {out_dir / 'importance_ratios.json'}")


if __name__ == "__main__":
    main()
