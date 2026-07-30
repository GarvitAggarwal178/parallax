#!/usr/bin/env python
"""Phase 0.5, E0b analysis: aggregates the raw capture cells
(scripts/phase0_5_e0b_vllm_floor.py, 2 independent process repeats x
{batch_invariant off, on} x {temp1.0/top_p1.0, temp0.7/top_p0.9,
temp0.3/top_p0.95}) into the within-vLLM teacher-forced floor per config.

P2-1: closes a "capture-only, no aggregation script" reproduction gap
matching the one found in E0a.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from common.stats import prompt_clustered_bootstrap_mean  # noqa: E402

E0B = Path("reports/phase0_5/e0b")
CONFIGS = {"temp1.0_topp1.0": "", "temp0.7_topp0.9": "_0.7_0.9", "temp0.3_topp0.95": "_0.3_0.95"}


def floor_for(bi: str, suffix: str) -> dict:
    r1 = pd.read_parquet(E0B / f"e0b_{bi}1{suffix}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_teacher_forced"]]
    r2 = pd.read_parquet(E0B / f"e0b_{bi}2{suffix}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_teacher_forced"]]
    m = r1.merge(r2, on=["prompt_idx", "token_pos", "token_id"], suffixes=("_1", "_2"))
    abs_delta = (m["logprob_teacher_forced_1"] - m["logprob_teacher_forced_2"]).abs()
    stat = prompt_clustered_bootstrap_mean(abs_delta.values, m["prompt_idx"].values, n_boot=2000)
    stat["p99"] = float(abs_delta.quantile(0.99))
    stat["max"] = float(abs_delta.max())
    stat["n_merged_tokens"] = int(len(m))
    return stat


def main() -> None:
    all_out = {}
    for name, suffix in CONFIGS.items():
        out = {}
        for bi in ["off", "on"]:
            out[f"{bi}_floor"] = floor_for(bi, suffix)
            s = out[f"{bi}_floor"]
            print(f"{name} {bi}: mean={s['mean']:.5f} CI=({s['ci_lo']:.5f},{s['ci_hi']:.5f}) p99={s['p99']:.5f} n_tokens={s['n_tokens']}")
        all_out[name] = out

    # Criterion (c): cross-engine p99 |log r| at temp1.0/top_p1.0 (headline metric,
    # Phase 0's own "delta" column) vs. this floor -- the ratio is undefined
    # (floor is bitwise zero), reported as such per this project's own rule.
    cross_engine = pd.read_parquet("reports/phase0/temp1.0_topp1.0/merged.parquet")
    cross_engine_p99 = float(cross_engine["delta"].quantile(0.99))

    out_dir = Path("reports/phase0_5")
    # e0b_floors.json: temp1.0 only, matches the original file's scope
    with open(out_dir / "e0b_floors.json", "w") as f:
        json.dump({**all_out["temp1.0_topp1.0"],
                    "cross_engine_p99_temp1_topp1": cross_engine_p99,
                    "ratio_vs_off": None, "ratio_vs_on": None}, f, indent=2, default=str)
    # e0b_floors_full_configset.json: temp0.7 and temp0.3 (temp1.0 already covered by Phase 0.5 item 5's original scope)
    with open(out_dir / "e0b_floors_full_configset.json", "w") as f:
        json.dump({k: v for k, v in all_out.items() if k != "temp1.0_topp1.0"}, f, indent=2, default=str)
    print(f"\nwrote {out_dir / 'e0b_floors.json'} and {out_dir / 'e0b_floors_full_configset.json'}")


if __name__ == "__main__":
    main()
