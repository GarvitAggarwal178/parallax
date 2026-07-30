#!/usr/bin/env python
"""Phase 1, E0a analysis: aggregates the 12 raw capture cells
(scripts/phase1_e0a_hf_floor.py, batch_size x attn_impl x 2 independent
process repeats) into the within-cell floor (should be bitwise identical
-- two repeats at the same batch composition) and the batch-composition
effect (same sequences, scored in a batch_size=1 vs batch_size=16
composition, eager attention) reported as SS5's E0a headline number.

P2-1: this closes the "per cell + manual aggregation" gap -- the
aggregation step was previously done ad hoc and never committed as a
script, breaking this project's own one-command reproducibility rule.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from common.stats import prompt_clustered_bootstrap_mean  # noqa: E402

E0A = Path("reports/phase1/e0a")
CELLS = [(bs, impl) for bs in [1, 4, 16] for impl in ["eager", "sdpa"]]


def load(bs: int, impl: str, run: str) -> pd.DataFrame:
    return pd.read_parquet(E0A / f"e0a_bs{bs}_{impl}_{run}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob"]]


def within_cell_floor(bs: int, impl: str) -> dict:
    r1 = load(bs, impl, "run1")
    r2 = load(bs, impl, "run2")
    m = r1.merge(r2, on=["prompt_idx", "token_pos", "token_id"], suffixes=("_1", "_2"))
    abs_delta = (m["logprob_1"] - m["logprob_2"]).abs()
    stat = prompt_clustered_bootstrap_mean(abs_delta.values, m["prompt_idx"].values, n_boot=1000)
    stat["p99"] = float(abs_delta.quantile(0.99))
    stat["max"] = float(abs_delta.max())
    return stat


def main() -> None:
    out = {}
    for bs, impl in CELLS:
        try:
            out[f"bs{bs}_{impl}"] = within_cell_floor(bs, impl)
        except FileNotFoundError as e:
            print(f"  [skip bs{bs}_{impl}: {e}]")

    bs1 = load(1, "eager", "run1")
    bs16 = load(16, "eager", "run1")
    m = bs1.merge(bs16, on=["prompt_idx", "token_pos", "token_id"], suffixes=("_bs1", "_bs16"))
    abs_delta = (m["logprob_bs1"] - m["logprob_bs16"]).abs()
    effect = prompt_clustered_bootstrap_mean(abs_delta.values, m["prompt_idx"].values, n_boot=1000)
    effect["p99"] = float(abs_delta.quantile(0.99))
    out["batch_size_effect_bs1_vs_bs16_eager"] = effect

    for name, stat in out.items():
        print(f"{name}: mean={stat['mean']:.5f} CI=({stat['ci_lo']:.5f},{stat['ci_hi']:.5f}) p99={stat['p99']:.5f} n_tokens={stat['n_tokens']} n_prompts={stat['n_prompts']}")

    out_path = Path("reports/phase1/e0a_floors.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
