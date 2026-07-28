#!/usr/bin/env python
"""Phase 1, E0c analysis: for each top_p value, computes (1) the
cascade-inflated aggregate token-disagreement rate (Phase 0's original,
misleading-if-reported-alone number) and (2) the per-step hazard rate --
P(first divergence at position p | no divergence in positions < p) -- as a
SEPARATE quantity (Guardrails Pattern 3: these are different quantities,
conflating them was Phase 0's original error). Also reports per-sequence
first-divergence rate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def analyze_pair(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    m = a.merge(b, on=["prompt_idx", "token_pos"], suffixes=("_a", "_b")).sort_values(["prompt_idx", "token_pos"])
    m["mismatch"] = m["token_id_a"] != m["token_id_b"]

    aggregate_mismatch_rate = float(m["mismatch"].mean())

    n_seq = m["prompt_idx"].nunique()
    seq_diverged = 0
    # hazard[p] = (# sequences whose FIRST mismatch is at position p) / (# sequences alive at p)
    max_pos = int(m["token_pos"].max())
    at_risk = np.zeros(max_pos + 1)
    first_divergence = np.zeros(max_pos + 1)

    for pid, g in m.groupby("prompt_idx"):
        g = g.sort_values("token_pos")
        mism = g["mismatch"].to_numpy()
        idx = np.where(mism)[0]
        if len(idx) > 0:
            seq_diverged += 1
            first_pos = int(g["token_pos"].iloc[idx[0]])
        else:
            first_pos = None
        positions = g["token_pos"].to_numpy()
        for i, p in enumerate(positions):
            if first_pos is not None and p > first_pos:
                break
            at_risk[p] += 1
            if first_pos is not None and p == first_pos:
                first_divergence[p] += 1

    hazard = np.divide(first_divergence, at_risk, out=np.zeros_like(first_divergence), where=at_risk > 0)

    return {
        "aggregate_mismatch_rate": aggregate_mismatch_rate,
        "n_sequences": int(n_seq),
        "n_sequences_diverged_at_least_once": int(seq_diverged),
        "sequence_first_divergence_rate": float(seq_diverged / n_seq),
        "hazard_by_position": [{"pos": p, "at_risk": int(at_risk[p]), "hazard": float(hazard[p])} for p in range(max_pos + 1)],
        "mean_hazard_excl_zero_at_risk": float(np.mean(hazard[at_risk > 0])),
    }


def main() -> None:
    top_ps = [1.0, 0.99, 0.98, 0.95, 0.9, 0.85, 0.8]
    out = {}
    for tp in top_ps:
        a = pd.read_parquet(f"reports/phase1/e0c/e0c_topp{tp}_run1.parquet")
        b = pd.read_parquet(f"reports/phase1/e0c/e0c_topp{tp}_run2.parquet")
        result = analyze_pair(a, b)
        out[str(tp)] = result
        print(f"top_p={tp}: aggregate_mismatch={result['aggregate_mismatch_rate']:.4f}  "
              f"seq_first_div_rate={result['sequence_first_divergence_rate']:.4f}  "
              f"mean_hazard={result['mean_hazard_excl_zero_at_risk']:.5f}")

    out_dir = Path("reports/phase1")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "e0c_topp_sweep.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nwrote {out_dir / 'e0c_topp_sweep.json'}")


if __name__ == "__main__":
    main()
