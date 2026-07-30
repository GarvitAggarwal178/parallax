#!/usr/bin/env python
"""Phase 1.9, P0-4: Holm-Bonferroni correction across all 31 effects of
the Phase 1.5 2^5 factorial, using the CORRECTED (prompt-level, paired-
across-cells) bootstrap from P0-5 -- not the original per-cell-
independent one. A per-effect 95% CI-excludes-zero test is not a valid
family-wise significance test across 31 simultaneously-tested effects
(~1.5 spurious exclusions expected under pure noise at 95%); this
applies the standard step-down correction instead of estimating.

Two-sided bootstrap p-value per effect: p = 2*min(P(boot<=0), P(boot>=0)),
capped at 1. Holm-Bonferroni step-down at family-wise alpha=0.05.
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.repro import run_metadata, load_config  # noqa: E402

E2TF = Path("reports/phase1_5/e2tf")
N_BOOT = 5000
SEED = 0
FAMILY_ALPHA = 0.05

FACTORS = ["attn", "mns", "eager", "bi", "head"]
LEVELS = {
    "attn": {"FLASH": -1, "TRITON": 1}, "mns": {"1": -1, "16": 1},
    "eager": {"F": -1, "T": 1}, "bi": {"off": -1, "on": 1}, "head": {"bf16": -1, "fp32": 1},
}


def parse_cell(cell: str) -> dict:
    parts = cell.replace("attn", "").split("_")
    return {"attn": parts[0], "mns": parts[1].replace("mns", ""), "eager": parts[2].replace("eager", ""),
            "bi": parts[3].replace("bi", ""), "head": parts[4].replace("head", "")}


def all_effect_names() -> list[str]:
    names = list(FACTORS)
    for k in range(2, len(FACTORS) + 1):
        for combo in combinations(FACTORS, k):
            names.append(":".join(combo))
    return names


def design_row(cf: dict) -> dict:
    coded = {f: LEVELS[f][cf[f]] for f in FACTORS}
    row = dict(coded)
    for k in range(2, len(FACTORS) + 1):
        for combo in combinations(FACTORS, k):
            v = 1
            for f in combo:
                v *= coded[f]
            row[":".join(combo)] = v
    return row


def compute_effects(cell_means: dict) -> dict:
    cells = list(cell_means.keys())
    names = all_effect_names()
    X = np.array([[design_row(parse_cell(c))[e] for e in names] for c in cells])
    y = np.array([cell_means[c] for c in cells])
    return {name: float(2 * np.mean(X[:, j] * y)) for j, name in enumerate(names)}


def main() -> None:
    all_cells = [f"attn{a}_mns{m}_eager{e}_bi{b}_head{h}"
                 for a in ["FLASH", "TRITON"] for m in ["1", "16"]
                 for e in ["T", "F"] for b in ["off", "on"] for h in ["bf16", "fp32"]]
    hf_bf16 = pd.read_parquet(E2TF / "e2tf_hf_headbf16.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
    hf_fp32 = pd.read_parquet(E2TF / "e2tf_hf_headfloat32.parquet")[["prompt_idx", "token_pos", "token_id", "logprob_hf"]]
    cell_data = {}
    for cell in all_cells:
        vllm = pd.read_parquet(E2TF / f"e2tf_{cell}.parquet")[["prompt_idx", "token_pos", "token_id", "logprob"]]
        hf_ref = hf_fp32 if cell.endswith("headfp32") else hf_bf16
        m = vllm.merge(hf_ref, on=["prompt_idx", "token_pos", "token_id"], how="inner")
        m["abs_log_r"] = (m["logprob"] - m["logprob_hf"]).abs()
        cell_data[cell] = m
    grp = {c: d.groupby("prompt_idx")["abs_log_r"].agg(["sum", "count"]) for c, d in cell_data.items()}
    cell_means_point = {c: g["sum"].sum() / g["count"].sum() for c, g in grp.items()}
    effects_point = compute_effects(cell_means_point)
    names = all_effect_names()
    all_prompts = np.array(sorted(set.union(*[set(d["prompt_idx"].unique()) for d in cell_data.values()])))
    n_p = len(all_prompts)

    rng = np.random.default_rng(SEED)
    boot = {name: np.empty(N_BOOT) for name in names}
    for b in range(N_BOOT):
        draw = rng.choice(all_prompts, size=n_p, replace=True)
        counts = pd.Series(draw).value_counts()
        boot_means = {}
        for c in all_cells:
            g = grp[c].reindex(counts.index).fillna(0)
            w = counts.values
            boot_means[c] = float((g["sum"].values * w).sum() / (g["count"].values * w).sum())
        eff_b = compute_effects(boot_means)
        for name in names:
            boot[name][b] = eff_b[name]

    pvals = {}
    for name in names:
        arr = boot[name]
        p_pos = float(np.mean(arr <= 0))
        p_neg = float(np.mean(arr >= 0))
        pvals[name] = min(1.0, 2 * min(p_pos, p_neg))

    m = len(names)
    order = sorted(names, key=lambda n: pvals[n])
    holm_survives = {}
    still_rejecting = True
    for i, name in enumerate(order):
        threshold = FAMILY_ALPHA / (m - i)
        if still_rejecting and pvals[name] < threshold:
            holm_survives[name] = True
        else:
            still_rejecting = False
            holm_survives[name] = False

    rows = []
    for i, name in enumerate(order):
        thr = FAMILY_ALPHA / (m - i)
        p_display = f"<{1 / N_BOOT:.4f}" if pvals[name] == 0.0 else f"{pvals[name]:.5f}"
        rows.append({"rank": i + 1, "effect": name, "point": effects_point[name],
                     "p_value": pvals[name], "p_value_display": p_display,
                     "holm_threshold": thr, "holm_survives": holm_survives[name]})

    n_survive = sum(holm_survives.values())
    print(f"{'rank':4s} {'effect':22s} {'point':>9s} {'p-value':>10s} {'holm thresh':>12s} {'survives':>9s}")
    for r in rows:
        print(f"{r['rank']:4d} {r['effect']:22s} {r['point']:+9.5f} {r['p_value_display']:>10s} {r['holm_threshold']:12.5f} {str(r['holm_survives']):>9s}")
    print(f"\n{n_survive} of {m} effects survive Holm-Bonferroni at family-wise alpha={FAMILY_ALPHA}")

    out_dir = Path("reports/phase1_9")
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config("configs/phase0.yaml")
    meta = run_metadata(config, stage="phase1_9_p0_4_holm_bonferroni")
    with open(out_dir / "p0_4_holm_bonferroni.json", "w") as f:
        json.dump({"result": {"n_boot": N_BOOT, "family_alpha": FAMILY_ALPHA, "n_effects": m,
                               "n_survive": n_survive, "rows": rows}, "meta": meta}, f, indent=2, default=str)

    md_lines = [
        "# P0-4: Holm-Bonferroni correction across all 31 factorial effects", "",
        f"Corrected (prompt-level, paired-across-cells, P0-5) bootstrap, n_boot={N_BOOT}. "
        f"Two-sided bootstrap p-value per effect, Holm-Bonferroni step-down at family-wise alpha={FAMILY_ALPHA}.", "",
        "| rank | effect | point | p-value | Holm threshold | survives |", "|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(f"| {r['rank']} | {r['effect']} | {r['point']:+.5f} | {r['p_value_display']} | {r['holm_threshold']:.5f} | {r['holm_survives']} |")
    md_lines.append("")
    md_lines.append(f"**{n_survive} of {m} effects survive.**")
    with open(out_dir / "p0_4_holm_bonferroni.md", "w") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nwrote {out_dir / 'p0_4_holm_bonferroni.json'} and .md")


if __name__ == "__main__":
    main()
