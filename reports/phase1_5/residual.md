# Task 2a: the residual

Divergence-minimizing cell (best of the 5 tested knobs, jointly): `attnTRITON_mns1_eagerF_bioff_headfp32`
Divergence-maximizing cell (worst): `attnFLASH_mns16_eagerT_bion_headbf16`

| | mean \|log r\| | 95% CI | p99 \|log r\| | 95% CI |
|---|---|---|---|---|
| min (best settings) | 0.01245 | (0.01177, 0.01316) | 0.08643 | (0.08055, 0.09252) |
| max (worst settings) | 0.01882 | (0.01769, 0.02000) | 0.12618 | (0.11926, 0.13294) |

Ratio (min/max), paired bootstrap: **0.6615**, 95% CI (0.6100, 0.7176)
Absolute difference (max-min): **0.00637**, 95% CI (0.00509, 0.00774)

**With all five tested knobs at their divergence-minimizing settings, trainer↔engine divergence remains 0.01245 (CI 0.01177, 0.01316) — 66.2% of the worst tested configuration. Engineering configuration accounts for the remaining 33.8%.**

Clustering unit: prompt (200 prompts per cell), 2000 bootstrap resamples. Full environment metadata: `residual.json`.

Regenerate: `python scripts/phase1_5_residual.py` (reads `reports/phase1_5/e2tf/*.parquet` and `reports/phase1_5/e2_variance_decomposition.json`, no new capture).
