# Task 2c: does rarity-concentration survive fp32 head?

Phase 0.5's slope (-0.520, CI -0.542 to -0.502) was measured at temp=0.3/top_p=0.95, free-running. This is temp=0.7/top_p=0.9, teacher-forced. Different config AND different scoring method -- qualitative comparison only (does a real effect exist at all), not a claim the slopes should numerically match.

## bf16 head — trend slope -0.01926, CI (-0.01984, -0.01864), structured=True

| trainer logprob (bucket mid) | mean \|log r\| | 95% CI | n_tokens |
|---|---|---|---|
| -4.91 | 0.0477 | (0.0470, 0.0483) | 18800 |
| -1.16 | 0.0397 | (0.0392, 0.0402) | 18784 |
| -0.67 | 0.0288 | (0.0284, 0.0293) | 18784 |
| -0.35 | 0.0184 | (0.0181, 0.0186) | 18784 |
| -0.15 | 0.0086 | (0.0085, 0.0087) | 18800 |
| -0.04 | 0.0024 | (0.0023, 0.0024) | 18784 |
| -0.01 | 0.0003 | (0.0003, 0.0003) | 18784 |
| -0.00 | 0.0000 | (0.0000, 0.0000) | 18784 |

## fp32 head — trend slope -0.01411, CI (-0.01451, -0.01369), structured=True

| trainer logprob (bucket mid) | mean \|log r\| | 95% CI | n_tokens |
|---|---|---|---|
| -4.91 | 0.0351 | (0.0347, 0.0356) | 18800 |
| -1.16 | 0.0282 | (0.0278, 0.0285) | 18784 |
| -0.67 | 0.0206 | (0.0204, 0.0209) | 18784 |
| -0.35 | 0.0129 | (0.0127, 0.0131) | 18784 |
| -0.15 | 0.0063 | (0.0063, 0.0064) | 18800 |
| -0.04 | 0.0018 | (0.0018, 0.0019) | 18784 |
| -0.01 | 0.0002 | (0.0002, 0.0002) | 18784 |
| -0.00 | 0.0000 | (0.0000, 0.0000) | 18784 |

**VERDICT: PERSISTS in both bf16-head and fp32-head cells -> rarity-concentration is not an LM-head-precision artifact.**

Clustering unit: prompt (sequence), pooled across the 16 cells sharing each head dtype. Regenerate: `python scripts/phase1_5_rarity_by_head.py` (existing data only, no new capture).
