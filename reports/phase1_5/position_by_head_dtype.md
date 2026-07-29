# Task 2b: does position-growth survive fp32 head?

**Pre-committed interpretation rule** (stated before computing, not chosen after seeing the answer):
- Slope persists in both conditions -> growth is not the LM-head projection; accumulation claim strengthened.
- Slope collapses in fp32-head -> growth was LM-head precision compounding; Phase 1's mechanism claim weakened.
- Ambiguous (CIs overlap / bar not cleared in either) -> report as ambiguous, do not pick a side.

## Results (survivorship-controlled: sequences reaching position >=60 only)

| head dtype | n sequences (long/total) | first bucket | last bucket | non-overlapping growth? |
|---|---|---|---|---|
| bf16 | 1936/3200 | 0.0164 CI [0.016039105749904276, 0.016802237871791696] | 0.0185 CI [0.018010506473437556, 0.01890631223430235] | True |
| fp32 | 1936/3200 | 0.0118 CI [0.011519605759205815, 0.012082846272404659] | 0.0127 CI [0.012458061877273795, 0.013045496631010026] | True |

**VERDICT: PERSISTS in both bf16-head and fp32-head cells -> position-growth is NOT the LM-head projection. Accumulation claim strengthened materially.**

Clustering unit: prompt (sequence), pooled across the 16 cells sharing each head dtype. Full curves and environment metadata: `position_by_head_dtype.json`.

Regenerate: `python scripts/phase1_5_position_by_head.py` (reads existing `reports/phase1_5/e2tf/*.parquet`, no new capture).
