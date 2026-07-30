# P0-6 (urgent): clustering audit of Phase 1's published position-curve reversal

**No script in the repo produced the published 0.0221 -> 0.0270 number** -- reconstructed here from
`reports/phase1/e2/*.parquet` (16 bf16 free-running E2 cells) using `03_analyze.py`'s own
`delta_apples_to_apples` metric and `n_buckets=10` convention (exact original bucketing unknown).
Reconstruction: 150597 tokens, close to the reported "~150K", first bucket 0.0219 /
last bucket 0.0248 under the SAME (cell,prompt)-pooled clustering the report used --
close enough to the published 0.0221/0.0270 to trust this is auditing the same claim.

## (a) As published: (cell, prompt) pooled -- 3200 pseudo-clusters, true n=200

first=0.0219 CI(0.0213, 0.0226)  last=0.0248 CI(0.0239, 0.0258)
**non-overlapping growth: True** -- reproduces the published "clean non-overlapping-CI growth" claim, confirming it rests on the same inflated clustering as P0-5.

## (b) True prompt-level, unfiltered -- n=200 real prompts -- CONFOUNDED, not a valid test

first=0.0219 CI(0.0198, 0.0241)  last=0.0248 CI(0.0223, 0.0276)
growth CI (paired) = (-0.0003, 0.0062), excludes zero: **False**

**Not evidence against growth.** Later buckets contain fewer contributing prompts (not every sequence
reaches `max_tokens=64`), so this mixes the within-sequence position effect with the difference between
prompts that ran long and prompts that didn't. An uninterpretable confound, not a competing result.

## (c) True prompt-level, survivorship-controlled (ALL 16 cells reach pos>=60) -- n=114 -- THE VALID TEST

first=0.0201 CI(0.0176, 0.0226)  last=0.0246 CI(0.0221, 0.0273)
growth CI (paired) = (0.0010, 0.0080), excludes zero: **True**

**This is the methodologically correct test**, not one of two co-equal readings: a fixed cohort
contributing to every bucket makes the across-bucket comparison within-sequence by construction.

**Bucket-coverage check** (does the >=60 threshold leave partial coverage in the last bucket, exactly
where the effect lives?): global max position = 63. Of the 1824 (prompt, engine
config) pairs in this cohort, 1824 reach the full position 63 --
**clean: True**. No partial-bucket composition drift.

**Survives, real but fragile** -- growth CI excludes zero but the lower bound sits close to zero at
n=114, and the claim is scoped to the 114/200 = 57% of prompts reaching near-full length, not the general case.

## Verdict

The published reversal, as computed, is unsupported (invalid `(cell, prompt)` clustering -- see (a)).
The methodologically correct analysis (c), with bucket coverage verified clean, shows the effect
survives: **real, narrow, and fragile**, not the robust corpus-wide reversal originally claimed. The
unfiltered analysis (b) is not competing evidence against this -- it is confounded and uninformative
either way, not a second valid reading.
