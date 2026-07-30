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

## (b) True prompt-level, unfiltered -- n=200 real prompts

first=0.0219 CI(0.0198, 0.0241)  last=0.0248 CI(0.0223, 0.0276)
growth CI (paired) = (-0.0003, 0.0062), excludes zero: **False**

**Does not survive.** Bucket CIs overlap; growth CI includes zero.

## (c) True prompt-level, survivorship-controlled (ALL 16 cells reach pos>=60) -- n=114

first=0.0201 CI(0.0176, 0.0226)  last=0.0246 CI(0.0221, 0.0273)
growth CI (paired) = (0.0010, 0.0080), excludes zero: **True**

**Survives, narrowly** -- a real but much smaller effect than published, visible only in this restricted subset.

## Verdict: neither of the two clean outcomes

This is not "the reversal stands" and not "the pre-registered null stands." At the true, unfiltered
sample (n=200 prompts) the growth claim does not hold. Restricted to prompts where every one of the
16 engine configs happened to generate to near-full length, a smaller, real, CI-excluding-zero growth
effect remains. That restriction is a genuine survivorship filter of the same *kind* the original
report's own robustness check was meant to rule out -- except that check was itself computed under the
flawed (cell,prompt) clustering, so it did not actually establish robustness. Whether this narrower
subset result reflects a real (if smaller) position-accumulation effect, or a residual survivorship
bias the original check failed to catch, is not resolved by this audit and needs its own targeted
analysis, not a verdict issued under time pressure.

**Recommended interim status:** position accumulation at 0.5B is CONTESTED, not verified and not
falsified. State the three numbers above plainly; do not round this off to either prior narrative.
