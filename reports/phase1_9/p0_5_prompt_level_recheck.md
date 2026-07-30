# P0-5: prompt-level bootstrap recheck of every Phase 1.5 pooled quantity

Found in review: two distinct bugs in how the 16-engine-config pooling was
bootstrapped (see script docstring). This recomputes every pooled quantity
with the true prompt as the resampling unit, carrying all engine configs for
each resampled prompt, and tabulates old vs. new for auditability.

## Factorial main effects (2^5 design), old vs. new

| effect | point | old CI | old excl.0 | new CI | new excl.0 | widen factor |
|---|---|---|---|---|---|---|
| head | -0.00508 | (-0.00540,-0.00475) | True | (-0.00549,-0.00470) | True | 1.23x |
| bi | +0.00063 | (+0.00031,+0.00096) | True | (+0.00045,+0.00079) | True | 0.53x |
| mns | +0.00028 | (-0.00005,+0.00060) | False | (+0.00016,+0.00041) | True **CHANGED** | 0.39x |
| eager | +0.00021 | (-0.00011,+0.00056) | False | (+0.00003,+0.00040) | True **CHANGED** | 0.56x |
| eager:bi | +0.00014 | (-0.00019,+0.00047) | False | (-0.00002,+0.00031) | False | 0.51x |
| mns:bi | -0.00014 | (-0.00045,+0.00019) | False | (-0.00027,-0.00001) | True **CHANGED** | 0.41x |
| attn | -0.00012 | (-0.00046,+0.00020) | False | (-0.00026,+0.00001) | False | 0.42x |
| attn:head | +0.00010 | (-0.00022,+0.00043) | False | (+0.00000,+0.00019) | True **CHANGED** | 0.29x |
| attn:mns:bi | +0.00009 | (-0.00023,+0.00041) | False | (-0.00006,+0.00022) | False | 0.43x |
| attn:mns:eager | -0.00008 | (-0.00040,+0.00025) | False | (-0.00020,+0.00004) | False | 0.38x |
| attn:mns | -0.00008 | (-0.00041,+0.00024) | False | (-0.00020,+0.00005) | False | 0.38x |
| mns:eager:bi | +0.00007 | (-0.00024,+0.00040) | False | (-0.00004,+0.00019) | False | 0.35x |
| mns:eager | -0.00007 | (-0.00038,+0.00026) | False | (-0.00018,+0.00004) | False | 0.36x |
| attn:eager | +0.00007 | (-0.00027,+0.00039) | False | (-0.00007,+0.00021) | False | 0.41x |
| mns:eager:bi:head | +0.00005 | (-0.00027,+0.00037) | False | (-0.00003,+0.00014) | False | 0.26x |
| attn:eager:bi:head | -0.00005 | (-0.00039,+0.00027) | False | (-0.00014,+0.00004) | False | 0.28x |
| attn:eager:head | -0.00005 | (-0.00038,+0.00029) | False | (-0.00014,+0.00005) | False | 0.28x |
| attn:mns:eager:bi | +0.00004 | (-0.00028,+0.00036) | False | (-0.00008,+0.00015) | False | 0.37x |
| mns:head | -0.00004 | (-0.00038,+0.00028) | False | (-0.00012,+0.00004) | False | 0.25x |
| attn:bi | +0.00004 | (-0.00029,+0.00038) | False | (-0.00010,+0.00017) | False | 0.41x |
| attn:mns:head | +0.00003 | (-0.00030,+0.00036) | False | (-0.00005,+0.00011) | False | 0.24x |
| bi:head | +0.00003 | (-0.00031,+0.00035) | False | (-0.00007,+0.00013) | False | 0.31x |
| mns:bi:head | -0.00003 | (-0.00036,+0.00031) | False | (-0.00011,+0.00006) | False | 0.25x |
| attn:mns:bi:head | -0.00003 | (-0.00034,+0.00030) | False | (-0.00011,+0.00006) | False | 0.27x |
| attn:mns:eager:head | +0.00002 | (-0.00030,+0.00036) | False | (-0.00006,+0.00009) | False | 0.23x |
| attn:eager:bi | +0.00002 | (-0.00032,+0.00034) | False | (-0.00012,+0.00015) | False | 0.40x |
| eager:bi:head | +0.00002 | (-0.00030,+0.00034) | False | (-0.00008,+0.00012) | False | 0.31x |
| eager:head | -0.00001 | (-0.00035,+0.00032) | False | (-0.00011,+0.00010) | False | 0.31x |
| attn:bi:head | -0.00001 | (-0.00031,+0.00031) | False | (-0.00009,+0.00008) | False | 0.28x |
| attn:mns:eager:bi:head | +0.00001 | (-0.00033,+0.00033) | False | (-0.00007,+0.00009) | False | 0.26x |
| mns:eager:head | -0.00000 | (-0.00032,+0.00031) | False | (-0.00009,+0.00008) | False | 0.26x |

**lm_head_precision (bf16-fp32):** point +0.00508. Old CI (+0.00475,+0.00540) -> outcome C_fail_and_stop. New CI (+0.00470,+0.00549) -> outcome C_fail_and_stop. UNCHANGED.

**batch_invariant:** point +0.00063. Old CI (+0.00031,+0.00096). New CI (+0.00045,+0.00079). Contrary to the pre-correction hypothesis that this effect would lose significance under proper clustering, the corrected (paired, prompt-level) bootstrap makes it MORE tightly estimated and still excludes zero, in the same (wrong) direction.

## Position growth (P0-1), old (config,prompt)-pooled vs. new (true prompt) clustering

True n_prompts = 121 (survivorship-controlled), vs. the old analysis's claimed 1936 (= 16 configs x 121 true prompts).
Bucket-coverage check: global max position = 63; of 1936 (prompt, engine config) pairs in this cohort, 1936 reach the full position 63 -- clean: True. No partial-bucket composition drift.

| quantity | point | new 95% CI (prompt-level) |
|---|---|---|
| level_ratio | 0.7187 | (0.6963, 0.7420) |
| growth_ratio | 0.4601 | (-0.1675, 0.7338) |
| ror | 0.6402 | (-0.2371, 1.0461) |
| bf16_growth | 0.0021 | (0.0005, 0.0035) |
| fp32_growth | 0.0009 | (-0.0001, 0.0020) |

**Verdict: the disproportionate-contribution claim does NOT survive correct clustering.** ratio_of_ratios CI spans both negative values and values above 1; fp32-head growth's CI includes zero. At n=121 true prompts this contrast is underpowered. Report the point estimates as directional/suggestive only, not as a defensible finding.

## Rarity level-normalized slope (P0-2), old vs. new

True n_prompts = 200 (unfiltered).

- bf16 normalized: -1.0562, CI (-1.1781, -0.9658)
- fp32 normalized: -1.0727, CI (-1.1875, -0.9857)
- ratio (fp32/bf16): 1.0156, CI (1.0014, 1.0308)

**Verdict: holds up essentially unchanged.** Ratio CI (1.0014, 1.0308) at true n=200, vs. (1.0093, 1.0218) under the flawed clustering -- barely wider, still excludes exact equality by a small but real margin. Level-invariance-to-within-a-few-percent stands.
