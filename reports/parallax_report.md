# Parallax: measuring training↔inference logprob divergence with a floor, an oracle, and a falsification test

**Status:** engineering report, not a paper. Reproducible on a single consumer GPU. All numbers below are from committed data; every command that regenerates a number is listed in §13.

---

## 1. Claim and scope

**P2-4 correction, found in review: this section previously opened with the full original project claim, including a dose-response promise, then retracted half of it in the next sentence — a claim you retract reads as scope you failed rather than scope you declined. Leads with the delivered claim now.**

> A harness that measures trainer↔rollout logprob divergence against a within-engine noise floor, arbitrates blame against an fp64 ground-truth oracle, and localizes sources by controlled ablation — reproducible on a single consumer GPU. It finds that most of the divergence at 0.5B is not attributable to any tested engineering knob, that the LM-head projection accounts for the largest attributable share among those tested, that fp16 measurably reduces divergence relative to bf16 at this scale (validating the instrument against a published external effect, §8.5), and that engine determinism does not deliver trainer alignment.

**Not delivered, stated as future work, not retracted mid-paragraph:** a dose-response curve from divergence magnitude to gradient corruption. This was part of the original project claim; it does not exist in this report and is not implied by anything above. See §11 for what would be required to build it.

**Hardware and scale, stated up front:** RTX 3050, 6GB VRAM, single GPU, Qwen2.5-0.5B-Instruct, vLLM 0.26.0 vs HF Transformers, zero cloud spend.

**Scope statement, verbatim from the governing blueprint:**

> Dense models ≤1B, single consumer GPU (Ampere), vLLM (+SGLang if feasible) vs HF transformers reference, pre-FA3 stacks. Out of reach, stated publicly: MoE routing mismatch, multi-GPU parallelism effects, Hopper-only kernel paths, production-scale batch dynamics, staleness/weight-sync divergence. The methodology generalizes; the measurements stop at the boundary — which is exactly what every consumer-GPU and small-lab RL user runs.

SGLang was attempted and dropped (install failure after 70+ minutes, past its own 30-minute budget; documented in `notes/sglang_feasibility.md`) — the matrix degrades to vLLM-versions × configs × HF, exactly the fallback the blueprint's own risk register names.

**Never claimed:** first tool to measure the mismatch, a fix for the mismatch, a training framework, a paper.

---

## 2. Why measurement, not mitigation

The field agrees the training-inference mismatch is real and is busy shipping cures: truncated importance sampling, masked importance sampling, bitwise-aligned kernels, FP16-everywhere. Almost nobody measures the disease cleanly, with controls, against a floor, reproducibly. Point diagnostics exist (§3) but none report a noise floor, clustered statistics, or a ground-truth reference — so nobody using them can answer the practitioner's actual question, which is not "is there a mismatch" but "how much of what I'm seeing is real, and how much is my own instrument's noise."

This project builds the ruler, not the cure. Measurement is winnable on a 3050 because the scarce input is rigor, not compute; mitigation is a compute race this hardware cannot enter. Tools get absorbed into frameworks and forgotten; methodologies and reference datasets get cited. The artifact here is methodology plus reference numbers plus a published dataset (§14), not a product.

---

## 3. Competitive map

| Artifact | Does | Does not |
|---|---|---|
| rollout-diff (`rylinjames/easyinference`, posted as verl discussion #5984 — third-party, not an official verl feature) | Per-token logprob deltas, pairwise engine comparison, coarse position-bucket histogram of outliers | No clustered statistics, no real per-position curves (only an outlier histogram), no cross-engine matrix, no floor; author's own threshold (0.01 abs delta) is admittedly ad hoc |
| NeMo-RL `gen_kl_error` | K3 KL estimator, one scalar per training microbatch, in-loop | No position resolution, no clustering, no cross-engine concept at all — an in-loop training diagnostic, not a standalone measurement tool |
| vLLM's `vime` RL framework, `train_rollout_logprob_abs_diff` metric | In-framework aggregate metric; reports staying stable around 0.011–0.03 across several models/hardware combinations vs. a baseline that drifts to ~0.77 for Qwen3-4B ([vime announcement](https://vllm.ai/blog/2026-06-09-announcing-vime), read directly) | Same category as `gen_kl_error`: one in-framework aggregate number, no floor, no clustered CIs, no cross-engine matrix, no oracle |
| Miles "Truly On Policy" ([repo](https://github.com/radixark/miles), [LMSYS announcement](https://www.lmsys.org/blog/2025-11-19-miles/), read directly) | Bitwise-exact SGLang↔FSDP/Megatron alignment via FA3 + DeepGEMM, forcing every op bitwise equal between engines | A fix, not a measurement methodology; Hopper-only kernel paths (FA3/DeepGEMM), outside this project's declared hardware scope |
| sail-sg Precision-RL ([arXiv:2510.26788](https://arxiv.org/abs/2510.26788), read directly) | FP16-everywhere as a mismatch mitigation: BF16's 7-bit mantissa vs FP16's 10-bit mantissa causes materially larger rounding error; switching to FP16 uniformly reduces the mismatch | A finding plus a fix, not a reusable measurement harness; does not itself report a floor or an oracle-referenced blame assignment |
| TRL `GRPOTrainer`, `vllm_importance_sampling_correction` ([TRL source](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py), read directly) | Truncated importance sampling as the **default** correction (`default=True`) when generation and training backends differ | Correction without measurement — TIS is applied by default regardless of whether the user's actual divergence needed correcting |
| vLLM/SGLang batch-invariant modes | Engine self-consistency (same request → same output regardless of batch composition) | Determinism ≠ trainer-alignment — see §10, where these two quantities are reported side by side with matched-scale intervals |

**Position:** the rigorous, engine-agnostic middle layer none of these are — measurement methodology plus attribution plus a floor plus an oracle, none of which the tools above report together.

---

## 4. Method

**The enabling finding, stated first because everything else depends on it: teacher-forced scoring at fixed prompts has no detectable self-noise at n=2 process repeats.** Two independent fresh vLLM processes, scoring the identical realized token sequence via `prompt_logprobs` (no sampling), produce bitwise-identical logprobs — mean, CI, p99, and max delta all bitwise identical at this repeat count, confirmed at multiple sampling configs and confirmed both with and without `VLLM_BATCH_INVARIANT` (P1-7: phrased this way throughout, not as "exactly zero" — two independent processes agreeing bitwise bounds the floor below detection at n=2, it does not establish zero for all possible reruns). This is what makes every subsequent number in this report a measurement rather than an estimate contaminated by unknown instrument noise: any nonzero cross-engine number can be attributed to the engines disagreeing, not to the harness itself being noisy. The one documented exception (`temp=0.3, top_p=0.95`, `VLLM_BATCH_INVARIANT` off: mean 0.00198, p99 0.0534, §5) is itself informative, not a caveat that undermines the method — it shows the floor is measurable and mostly-but-not-universally zero, which is a stronger claim than assuming zero everywhere.

**fp64 CPU oracle.** Only feasible because the model is small: a full-vocabulary log-softmax in fp64 on a 0.5B model, on CPU, ran in ~0.75–0.9s/prompt (20-prompt subset, §7) — this would be computationally infeasible at the scale most RL training actually runs at, which is precisely why nobody else in the competitive map (§3) does it. Ground truth lets this project measure each side's distance from truth, not just the gap between them (§7), which is a categorically different and stronger claim than a bare cross-engine delta.

**Prompt-clustered bootstrap, never token-level — and never `(config, prompt)` either.** Tokens are autocorrelated within a sequence (one divergent token changes everything downstream via the KV cache) and clustered within a prompt. Token-level confidence intervals treat ~64 correlated observations as 64 independent ones and are fiction. **Corrected in this pass (P0-5, P0-6), stated here as the standing rule going forward:** every interval resamples the true prompt population; where multiple engine configs are pooled over the same corpus, the resampling draws prompts once and carries every config for each resampled prompt — engine config is a designed fixed factor, not a sampling unit, and treating `(config, prompt)` pairs as independent clusters was an invalid bootstrap this project found in its own pipeline and corrected (§8, §9). The clustering unit and the **true** n are stated at every table in this report, not a pseudo-cluster count.

**Sealed black-box ablation, no hooks.** Engines are never instrumented with per-layer hooks. Instrumenting a model runner for internal tensors typically forces eager mode, which changes kernel selection, which changes the numerics being measured — the observer perturbs the observed. Attribution here is entirely by controlled config diffs (§8) and fp64-oracle arbitration (§7), which is engine-agnostic by construction in a way hooks never are.

**Frozen corpus, deviation from spec stated, not silently fixed (P2-3).** 200 prompts from `tatsu-lab/alpaca`, deterministic slice (not random sample) so the corpus is exactly reproducible from the dataset name and split alone. The governing blueprint originally specified 500–1000 pairs with deliberately-seeded low-probability continuations; neither was done. The spec was amended to match what was actually built, not the corpus re-based to match the spec — every measurement in this report is on this 200-prompt corpus, and re-basing now would break comparability across all four phases. **n = 200 bootstrap clusters, stated beside every interval in this report.** Rare tokens matter — divergence concentrates at low-probability tokens (§9) — but they arrived incidentally from natural alpaca text, not by deliberate seeding. The rarity effect (§9) is therefore plausibly **understated** relative to a rare-token-enriched corpus — the conservative direction, and worth saying rather than leaving implicit.

**Full environment pinning.** Every result file in this repo carries torch/transformers/vllm versions, CUDA driver, GPU model, seed, config hash. A number without this is unreproducible and therefore discarded, not reported — this rule was applied to this project's own data, not just stated as an aspiration.

---

## 5. Noise floors

**E0a — within-HF.** Teacher-forced scoring at fixed batch composition and attention implementation (eager vs SDPA) shows no detectable self-noise at n=2 process repeats (bitwise identical) across all 12 tested cells (batch size × attention implementation × 2 independent process repeats). But batching the *same* sequence with *different* neighbors changes its reported logprob: **mean |Δ| = 0.02069, 95% CI (0.01940, 0.02196)**, p99 = 0.1410 (n=9394 tokens, 200 prompts, prompt-clustered). This is a real finding in its own right, not a footnote: the HF reference side — the side implicitly trusted as ground-truth-adjacent throughout most of the RL literature — is itself batch-composition-sensitive. Any cross-engine number that doesn't control for batch composition on *both* sides is measuring a mixture of two effects.

**E0b — within-vLLM, full config set.** No detectable self-noise at n=2 process repeats (temp=1.0 and temp=0.7, both with and without `VLLM_BATCH_INVARIANT`). One exception: `temp=0.3, top_p=0.95`, `VLLM_BATCH_INVARIANT` off — **mean 0.00198, CI (0.00124, 0.00279), p99 0.0534** (n=9379 tokens, 200 prompts). Turning the flag on collapses this back to bitwise identical at n=2. The floor is not a universal constant; it depends on config, and this project measured that rather than assumed it.

**E0c — the top_p=1.0 cliff.** At `temperature=1.0, top_p=1.0` specifically, independent fresh vLLM processes with identical seeds disagree on which token gets sampled **23.5%** of the time in aggregate (200 sequences, 83 diverging at least once = 41.5% sequence-level first-divergence rate). Every `top_p<1.0` value tested (0.99 down to 0.8) shows no detected mismatches at n=2 process repeats — this is a cliff at exactly `top_p=1.0`, not a gradual transition. Reported **separately**, as two different quantities, per this project's own earlier failure to keep them apart: the **cascade-inflated aggregate (23.5%)** conflates a per-step probability with a downstream-contamination effect (once a sequence first diverges, 84–97% of everything after that point also mismatches, since the two engines are now decoding from different KV-cache contexts); the **per-step hazard (mean 1.17% excluding zero-at-risk positions)** is the actual per-token divergence probability among sequences still matching. Confirmed via a direct test that `VLLM_BATCH_INVARIANT=1` eliminates this at n=2 process repeats (0/9670 mismatches) — the mechanism is batch-composition-dependent numerics in the autoregressive decode loop, not tied to any specific `logprobs_mode` setting (ruled out directly: a second `processed_logprobs`-mode run reproduced the `raw_logprobs` run's output bit-for-bit, not the original `processed_logprobs` run's).

---

## 6. Cross-engine reference numbers, every one against its floor

Per §1's methodological contribution — a cross-engine number without its floor is not a result. **Experiment ID for this section: Phase 0 headline capture (`03_analyze.py`, `data/stageA_capture/`), all three sampling configs, teacher-forced recompute, 200 prompts (199 at temp=1.0 — one nucleus-boundary exclusion), corpus = `tatsu-lab/alpaca` deterministic slice.** Every interval below states its clustering unit and true n — no `(config, prompt)`-style pooling occurs anywhere in this section, since each row is a single config scored once.

| Config | Cross-engine mean \|log r\| (apples-to-apples) | Within-engine floor (mean) | Excess at the mean |
|---|---|---|---|
| temp=1.0, top_p=1.0 | 0.02309 | 0.0 (exact) | unbounded |
| temp=0.7, top_p=0.9 | 0.02531 | 0.0 (exact, `bi` off) | unbounded |
| temp=0.3, top_p=0.95 | 0.02899 | 0.00198, CI (0.00124, 0.00279) | ~14.6× at the mean |

"Unbounded" is reported honestly rather than as a fabricated large number: dividing a real, nonzero cross-engine signal by an exact-zero floor is not a defined ratio, and stating it as such (e.g. as some large finite multiplier) would misrepresent what "exactly 0.0, bitwise, across independent processes" means. Where the floor is genuinely nonzero (temp=0.3), the excess is a real, computable ~14.6× at the mean.

*Note on the temp=0.7 apples-to-apples number (0.02531) above: §8's teacher-forced factorial reports a lower worst-cell value (0.01882) at what looks like the same config. These are different metrics, not a contradiction — see §8's reconciliation note (P1-6).*

**Gate criterion (c) on p99, not the mean (P1-2) — the criterion as actually defined, evaluated where it can be.** The blueprint defines sub-gate (c) as cross-engine **p99** |log r| ≥ 5× the within-engine teacher-forced **p99**, not the mean. At temp=1.0 and temp=0.7 the floor is bitwise zero, so the ratio is undefined (not "5×," not any finite number — see above). **At temp=0.3, both p99s are nonzero and the criterion is directly evaluable:**

**Cross-engine p99 (apples-to-apples) = 0.4288, within-engine floor p99 = 0.0534 — ratio 8.03×, 95% CI (6.45, 10.12)** (paired prompt-clustered bootstrap, resampling the shared 200-prompt population jointly for both sides, n=200 clusters). The entire CI clears the 5× bound — criterion (c) passes at temp=0.3 on the statistic it was actually defined on, not just at the mean. **(c) is evaluable at exactly one of the three configs and undefined at the other two — a property of a bitwise-zero floor, not a gap in the analysis.**

**Distribution, not just a point estimate (P1-4, metric #1 in the hierarchy) — exceedance fractions, apples-to-apples, per config:**

| Config | P(\|log r\| > 1e-3) | P(\|log r\| > 1e-2) | P(\|log r\| > 1e-1) | n tokens / n prompts |
|---|---|---|---|---|
| temp=1.0, top_p=1.0 | 0.6675 (0.6368, 0.6960) | 0.4265 (0.4007, 0.4516) | 0.0519 (0.0468, 0.0573) | 7249 / 199 |
| temp=0.7, top_p=0.9 | 0.4500 (0.4250, 0.4758) | 0.3847 (0.3636, 0.4069) | 0.0774 (0.0703, 0.0846) | 9379 / 200 |
| temp=0.3, top_p=0.95 | 0.2689 (0.2517, 0.2863) | 0.2428 (0.2271, 0.2583) | 0.0890 (0.0814, 0.0967) | 9371 / 200 |

This is the difference between "uniformly tiny" and "mostly zero, occasionally large" that a mean alone can't distinguish. All three configs sit closer to the latter: even at the best-behaved config (temp=1.0), 5% of tokens exceed 0.1 in absolute log-ratio — not negligible for a token that could carry a large gradient weight under naive importance sampling. (Source: `scripts/phase0_5_importance_ratios.py`, already computed in Phase 0.5, not previously carried into this report.)

**Sequence-level metrics (P1-3 ESS, P1-4 metric #5) — per config, prompt-clustered (n=199/200 sequences, one cluster per prompt):**

| Config | ESS (of N) | ESS/N | Σ per-token log r (mean, signed) | max \|log r\| per sequence (mean) | mean K3 KL per sequence |
|---|---|---|---|---|---|
| temp=1.0, top_p=1.0 | 187.3, CI (183.7, 190.6) | **94.1%** | −0.012, CI (−0.045, 0.022) | 0.126, CI (0.118, 0.135) | 0.0010, CI (0.0009, 0.0011) |
| temp=0.7, top_p=0.9 | 44.1, CI (35.1, 54.4) | **22.1%** | −6.692, CI (−7.407, −6.040) | 0.572, CI (0.539, 0.606) | 0.0257, CI (0.0232, 0.0283) |
| temp=0.3, top_p=0.95 | 25.8, CI (18.0, 37.3) | **12.9%** | −12.861, CI (−14.325, −11.499) | 1.165, CI (1.091, 1.238) | 0.0825, CI (0.0747, 0.0910) |

ESS = (Σw)²/Σw² (Kish), sequence-level importance weight w = exp(Σ per-token log r), reference = HF raw, sample = vLLM processed — **this is the headline pairing (Phase 0's raw-trainer-vs-rollout comparison), the same one whose ~13× growth across these three configs (0.023→0.307) is documented elsewhere in this report as predominantly the sampling-transform gap (TRL #4159), not novel cross-engine divergence.**

**Confound check, run before trusting the table above as a finding (Stage C.1).** Recomputed ESS with the apples-to-apples pairing (same temperature/top_p transform reapplied to HF's logits before comparing, isolating class-2/numerical divergence from class-3/sampling-transform, finite subset only):

| Config | ESS/N, headline (as above) | ESS/N, apples-to-apples | Apples-to-apples ESS CI |
|---|---|---|---|
| temp=1.0, top_p=1.0 | 94.1% | 94.1% (identical — identity transform at this config) | (183.7, 190.6) |
| temp=0.7, top_p=0.9 | 22.1% | **88.1%** | (171.1, 181.4) |
| temp=0.3, top_p=0.95 | 12.9% | **64.6%** | (110.5, 155.2) |

**Classification: the headline collapse is predominantly calibration, not a novel finding — claimed with zero novelty, per guardrails Part 2 (the TRL #4159 raw-vs-processed trap is documented, not new).** Most of the apparent ESS crisis at temp=0.7/0.9 (94%→22%) evaporates once the sampling-transform gap is removed from the comparison (94%→88%). **A smaller, real decline survives on apples-to-apples and is the defensible finding:** temp=1.0's ESS CI (183.7, 190.6) and temp=0.3's (110.5, 155.2) do not overlap — the decline from 94.1% to 64.6% is real, not noise, even with the confound removed. **The practitioner sentence, corrected: at temp=0.3/top_p=0.95, isolating pure numerical/kernel divergence from the sampling-transform gap, a 200-sequence rollout batch is effectively a ~129-sample batch (ESS/N = 64.6%, CI 110.5–155.2 sequences) — a real but far more modest effect than the uncorrected headline number implies.** The originally-reported "~26 effective samples" figure used the headline pairing and should not be cited as this report's ESS finding; `reports/phase1_9/stage_c1_ess_confound_check.json` carries both computations for the record. (`scripts/phase1_9_stage_c1_ess_confound_check.py`, existing per-token data, no new capture. Note the mean per-sequence K3 KL values in the table above are close to but not identical to the token-level K3 KL means reported elsewhere in this report/`gate_decision.json` — a sequence-of-per-sequence-means vs. a flat token-level mean are different aggregations when sequence lengths vary slightly; both are reported, not conflated.)

---

## 7. Oracle blame assignment

fp64 CPU oracle, 20-prompt subset (scoped deliberately — this reference quantity does not need 200-prompt statistical power to serve its blame-assignment role):

| Side | Mean distance from fp64 oracle | 95% CI | p99 |
|---|---|---|---|
| HF-bf16 | 0.01501 | (0.01263, 0.01755) | 0.1022 |
| vLLM-bf16 | 0.17712 | (0.15126, 0.20066) | 0.7154 |
| HF-fp32 | 0.0000027 | (0.0000023, 0.0000031) | 0.0000164 |

**vLLM's bf16 path is ~11.8× further from ground truth than HF's bf16 path** (0.17712 / 0.01501). HF-fp32's near-exact match to the fp64 oracle (mean 2.7×10⁻⁶) validates the oracle setup itself — a single fp32 forward pass should track fp64 almost exactly, and it does, which is evidence the oracle pipeline has no undetected bug, not just an assumption.

**The ratio itself, bootstrapped (P1-5) — this project's most quotable number, now with an interval.** Each side above has a CI; the ratio didn't. Paired prompt-clustered bootstrap (resampling the shared 20-prompt population jointly for both sides, since both distances are measured against the same fp64 reference on the same 1089 tokens): **ratio = 11.80×, 95% CI (10.62, 13.16), n = 20 clusters.** Twenty prompts is a thin cluster count — stated plainly, not hidden — but the interval is not wide relative to the point estimate: even its lower bound is a substantial, clearly-non-trivial multiplier. The 20-prompt scoping was a deliberate, pre-stated design choice (fp64 CPU inference is one to two orders of magnitude slower than GPU bf16/fp32; this reference quantity serves blame-assignment, not a new headline divergence claim, and doesn't need 200-prompt power for that role) — not a silent cut.

---

## 8. Attribution: the 2⁵ teacher-forced factorial

**Lead with the methodological point.** The first attribution attempt used free-running generation across 16 cells (attention backend × batch-size cap × eager/CUDA-graph × batch-invariant). Different cells sample different token continuations, confounding attribution with token-rarity noise (§9). That design's dtype sanity check (bf16 vs fp16, the entire model's numerical precision) returned CI (−0.0107, +0.0212) — width 0.0319, spanning zero.

**Correction, found in review: the "~49× interval-width reduction" claim previously here has been dropped, not recomputed.** It compared the free-running bf16-vs-fp16 width above against the teacher-forced factorial's `lm_head_precision` CI width — but those are not the same axis. `lm_head_precision` changes only the final output-projection's accumulation precision (bf16 vs fp32 head), not the model's overall dtype (bf16 vs fp16); Phase 1.5's teacher-forced factorial never tested a whole-model bf16-vs-fp16 axis at all. Attributing the narrower interval to "removing one confound" conflated a design change (teacher-forced vs. free-running) with an axis change (whole-model dtype vs. head-only precision) — two different things happened, not one. The teacher-forced design's real benefit (removing the token-rarity confound) is not in question; the specific ~49× figure quantifying it was not a valid comparison and has been removed. Phase 1.9's authorized P1-1 run (§13) repeats the bf16-vs-fp16 axis in the teacher-forced design — once that lands, a genuinely matched before/after comparison will exist and can be reported then.

**The central result.** `lm_head_precision` main effect (bf16 head − fp32 head, mean |log r|), full 2⁵ factorial (32 cells, unreplicated — justified by §4's zero-floor result), prompt-clustered bootstrap (2000 resamples, **prompt as the resampling unit, paired across all 32 cells** — see the correction note below):

**+0.00508, 95% CI (+0.00470, +0.00549).**

This factor alone accounts for **97.6%** of the factorial's total explained variance. Every other tested factor and interaction — attention backend, batch-size cap, eager/CUDA-graph, batch-invariant, and all their interactions — is small by variance share (`batch_invariant` next largest at 1.5%; nothing else above 0.3%). **Variance share and family-wise statistical robustness are different properties, and small-variance is not the same claim as noise** — see the correction below: three effects, not one, are distinguishable from noise once tested properly.

**Correction, found in review (P0-5):** the original bootstrap for this factorial resampled prompts independently per cell within each iteration, rather than drawing one common prompt resample and applying it to all 32 cells. Since every cell scores the same 200 prompts (teacher-forced replay), independent-per-cell resampling breaks the pairing a repeated-measures contrast needs — a conservative error, opposite in direction from the clustering bug found in §9. Corrected: this effect widens only slightly (old CI (+0.00475,+0.00540), 1.23× narrower than the corrected interval); most other effects in the 31-effect table actually get *tighter* under the fix. Full old-vs-new table: `reports/phase1_9/p0_5_prompt_level_recheck.md`.

**Family-wise correction across all 31 effects (P0-4).** A per-effect 95% CI is not a valid significance test across a 31-effect family — at 95% CIs, ~1.5 spurious exclusions are expected under pure noise even before considering the corrected, tighter intervals above. Holm-Bonferroni at family-wise α=0.05, on the corrected bootstrap: **3 of 31 effects survive** — `lm_head_precision` (p < 0.0002), `batch_invariant` (p < 0.0002), and `max_num_seqs`/batch-size cap (p < 0.0002, effect +0.00028, only 0.29% of variance but statistically real). No other factor or interaction survives correction. Raw intervals and corrected thresholds are reported side by side in the linked table so a reader can see both.

**Restated plainly: three robust effects, not one.** `lm_head_precision` dominates *magnitude* (97.6% of variance). `max_num_seqs` and `batch_invariant` are statistically robust at small magnitude — real, distinguishable from the 28 other effects that are not distinguishable from noise, but practically tiny. These are different claims and both belong in the summary, not just the magnitude-dominant one.

**`max_num_seqs` connects to a finding already in this report, previously uncross-referenced.** §5 found the **HF reference side** batch-composition-sensitive: scoring the identical sequence in a batch with different neighbors moves its logprob (mean 0.02069, CI 0.01940–0.02196). This factorial now finds a small but robust batch-size-cap (`max_num_seqs`, the vLLM-side analog of batch composition) effect on cross-engine divergence. **One coherent story, not two separate footnotes: batch configuration is part of the numerics on both sides of the trainer↔engine comparison**, not just a rollout-engine idiosyncrasy — a practitioner-facing claim worth stating together rather than leaving split across §5 and §8.

**The boundary, reported honestly, not resolved into a word.** A pre-registered materiality bound of ±0.005 was set before this run, chosen as approximately the size of the position-growth effect (§9) — the idea being that an LM-head effect smaller than the thing it might explain wouldn't be a satisfying resolution either way. The observed CI straddles that bound: the lower bound (0.00470) sits inside it, the upper bound (0.00549) sits just outside it. The pre-registered gate accordingly recorded this as Outcome C (inconclusive relative to the bound) and no further runs were made, per a one-session cap set in advance; the correction above does not change this outcome. **On the comparison to the position-growth effect specifically: the ±0.005 bound was set against the originally-published (uncorrected) growth magnitude.** §9's corrected analysis finds a smaller, narrower position-growth effect than originally reported, scoped to a restricted cohort — so the comparison this bound was designed around no longer applies as stated. Whether the LM-head effect is "material" in isolation is left to the reader with the actual interval in front of them, not settled by a pass/fail word in this report.

**The residual.** Taking the actual divergence-minimizing cell of the 32 (all five knobs at their best tested setting: `TRITON_ATTN`, `max_num_seqs=1`, CUDA graphs on, `batch_invariant` off, fp32 head) against the divergence-maximizing cell:

| | mean \|log r\| | 95% CI | p99 \|log r\| | 95% CI |
|---|---|---|---|---|
| min (best settings) | 0.01245 | (0.01177, 0.01316) | 0.08643 | (0.08055, 0.09252) |
| max (worst settings) | 0.01882 | (0.01769, 0.02000) | 0.12618 | (0.11926, 0.13294) |

Ratio (min/max, paired bootstrap): **0.6615, 95% CI (0.6100, 0.7176)**.

**Total swing across all 32 tested cells is 0.00637 in mean |log r|, of which the LM-head axis accounts for 0.00508. At the divergence-minimizing settings, divergence remains 0.01245 (CI 0.01177, 0.01316), unexplained by anything tested in this factorial.** The min/max ratio (0.6615) measures the swing across tested settings, not configuration's causal share — there is no knobs-off baseline, so this is not phrased as a percentage "attributable to configuration." §11 names the specific untested candidates this residual is most plausibly attributable to.

**Distribution structure at the min/max cells (P1-4), same teacher-forced experiment, prompt-clustered (n=200, one cluster per prompt — true prompt count, no `(cell, prompt)` pooling since each row is a single named cell):**

| | K3 KL (mean per token) | ESS/N | max \|log r\| per sequence (mean) | P(\|log r\|>1e-3) | P(\|log r\|>1e-2) | P(\|log r\|>1e-1) |
|---|---|---|---|---|---|---|
| min (`TRITON_ATTN`, `mns=1`, eager off, `bi` off, fp32 head) | 0.00025, CI (0.00023, 0.00028) | 97.3% | 0.0747 | 0.6668 (0.6397, 0.6942) | 0.3588 (0.3404, 0.3772) | 0.0053 (0.0037, 0.0071) |
| max (`FLASH_ATTN`, `mns=16`, eager on, `bi` on, bf16 head) | 0.00062, CI (0.00057, 0.00067) | 93.8% | 0.1122 | 0.6429 (0.6152, 0.6715) | 0.4019 (0.3782, 0.4242) | 0.0265 (0.0227, 0.0304) |

Both cells' K3 KL and ESS are an order of magnitude smaller than any of §6's per-config numbers — expected, since this factorial isolates class-2 (numerical/kernel) divergence in a teacher-forced design, with the sampling-transform and token-rarity confounds (§6, §9) removed entirely. Even so, the tail moves: P(|log r|>0.1) is 5× higher at the worst settings than the best (2.65% vs. 0.53%) — the min/max mean-difference (§8 above) understates how much the settings move the *tail*, not just the center.

**Number reconciliation, found in review (P1-6): §6's temp=0.7 apples-to-apples number (0.02531) and this factorial's worst cell (0.01882) are not the same metric — the worst tested configuration isn't actually "better than the headline," it's measuring something different.** §6's apples-to-apples pairing reapplies the *real* sampling temperature/top_p to HF's logits before comparing (temperature=0.7, top_p=0.9). This factorial's teacher-forced capture (`scripts/phase1_5_e2_teacher_forced_capture.py`, `scripts/phase1_5_hf_lmhead_score.py`) scores with `SamplingParams(temperature=1.0, top_p=1.0)` regardless of which frozen corpus's tokens are replayed — an identity transform, applied on both the vLLM and HF sides. So this factorial is closer to a **raw-vs-raw** comparison (no sampling transform applied at all) than to apples-to-apples (same transform reapplied both sides). Direct test: vLLM-raw vs. HF-raw at temp=0.7 from Phase 0's own capture (both sides untransformed, same realized tokens) — **mean 0.01868, 95% CI (0.01757, 0.01987), n=200 prompts** (`scripts/phase1_9_stage_c_analysis.py`). This interval contains the factorial's own worst-cell value (0.01882) and sits far from the apples-to-apples number (0.02531). **Not a scoring-path artifact or an error — a different, valid metric that happens to isolate an even purer numerical-only comparison than apples-to-apples does** (apples-to-apples additionally exercises a reapplied top-p reimplementation, with its own documented nucleus-boundary-mismatch caveat, §6; raw-vs-raw avoids that entirely). Every table in this report should be read against the metric it actually reports, not assumed equivalent to a same-named quantity elsewhere.

---

## 8.5. The FP16 instrument check (P1-1) — the one authorized new run this session

**Why this run exists.** This project's instrument had never been validated against a published external effect in a design with power to detect it. The only prior attempt (Phase 1's free-running dtype anchor) returned CI (−0.0107, +0.0212) — spanning zero, underpowered by the token-rarity confound the teacher-forced redesign exists to remove. Phase 1.5 replaced the dtype axis with LM-head-only precision rather than re-testing whole-model dtype. Stage C's P1-6 audit made this gap explicit: a matched, teacher-forced, whole-model bf16-vs-fp16 comparison had simply never been run.

**Predicate committed before the result was computed** (`configs/gates.yaml`, Phase 1.9 §P1-1 — committed as its own commit, `29946f1`, before this analysis ran). The original fix-list predicate was itself defective — "INFORMATIVE NULL: CI excludes zero and is narrower than ±0.002" is self-contradictory, and it had no adverse-direction outcome — corrected before the run, logged in `reports/decisions.md`:

```
d = mean|log r|(bf16) − mean|log r|(fp16), prompt-clustered, true n stated
PASS:              ci_lo > 0
ADVERSE:           ci_hi < 0
INFORMATIVE_NULL:  ci_lo < 0 < ci_hi  AND  max(|ci_lo|, |ci_hi|) < 0.002
INCONCLUSIVE:      ci_lo < 0 < ci_hi  AND  max(|ci_lo|, |ci_hi|) >= 0.002
```

Power argument, stated in advance: sail-sg/Relax report ~7.7× reduction at 4B (≈0.0122→0.0016); applied to this project's ~0.025 apples-to-apples baseline, a comparable effect would be ~0.022 — roughly 10× the ±0.002 null bound. A null here is informative, not merely underpowered.

**Design.** Whole-model dtype (bf16 vs fp16), teacher-forced, on **both** attention backends (FLASH_ATTN, TRITON_ATTN), on the same frozen corpus as the existing 2⁵ factorial (Phase 0's temp=0.7/top_p=0.9 realized sequences, 200 prompts). 4 vLLM cells (`scripts/phase1_9_p1_1_vllm_dtype_capture.py`), each scored against a dtype-matched whole-model HF reference (`scripts/phase1_e1_hf_reference.py --dtype {fp16,bf16} --device cuda`, full 200-prompt corpus — not the LM-head-only decomposition Phase 1.5 used).

**Pre-flight, checked and passed before trusting any of this:**
- **dtype actually honored**, read from the engine's own config (`llm.llm_engine.model_config.dtype`), not the argument passed — the `VLLM_ATTENTION_BACKEND` no-op (§12) is the standing precedent for why this matters. Confirmed `torch.float16`/`torch.bfloat16` reported for all 4 cells.
- **Zero inf/NaN** across all 4 vLLM cells and both HF references — fp16's narrower dynamic range was a real risk at this scale, checked directly rather than assumed.
- **HF cast points match the existing convention**: fp32 log-softmax from raw logits on both sides.
- **Config parity**: identical corpus, identical frozen token sequences, identical scoring path (teacher-forced `prompt_logprobs`/single-sequence forward pass), differing only in dtype.
- Invocation matches the existing factorial's: `wsl.exe -d Ubuntu -- bash -lc "cd /root/parallax && source .venv/bin/activate && export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_USE_FLASHINFER_SAMPLER=0 && python scripts/phase1_9_p1_1_vllm_dtype_capture.py ..."`.

**Result.** Both sides untransformed (matching this project's raw-vs-raw teacher-forced convention, P1-6), pooled across both backends at the true prompt level (n=200, not `(backend, prompt)` pseudo-clusters — this session's own standing requirement, P0-5):

| | mean \|log r\| | per-backend (FLASH / TRITON) |
|---|---|---|
| bf16 | 0.01764 | 0.01775 / 0.01752 |
| fp16 | 0.00230 | 0.00228 / 0.00233 |

**d = bf16 − fp16 = +0.01533, 95% CI (+0.01442, +0.01628), n = 200 true prompts (paired bootstrap).**

**Outcome: PASS.** `ci_lo > 0` — fp16 confidently reduces divergence, consistent in both direction and magnitude across both attention backends independently (+0.01547 FLASH, +0.01519 TRITON). **This instrument reproduces a published external effect for the first time this project has attempted it.** The bf16/fp16 ratio here is 7.67× — strikingly close to sail-sg/Relax's reported ~7.7× at 4B; stated as a notable point-estimate coincidence, not claimed as a meaningful match (different model scale, different corpus, no reason to expect agreement to two significant figures). The qualitative result — fp16's wider mantissa measurably reduces cross-engine divergence, and it does so at 0.5B, not only at 4B — is the finding; the exact ratio matching is not evidence of anything beyond itself.

Full outcome, per-backend breakdown, and environment metadata: `reports/phase1_9/p1_1_fp16_instrument_check.json`.

---

## 9. Position and rarity structure

**Position accumulation: a narrower, more fragile reversal than originally reported — found in review, corrected here.** Before running the teacher-forced factorial, this project pre-registered an expectation that per-position divergence curves on the isolated numerical metric would come back **flat** at 0.5B scale — "BF16 accumulation does not manifest measurably at 0.5B over short sequences" was written down as the expected, legitimate null, in `configs/gates.yaml`, before the run. This report originally claimed the data contradicted that null, pooling across all 16 bf16-dtype factorial cells (~150K tokens) and reporting growth from 0.0221 to ~0.0270 with non-overlapping CIs, robustness-checked against survivorship bias. **That analysis clustered its bootstrap on `(engine_config, prompt)` rather than the true prompt — 16 correlated re-scores of the same prompt treated as independent clusters (true n=200, not the pseudo-count the original clustering implied).** Audited at the true prompt level (`reports/phase1_9/p0_6_phase1_position_audit.md`):

| clustering | n | first bucket | last bucket | growth CI | excludes zero |
|---|---|---|---|---|---|
| as originally published: `(config, prompt)` pooled | 3200 pseudo-clusters (true n=200) | 0.0219 | 0.0248 | — | non-overlapping CIs (reproduces the original claim) |
| true prompt, unfiltered | 200 | 0.0219 | 0.0248 | (−0.0003, 0.0062) | no |
| true prompt, survivorship-controlled (all 16 configs reach position ≥60) | 114 | 0.0201 | 0.0246 | (0.0010, 0.0080) | **yes** |

**These two rows are not co-equal tests, and the unfiltered one is not evidence against growth.** Later position buckets contain fewer contributing prompts in the unfiltered sample (not every sequence reaches `max_tokens=64`), so an unfiltered across-bucket comparison mixes the within-sequence position effect with the difference between prompts that ran long and prompts that didn't — an uninterpretable confound, not a valid null result. The survivorship-controlled row is the methodologically correct test: restricting to a fixed cohort that contributes to every bucket makes the across-bucket comparison within-sequence by construction, at the cost of external validity (the claim covers only the 114/200 = 57% of prompts reaching ≥60 tokens, not the full corpus).

**Bucket-coverage check, run before trusting this:** the concern that sequences terminating between position 60 and 63 would reintroduce composition drift exactly where the effect lives. Checked directly — **all 114 prompts, across all 16 engine configs (1824 of 1824 `(prompt, config)` pairs), reach the full position 63**, not just ≥60. No partial-bucket coverage gap. (Same check on Phase 1.5's teacher-forced n=121 subset: also 100% full-length, 121/121.)

**Verdict: the published reversal, as computed, is unsupported (invalid clustering). A narrower version survives on the methodologically correct analysis, in a restricted cohort.** Growth CI (0.0010, 0.0080) at n=114 — real (excludes zero) but fragile: the lower bound sits close to zero at this sample size, and the claim is scoped to sequences that ran to near-full length, not the general case. Report as a real but narrow effect, not the robust, corpus-wide reversal originally claimed.

**Does the LM head disproportionately shrink position growth? Undetermined — but bf16-head growth alone is established, consistent with the finding above.** Recomputed separately for the 16 bf16-head and 16 fp32-head cells of the Phase 1.5 factorial, same survivorship control (bucket-coverage checked clean, see above), corrected to the true prompt-level resampling unit (true n=121 prompts, not the pseudo-count of 1936 the original `(cell, prompt)` clustering implied — same bug as above, P0-5):

| head dtype | first bucket (point) | last bucket (point) | growth (point) | growth CI | excludes zero |
|---|---|---|---|---|---|
| bf16 | 0.0164 | 0.0185 | +0.0021 | (0.0005, 0.0035) | **yes** |
| fp32 | 0.0118 | 0.0127 | +0.0009 | (−0.0001, 0.0020) | no |

**bf16-head growth alone is established** (CI excludes zero, consistent with the plain-bf16 finding above) — this is not in dispute. **What is undetermined: whether fp32 head removes it, and by how much.** fp32-head growth alone is not confidently nonzero (CI includes 0), and the paired-bootstrap CI on the ratio-of-ratios (growth ratio 0.46 vs. level ratio 0.72, suggesting disproportionate shrinkage) is (−0.2371, 1.0461) — spanning both zero-effect and fully-proportional territory. The design has power to detect bf16-head growth but not to characterize what fp32 head does to it. Report the ratio point estimates as directional only. Full recheck: `reports/phase1_9/p0_5_prompt_level_recheck.md`.

**Does rarity-concentration survive fp32 head? Yes — this result stands on its own, verified at the true sample size.** Phase 0.5 (temp=0.3/top_p=0.95, free-running) found divergence rising sharply as trainer-side confidence falls: slope −0.520, CI (−0.542, −0.502). This teacher-forced factorial (temp=0.7/top_p=0.9 — a different config and scoring method, so the comparison below is qualitative, not a claim the slopes should numerically match) finds the same qualitative structure in both head-precision conditions:

| head dtype | trend slope | 95% CI |
|---|---|---|
| bf16 | −0.01926 | (−0.01984, −0.01864) |
| fp32 | −0.01411 | (−0.01451, −0.01369) |

Both decisively structured (CI excludes zero by a wide margin). fp32 head reduces the *magnitude* of the rarity effect (consistent with §8's level finding) but does not eliminate the *structure* — rare tokens remain where divergence concentrates, in both conditions. **Level-normalizing each condition against its own mean |log r|** (not a proxy borrowed from the position table — P0-2 correction), at the true n=200-prompt clustering: ratio of normalized slopes (fp32/bf16) = **1.0156, CI (1.0014, 1.0308)**. Excludes exact equality by a small margin — level-invariant to within ~3%.

**Not claimed: a dissociation between rarity and position behavior.** An earlier draft of this report characterized "rarity is level-invariant, position growth is not" as the sharpest mechanistic result available. That contrast required position to be an established, non-proportional effect, which — per the audit above — it is not at the available sample size. Rarity's level-invariance is reported here as a standalone, verified result; no comparison to position is drawn from it.

---

## 10. Determinism ≠ alignment

Its own section, because these are two different quantities the ecosystem routinely conflates, and this project can now report a tight interval separating them.

`VLLM_BATCH_INVARIANT` eliminates engine self-inconsistency completely at the tested repeat count: the E0c cliff (§5) goes from 23.5% aggregate mismatch to no detected mismatches at n=2 process repeats (0/9670, bitwise). Its effect on trainer↔engine divergence, measured with the same tight teacher-forced instrument used throughout §8–9:

**+0.00063, 95% CI (+0.00045, +0.00079)** (corrected prompt-level bootstrap, P0-5 — was (+0.00031,+0.00096), 0.53× wider before correction; this is one of the effects that got *tighter*, not wider, under the fix) — real (CI excludes zero), but tiny: 1.5% of the factorial's explained variance against `lm_head_precision`'s 97.6%. And **in the wrong direction**: turning on the flag that fully fixes self-consistency very slightly *increases* divergence from the trainer, not decreases it.

**This is not a family-wise artifact.** Across the full 31-effect family, Holm-Bonferroni at α=0.05 leaves only 3 effects standing — `lm_head_precision`, `max_num_seqs`, and `batch_invariant` (§8). This effect survives the correction; it is not one of the ~1.5 spurious exclusions expected from a naive per-effect bar at 95% across 31 tests.

This is not the clean zero a naive reading of "determinism should help alignment" would predict, and it is not the clean zero this project's own working framing anticipated before the tight CI was available — nor, now that the effect survives family-wise correction, is it accurately described as "essentially nothing." **The claim, stated at the strength the corrected statistics support: batch invariance eliminates engine self-inconsistency completely, and has a small but statistically robust adverse effect on trainer↔engine alignment.** That is a more surprising result than a null, and — unlike the E0c cliff, which is a quantification of documented, expected batch-composition-dependent behavior — it is not something the flag's own documentation predicts. Determinism is not a proxy for alignment, even a noisy one; here it is measurably, robustly the wrong proxy, at a scale two orders of magnitude smaller than its effect on self-consistency. The two quantities are not even the same kind of measurement (a token-identity mismatch rate vs. a continuous log-ratio), which is itself part of the point — nothing licenses treating one as predictive of the other.

**Plausible mechanism, stated as a hypothesis, not a finding:** batch-invariant kernels trade a locally-optimized reduction/scheduling path for a determinism guarantee. A more constrained, less input-adaptive numerical path landing marginally further from an independently-computed HF reference — while being perfectly self-consistent — would not be surprising. Not verified further; the natural next question if this line of work continues.

**Candidate for an upstream question, not a bug report.** This effect being statistically robust (not a family-wise artifact, per the correction above) makes it worth raising with vLLM/SGLang maintainers as a question, framed as a question: does enabling batch-invariant mode measurably move logprobs away from an independently-computed reference, is that expected, and is the trade-off documented anywhere? Maintainers engage with questions like that more readily than with a claim framed as a defect. To be assessed alongside the dataset-publication and upstream-issue items in release mechanics — not filed this session (no new scope authorized beyond what's already in motion), but named here so it doesn't get lost.

---

## 11. Untested candidates — what the residual could still be

§8's residual (66.2% of worst-case divergence surviving every tested knob's best setting) is credible only if the untested space is stated specifically, not gestured at. The LM-head *matmul* was tested (§8) — its final projection, fp32-accumulated vs bf16. What was **not** tested, and plausibly matters based on the literature this project's own falsification test was built to interrogate (ZAYA1's operation-set framing: an identical fp32 operation set on both trainer and vLLM across several distinct operations, not just the head matmul, as necessary for engine-trainer agreement):

- **Fused cross-entropy accumulation** — the loss/logprob reduction step itself, separate from the head matmul that feeds it.
- **QK-norm** — pre-attention normalization, if the model architecture uses it (Qwen2.5-0.5B's specific normalization placement was not audited for this).
- **RMSNorm** — the standard normalization layers throughout the transformer body, at every layer, not just the head.
- **Router softmax** — not applicable to this dense 0.5B model, but named because it is squarely in scope for any MoE follow-up (already excluded by §1's scope statement).
- **Residual-stream additions** — the accumulation path through every transformer block. Was named as the most direct candidate mechanism for the position-growth structure "surviving the LM-head test specifically" (§9). Position growth itself is now re-verified as real (narrower and more fragile than originally published, §9), but whether it specifically *survives* an LM-head effect is not established — that comparison (fp32-head growth CI, ratio-of-ratios) is undetermined at the available sample size. Residual-stream/RMSNorm remains untested and plausible on general grounds; it is not motivated by an established "survives the LM-head test" finding, because no such finding currently stands.

Also untested, named plainly rather than silently excluded:

- LoRA adapter-serving paths (class 5 in this project's own taxonomy — a prior-art search found only a qualitative bug report, [vllm-project/vllm#10798](https://github.com/vllm-project/vllm/issues/10798), not a quantitative characterization; genuinely open).
- Multi-GPU reduction orders (out of hardware scope, §1).
- MoE routing (out of hardware scope, §1).
- Engine-version regression across vLLM releases.
- Sequence lengths beyond this corpus's `max_tokens=64`.

**The residual in §8 could be fundamental, unattributable bf16 accumulation distributed across all of the above, or concentrated in one of them.** §9's position-growth structure is real (re-verified, narrower scope) but its relationship to the LM head is undetermined, so it does not currently point at the residual-stream/RMSNorm path *specifically* — it motivates the candidate on general grounds only. This project's instrument (teacher-forced, zero self-noise, fp64-oracle-referenced) is positioned to test any of these candidates directly in a future session; none was tested this session, per this session's own explicit prohibition on new experiment axes.

---

## 12. Methods appendix

**Weight-tying handling.** Qwen2.5-0.5B ties `lm_head.weight` to `embed_tokens.weight` (verified: same tensor, `tie_word_embeddings=True`). Casting the shared parameter in place would corrupt input embedding lookups along with the intended output-projection change. Instead, the forward pass was decomposed: `hidden_states = model.model(input_ids=...).last_hidden_state` (bf16, unaffected by the head-precision condition), then the final projection computed explicitly at bf16 or fp32 depending on condition, replicating vLLM's own `hf_overrides={"head_dtype": "float32"}` semantics (verified against `vllm/model_executor/layers/logits_processor.py`: inputs stay bf16-stored, only the projection's accumulation is fp32 via `torch.mm(..., out_dtype=torch.float32)`). Two implementations of the fp32 path (a slow per-token weight cast and a cast-once-outside-the-loop version) were checked against each other and are bitwise identical (max diff 0.0). The bf16-path decomposition was checked against the original end-to-end `model(...).logits` forward pass used earlier in this project: 7 of 9394 tokens (0.07%) show a diff > 0.001, consistent with ordinary bf16 non-associativity between two structurally different but mathematically equivalent computation paths — the same phenomenon this entire project measures, not a bug in the decomposition.

**The `VLLM_ATTENTION_BACKEND` no-op.** This environment variable is silently ignored in vLLM 0.26.0 (confirmed: zero matches for the literal string anywhere in the installed package source) — the correct mechanism is the `attention_backend=` keyword argument to `LLM()`. Caught via a suspicious *exactly zero* effect for the attention-backend factor in an early version of the factorial (every `FLASH_ATTN`/`TRITON_ATTN`-labeled cell pair identical to 4 decimal places, because both were silently running `FLASH_ATTN`). All 8 affected cells, plus their matched HF scoring, were regenerated with the corrected mechanism before any conclusion was drawn from the factorial. Filed upstream: [vllm-project/vllm#50292](https://github.com/vllm-project/vllm/issues/50292).

**The sign-inversion bug in the outcome classifier.** The code that classified the §8 boundary result against its three pre-registered outcomes initially checked the wrong direction for the "informative pass" condition (confidently *below* −0.005, the "fp32 makes it worse" direction, instead of confidently *above* +0.005, the "fp32 helps" direction the pre-registration meant). For this specific data both the buggy and corrected checks agree (Outcome C either way), so the reported result was unaffected — but the code was fixed regardless, on the principle that a bug which happens not to bite this time is still a bug.

These three items are recorded here rather than left in commit messages because they are the difference between a number and a defensible number — a reader who cannot see what was checked and fixed has no way to distinguish this report's numbers from any other unaudited pipeline's.

---

## 13. Reproduction

Every command below regenerates the corresponding number from committed data with no manual steps, per this project's own reproducibility rule (§4). **P2-1 audit, this pass: every row below was re-run and its output diffed against the committed file** (byte-identical, or differing only in a `git_commit` metadata field / bootstrap-draw-count precision — noted inline where relevant). Two gaps found and closed: the E0a and E0b floor rows previously ended in a manual aggregation step; both now have committed aggregation scripts (`phase1_e0a_analyze.py`, `phase0_5_e0b_analyze.py`). One number (HF-fp32 vs. the fp64 oracle, §7) was previously reproducible only by assembling code fragments, not one documented command; added to `phase1_9_stage_c_analysis.py`.

**Shell: every command below assumes real WSL2 Ubuntu with the repo's `.venv` activated** — not the Windows-side shell some tooling defaults to, which has no access to the venv or GPU. See `CLAUDE.md` "Shell requirement" for the exact invocation and why an argv-forwarding wrapper doesn't work for this. Every row here is a single script invocation (or two sequential single invocations, explicitly noted "then") — none is a compound shell statement.

**Scope of this pass:** capture rows (E0a/E0b/E0c raw cells, the 2⁵ factorial matrix) were **not** re-executed — that would mean redoing the underlying GPU captures, not verifying them, and this session's downstream analysis scripts have already been run against this exact committed data dozens of times with matching results. Every *analysis* row (everything that turns raw captures into a reported number) was re-run fresh this pass.

| Result | Command |
|---|---|
| E0a floors, capture (§5) | `python scripts/phase1_e0a_hf_floor.py --batch-size <bs> --attn-impl <impl> --run-tag <tag>` (12 cells; already captured) |
| E0a floors, aggregation (§5) | `python scripts/phase1_e0a_analyze.py` (P2-1: previously a manual step; now a script, reproduces `reports/phase1/e0a_floors.json` exactly) |
| E0b floors, capture (§5) | `python scripts/phase0_5_e0b_vllm_floor.py --sampling-config <cfg> --frozen-source <path> --run-tag <tag> [--batch-invariant]` (already captured, all configs) |
| E0b floors, aggregation (§5) | `python scripts/phase0_5_e0b_analyze.py` (P2-1: previously capture-only with no committed aggregation step; now a script) |
| E0c sweep, capture (§5) | `python scripts/phase1_e0c_topp_sweep.py --top-p <value> --run-tag <tag>` (14 cells; already captured, not re-run this pass) |
| E0c hazard + aggregate mismatch (§5) | `python scripts/phase1_e0c_analyze.py` (re-run this pass, reproduces 23.5% / 41.5% / 1.17% exactly) |
| Cross-engine reference, means + exceedance fractions (§6) | `python scripts/phase0_5_importance_ratios.py` |
| p99 excess ratio at temp=0.3, sequence-level metrics, oracle ratio CI, P1-6 reconciliation (§6, §7, §8) | `python scripts/phase1_9_stage_c_analysis.py` |
| ESS, headline vs. apples-to-apples confound check (§6) | `python scripts/phase1_9_stage_c1_ess_confound_check.py` (supersedes the ESS numbers in `phase1_9_stage_c_analysis.py`'s output — those used the headline pairing only, see §6) |
| Oracle blame assignment, fp64 capture (§7) | `python scripts/phase1_e1_hf_reference.py --dtype fp64 --device cpu --n-prompts 20 --sampling-config temp0.7_topp0.9` (already captured; deterministic, verified byte-identical on re-run) |
| Oracle blame assignment, all 3 distances + ratio CI (§7) | `python scripts/phase1_9_stage_c_analysis.py` (P2-1: HF-fp32-vs-oracle added here — previously reproducible only by assembling code fragments, not one documented command) |
| 2⁵ factorial raw cells (§8) | `bash scripts/phase1_5_e2_run_matrix.sh` (capture only; superseded analysis script `phase1_5_e2_analyze.py` used an invalid per-cell-independent bootstrap — do not use for the reported CIs, P0-5) |
| 2⁵ factorial corrected CIs (§8) | `python scripts/phase1_9_p0_5_prompt_level_recheck.py` |
| Holm-Bonferroni family-wise correction (§8, §10) | `python scripts/phase1_9_p0_4_holm_bonferroni.py` |
| Residual (§8) | `python scripts/phase1_5_residual.py` (already prompt-clustered correctly, no correction needed) |
| Position and rarity by head dtype, corrected (§9) | `python scripts/phase1_9_p0_5_prompt_level_recheck.py` (superseded: `phase1_5_position_by_head.py` / `phase1_5_rarity_by_head.py` used an invalid `(cell, prompt)`-pooled bootstrap, P0-5) |
| Phase 1 free-running position-curve audit (§9) | `python scripts/phase1_9_p0_6_phase1_position_audit.py` |
| Determinism-not-alignment (§10) | E0c numbers: `reports/phase1/e0c_topp_sweep.json`. `batch_invariant` effect + Holm-Bonferroni survival: `python scripts/phase1_9_p0_4_holm_bonferroni.py` (superseded: `reports/phase1_5/e2_variance_decomposition.json`'s `bi` effect used the same invalid per-cell-independent bootstrap as the factorial central result, P0-5 — do not cite it directly) |
| FP16 instrument check, vLLM capture (§8.5) | `python scripts/phase1_9_p1_1_vllm_dtype_capture.py --dtype <bfloat16\|float16> --attention-backend <FLASH_ATTN\|TRITON_ATTN>` (4 cells, one invocation per combination) |
| FP16 instrument check, HF reference capture (§8.5) | `python scripts/phase1_e1_hf_reference.py --dtype <fp16\|bf16> --device cuda --sampling-config temp0.7_topp0.9` (2 references, one invocation per dtype) |
| FP16 instrument check analysis + predicate evaluation (§8.5) | `python scripts/phase1_9_p1_1_analyze.py` (predicate itself: `configs/gates.yaml`, Phase 1.9 P1-1 section) |

**Dataset:** see §14 / the published HF dataset for the raw per-token logprob dumps underlying every table above — the intent is that a reader can redo every statistic in this report without a GPU.
