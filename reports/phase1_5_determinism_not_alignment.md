# Determinism ≠ alignment: the conflation nobody separates

**A planned deliverable, extracted now that a tight teacher-forced CI makes it publishable (per the external review's revised path). Reports the numbers as computed — the result landed differently than the review anticipated, and that difference is stated plainly, not smoothed over.**

## The claim being tested

vLLM's `VLLM_BATCH_INVARIANT` mode is documented (blueprint §2 evidence ledger) as making the engine self-consistent — the same request produces the same output regardless of what else is in the batch. It is easy to conflate "the engine agrees with itself" with "the engine agrees with the trainer." They are different quantities, measured differently, and this project can now report both with real numbers instead of assuming one implies the other.

## Quantity 1: engine self-consistency (E0c, free-running, Phase 0/1)

At `temperature=1.0, top_p=1.0`, two independent fresh vLLM processes given the identical seed and config disagree on which token gets sampled **24.0%** of the time (2290/9539 tokens). With `VLLM_BATCH_INVARIANT=1`, this drops to **exactly 0.0%** (0/9670 tokens, bitwise identical across two independent runs) — confirmed directly in Phase 0 with a purpose-built repeat test, not inferred.

**This is a complete collapse of a large effect.**

## Quantity 2: trainer↔engine divergence (Phase 1.5, teacher-forced, this session)

Same `VLLM_BATCH_INVARIANT` flag, but now measured as its main effect on cross-engine divergence (mean |log r| vs a matched HF reference) in the teacher-forced 2⁵ factorial — the tight-CI instrument this writeup needed to be publishable:

| | mean \|log r\| (marginalized over the other 4 factors) |
|---|---|
| `VLLM_BATCH_INVARIANT` off | 0.01538 |
| `VLLM_BATCH_INVARIANT` on | 0.01601 |

**Effect (on − off): +0.00063, 95% CI (+0.00031, +0.00096), CI excludes zero.** Real, not noise — but tiny: 1.5% of the factorial's total explained variance, against the `lm_head_precision` factor's 97.6%.

## What this actually shows — stated plainly, not as predicted

The external review's framing anticipated this would land as "shows no measurable effect on trainer↔engine divergence" — a clean zero, making the conflation point by simple absence. **That is not what the tight CI shows.** The CI excludes zero. There *is* a measurable effect.

But look at what kind of effect: a flag that takes self-consistency from 24% mismatch to bitwise-perfect (0%) moves trainer-engine divergence by 0.00063 — on a baseline of ~0.015, roughly a 4% relative shift — **and in the wrong direction**: turning on the flag that fixes self-consistency very slightly *increases* divergence from the trainer, not decreases it.

This is arguably a **sharper** version of the conflation warning than a flat null would have been. It is not "determinism has no bearing on alignment." It is: **a flag can completely fix an engine's agreement with itself while doing essentially nothing — or the wrong thing — for its agreement with the trainer.** Determinism is not a proxy for alignment, even a noisy one; here it points in the opposite direction from alignment, at a scale two orders of magnitude smaller than its effect on self-consistency (24 percentage points vs 0.0006 absolute log-ratio units — the two quantities aren't even the same kind of measurement, which is itself part of the point: nothing licenses comparing them as if one predicts the other).

**Plausible mechanism, stated as a hypothesis, not a finding:** batch-invariant kernels typically trade a locally-optimized reduction/scheduling path for a determinism guarantee. It is not surprising that a more constrained, less input-dependent numerical path could land marginally further from an independently-computed HF reference, even while being perfectly self-consistent. Not verified further this session — flagged as the natural next question if this line of work continues.

## Bottom line

Both quantities are now reported with real, matched-scale CIs, not asserted. The self-consistency collapse (24%→0%) is unambiguous and large. The trainer-engine effect is real (CI excludes zero) but tiny and in the direction opposite to what "fixing determinism should help alignment" would predict. Report both numbers together, always — that is the whole point of this comparison, and of the conflation it's meant to prevent (Guardrails Part 1, Pattern 3: name the quantity, never let one stand in for the other).
