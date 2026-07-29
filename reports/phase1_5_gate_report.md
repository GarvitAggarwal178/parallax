# Phase 1.5 gate report — LM-head precision falsification test

**Date:** 2026-07-29. **Criteria source:** `configs/gates.yaml`, Phase 1.5 section, committed at `3e19283` before any Phase 1.5 run.

**Headline verdict up front, stated plainly, not hedged:** **Outcome C — fail-and-stop.** The lm_head_precision effect is real (CI excludes zero, tight, unambiguous) but lands on a knife-edge relative to the pre-registered ±0.005 practical-significance bound, not clearly inside or outside it. Per the pre-registered rule, this is C by definition, and per the session cap, this is final — no extension, no second attempt.

---

## Setup verified before the run

- **Mechanism confirmed against vLLM source**, not assumed: `hf_overrides={"head_dtype": "float32"}` keeps `hidden_states` and `lm_head.weight` bf16-stored; only the final projection matmul accumulates in fp32 (`vllm/model_executor/layers/logits_processor.py`, `torch.mm(..., out_dtype=torch.float32)` on CUDA). Confirmed `torch.float32` is in `current_platform.supported_dtypes` (not silently falling back).
- **HF-side replicated the same semantics**, not a full-model fp32 pass: Qwen2.5-0.5B ties `lm_head.weight` to `embed_tokens.weight` (confirmed: same tensor). Casting the parameter in place would also corrupt input embedding lookups — instead, `hidden_states` computed in bf16 via `model.model(...)`, then the final projection computed explicitly at bf16 or fp32 depending on condition. Verified: two implementations of the fp32 path (slow per-token cast vs. cast-once) give bitwise-identical results (max diff 0.0), and the bf16-path decomposition matches Phase 0's original `model(...).logits` forward pass to within expected bf16 non-associativity (7/9394 tokens >0.001 diff, consistent with the project's own core thesis about bf16 path-dependence, not a bug).

## The central result

**lm_head_precision main effect (bf16 − fp32, mean |log r|), teacher-forced, 32-cell 2⁵ factorial:**

- Point estimate: **+0.00508**
- 95% CI: **(+0.00475, +0.00540)**
- Narrow-null bound (pre-registered): **±0.005**

The CI is tight (width 0.00065) and excludes zero decisively — this is not the wide, inconclusive CI the original free-running dtype check produced (CI (−0.0107, +0.0212), width 0.032, spanning zero). The direction matches the literature's prediction (fp32 head reduces divergence). But the CI's lower bound (0.00475) sits just inside the ±0.005 bound and its upper bound (0.00540) sits just outside it — it clears neither "confidently below the practical-significance threshold" (outcome B) nor "confidently above it" (outcome A). **Outcome C by the pre-registered rule, applied exactly as written, not adjusted for how close it came.**

Full effects table (31 effects, 5-factor 2⁵ design): `reports/phase1_5/e2_variance_decomposition.json`. `lm_head_precision` accounts for 97.6% of the factorial's total explained variance — every other factor and interaction is small by comparison (`batch_invariant` next at 1.5%, everything else <0.3%).

**A bug was found and fixed before this result was trusted**: the outcome-classification code's check for outcome A had an inverted sign (checked for the CI being confidently *below* −0.005, the "fp32 makes it worse" direction, instead of confidently *above* +0.005, the "fp32 helps" direction the pre-registration means). For this specific data both the buggy and corrected checks happen to agree (neither fires — outcome falls to C by elimination either way), so the reported outcome is unaffected, but the code was fixed regardless rather than left wrong because it happened not to bite this time.

## What this means for Phase 1's "fundamental bf16 accumulation" claim

**It survives, but only provisionally — this is not the clean resolution the review's outcome-B framing described.** A confidently-nonzero, correctly-directioned effect that sits right at the edge of a pre-registered materiality bound is not the same as a confirmed tight null. The honest statement: at 0.5B scale, on this corpus, LM-head precision has a real but small effect on trainer-engine divergence (roughly 0.005 out of a total apples-to-apples baseline of ~0.023–0.029 established in Phase 0/1 — on the order of 20-25% of the total signal, not negligible), and Phase 1's factorial (which didn't test this axis at all) was measuring something that excludes a real contributor. The "fundamental, unattributable bf16 accumulation" framing from Phase 1's gate report is not disproven, but it can no longer be stated as if LM-head precision were ruled out — it wasn't tested until now, and now that it has been, it explains a non-trivial, if not dominant, slice.

## Determinism ≠ alignment (extracted this session, tight CI, reported separately: `reports/phase1_5_determinism_not_alignment.md`)

`VLLM_BATCH_INVARIANT` eliminates E0c self-inconsistency completely (24.0% → 0.0%, a full collapse). Its effect on trainer-engine divergence, now measured with the same tight teacher-forced instrument: **+0.00063, CI (+0.00031, +0.00096), excludes zero** — real, but tiny (1.5% of factorial variance vs. lm_head's 97.6%), and in the *wrong* direction (turning on the flag that fixes self-consistency very slightly increases divergence from the trainer). This landed differently than the review's framing anticipated ("shows no measurable effect") — the tight CI found a real effect, not a clean zero. Reported as computed, not adjusted to match the prediction.

## Phase 1.5 kill conditions, numbers plugged in

| Condition (from `gates.yaml`) | Numbers | Fires? |
|---|---|---|
| Wide CI (outcome C) → stop, writeup only, no third attempt | CI is tight (width 0.00065), not wide — but lands as C per the boundary rule, not per CI width. The *kill condition's spirit* (don't extend, don't try again) applies regardless of why it's C. | **Applies: STOP, writeup only.** |
| fp32 head collapses to near-oracle (outcome A) | Did not occur — CI lower bound (0.00475) does not clear +0.005. | No |
| No upstream response in 3 weeks | Issue #50292 filed 2026-07-29, same day. Too soon to evaluate this session. | Not yet evaluable |

## What happens next, per the pre-registered sequencing

Per `gates.yaml`'s `next_after_this_gate` and the review's own sequencing: dose-response, version-regression, and LoRA characterization stay out of scope until this gate's writeup gets external traction (or the 3-week no-response clock resolves). This report and `reports/phase1_5_determinism_not_alignment.md` are the milestone — not a completed Phase 2. No further Phase 1.5 runs this session, per the explicit one-session cap, regardless of how close the central result came to a cleaner outcome.
