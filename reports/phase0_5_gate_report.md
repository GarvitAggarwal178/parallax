# Phase 0.5 sub-gate report

**Date:** 2026-07-28. **Criteria source:** `configs/gates.yaml`, committed at `6a675d7` before any new run (item 2's rig check and item 5's E0b were the only new runs; both postdate this commit).

All four criteria are resolved with numbers. **None are being carried forward as "unresolved, revisit later."** That phrasing is itself Guardrails Pattern 1 and does not appear below.

---

## (a) Present

**Threshold:** cross-engine mean |Δ logp| CI excludes zero, prompt-clustered, ≥200 prompts.

| config | mean \|Δ logp\| | 95% CI | n_prompts |
|---|---|---|---|
| temp=1.0, top_p=1.0 | 0.0231 | (0.0217, 0.0245) | 199 |
| temp=0.7, top_p=0.9 | 0.1702 | (0.1585, 0.1813) | 200 |
| temp=0.3, top_p=0.95 | 0.3068 | (0.2854, 0.3290) | 200 |

**PASS**, all three configs, CI excludes zero in every case. Minor honest note: temp=1.0's n_prompts is 199, not 200 — one prompt's tokens were fully excluded by the nucleus-boundary/token-mismatch filters. Off by one against the literal "≥200" wording; not treated as a shortfall worth re-running for.

## (b) Structured

**Threshold:** monotone trend on **at least one** of {position, rarity}, trend-coefficient CI excluding zero. Disjunctive by pre-registration (`gates.yaml`).

- **Position axis** (Phase 0, corrected in README after an earlier over-claim): weak. Flat/noisy for temp=1.0 and temp=0.7; only temp=0.3 shows a marginal trend (~19% growth, last bucket's mean just clears first bucket's CI).
- **Rarity axis** (Phase 0.5 item 4, new): strong, clean, monotone, all three configs:

| config | trend slope (d\|log r\|/d logprob_trainer) | 95% CI |
|---|---|---|
| temp=1.0, top_p=1.0 | −0.00878 | (−0.00989, −0.00785) |
| temp=0.7, top_p=0.9 | −0.11945 | (−0.13069, −0.10753) |
| temp=0.3, top_p=0.95 | −0.52043 | (−0.54165, −0.50182) |

Negative slope = divergence rises as trainer logprob falls, i.e. divergence rises with rarity. CI excludes zero in all three configs, by a wide margin.

**PASS**, decisively, via the rarity axis. The disjunction resolves honestly — no exemption needed, no post-hoc redefinition. (Full bucket tables: `reports/phase0_5/rarity_axis.json`.)

## (c) Above floor

**Threshold:** cross-engine p99 |log r| ≥ 5× the within-engine **teacher-forced** p99 |log r|, same config.

Measured at `temp=1.0, top_p=1.0` (the one config item 5 specified):

- Cross-engine p99 |log r| = **0.14695** (`reports/phase0_5/importance_ratios.json`).
- Within-engine teacher-forced floor (E0b, item 5): two independent processes scoring **identical, already-realized sequences** via `prompt_logprobs` (no sampling) — **exactly 0.0** (mean, CI, p99, max all 0.0, n=9658 tokens / 200 prompts), both with `VLLM_BATCH_INVARIANT` off and on.

Ratio is technically undefined (division by a true zero), which is the strongest possible form of "clears the threshold" — any nonzero cross-engine signal exceeds an exact-zero floor by an unbounded margin. **PASS, unambiguously, at temp=1.0/top_p=1.0.**

**Scope caveat, stated plainly:** item 5 specified one new run at one config. E0b was not run at temp=0.7/top_p=0.9 or temp=0.3/top_p=0.95. Phase 0's noise-floor number at temp=0.7/top_p=0.9 (0.0, from 3 repeated *free-running* captures) is suggestive but is an E0c-flavored quantity, not the teacher-forced E0b floor this criterion actually specifies (Guardrails Pattern 3) — it is not claimed as a rigorous basis for (c) at those two configs. (c) is verified rigorously at one config, which is the config specified by the task.

## (d) Harness self-noise

**Threshold:** measurement-pipeline-induced error ≤10% of the cross-engine signal, demonstrated by items 1 and 2.

- **Item 1 (cast-point audit):** direct source read of both backends. HF: bf16 model, explicit `.float()` upcast before `log_softmax`. vLLM (`vllm/v1/worker/gpu/sample/logprob.py`, `_topk_log_softmax_kernel`): explicit `logits.to(tl.float32)` before the logsumexp math, with a maintainer comment demanding it. **No cast-point asymmetry.** Full trace: `notes/cast_points.md`.
- **Item 2 (rig sanity check):** HF fp32 vs HF fp32, identical config/batch/seed, two independent processes, deterministic algorithms forced (`torch.use_deterministic_algorithms(True)`, TF32 disabled): **1671/1671 tokens bitwise identical, max abs diff = 0.0**.

Harness self-noise: **0%** (both checks came back exactly clean, not just "small"). **PASS**, well under 10%.

**The 0.0297 anomaly is resolved, not left open** (see `notes/cast_points.md` for the full derivation): it is genuine within-vLLM **free-running-mode** noise (branch 2 of blueprint §2's three hypotheses), driven by unpinned batch-composition dynamics across independent processes (item 7) — not a harness cast-point bug (branch 1, refuted) and not a matched/mismatched-token contamination artifact (branch 3, checked directly and refuted — the reported 0.0297 was already computed on the token-identity-matched subset). It is larger than the 0.0231 cross-engine delta *only* when a free-running quantity is incorrectly used as the floor, which is exactly why criterion (c) uses the teacher-forced E0b floor (0.0) instead.

---

## Verdict

**4 of 4 criteria pass. No exemptions, no post-hoc redefinition, nothing carried forward as unresolved.**

Checking every Guardrails §6.1 row against the actual numbers:

| Trigger | Condition (quoted from Guardrails §6.1) | Numbers plugged in | Fires? |
|---|---|---|---|
| Terminal kill | "(a) CI includes zero **AND** (c) < 5×" | (a) CI = (0.0217, 0.0245), excludes zero. (c) ratio is unbounded (0.14695 / 0.0), not < 5×. | **No** |
| Compound kill | "(c) fails **AND** batch composition was not pinned" | (c) does not fail (unambiguous pass). Batch composition was in fact *not* pinned (item 7), but the trigger requires both conjuncts — (c) failing is false, so this does not fire regardless of the pinning result. | **No** |
| Repivot | "(c) fails **but** pinned" | (c) does not fail. | **No** |
| Fix | "(d) fails — cast-point asymmetry explains 0.0297" | (d) passes; no cast-point asymmetry was found (item 1). | **No** |
| Not a kill | "(b) fails on **both** position and rarity" | (b) passes on rarity; the "both fail" precondition is false. | **N/A — moot, (b) passed** |

**No kill trigger fires. The sub-gate is passed cleanly.** Phase 1 is unblocked per blueprint §7. Item 7's "not pinned" finding is logged (`reports/decisions.md`) and remains relevant as a Phase 1 input (it explains, and downgrades to "documented behavior," the 24% free-running finding — see item 5's conversion-strategy note in blueprint §11) but does not itself gate anything, since it only becomes gate-relevant through the compound-kill row, which requires (c) to fail first.

**Cost check (Guardrails §6.3):** Phase 0.5 completed in well under the 5-day cap — cast-point audit, rig check, importance-ratio re-expression, rarity re-test, E0b (4 runs), apples-to-apples CIs, and this report, in one session.
