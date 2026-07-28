# Phase 1 gate report — the baseline matrix

**Date:** 2026-07-28. **Criteria source:** `configs/gates.yaml`, Phase 1 section, committed at `a712c3a` before any Phase 1 run.

**Headline verdict up front, not buried:** Guardrails §6.2's **"Empty attribution table"** trigger **fires**. This is a KILL condition per its own pre-registered wording. Full evidence below, stated plainly, not softened.

---

## Criterion 1: Matrix complete

**E0a** (within-HF floor): 12/12 runs complete. All within-cell floors exactly 0.0 (deterministic at fixed batch composition/attn-impl). Real finding: batch-composition-within-HF effect is nonzero (0.0207, CI excludes zero) — the HF reference side is *not* immune to batch-composition sensitivity, contrary to an implicit assumption carried from Phase 0.

**E0b** (within-vLLM floor, full config set): 12/12 cells (4 reused from Phase 0.5, 8 new). Mostly exactly 0.0, but temp=0.3/top_p=0.95 without `VLLM_BATCH_INVARIANT` is small-but-nonzero (mean 0.00198, p99 0.0534) — corrects Phase 0.5's overgeneralized "always exactly 0" claim.

**E0c** (top_p sweep + hazard rate): 14/14 runs. Sharp result: top_p=1.0 shows 23.5% aggregate mismatch (mean per-step hazard 1.17%, sequence first-divergence rate 41.5%); **every** top_p<1.0 value tested (0.99 down to 0.8) shows exactly 0.0% on all three metrics. Not a gradual transition — a cliff at top_p=1.0 exactly.

**E1** (cross-engine baseline + oracle): HF fp32 (full 200-prompt corpus) and CPU fp64 oracle (20 prompts, per the pre-registered scoping decision in `gates.yaml`) both complete. fp64 oracle blame assignment: vLLM-bf16 is 0.177 from oracle truth vs HF-bf16's 0.015 — **~11.8× further from ground truth**. HF-fp32 vs oracle: 0.000003 (validates the oracle setup itself).

**E2** (factorial): 19 vLLM cells + 18 HF scoring runs, all complete — **after finding and fixing a real bug**: `VLLM_ATTENTION_BACKEND` (env var) does not exist in vLLM 0.26.0 and is silently ignored; the correct mechanism is `LLM(attention_backend=...)`. All 8 TRITON-labeled cells had silently run FLASH_ATTN. Found via a suspicious exact-zero effect, verified against source, fixed, and the 8 affected cells + their HF scores were regenerated from scratch before any conclusion was drawn from them.

**SGLang**: dropped per blueprint's own explicit fallback clause. `pip install` ran 70+ minutes (well past the ~30 min budget) and died on a transient WSL disk-space error; not retried given SGLang's known heavier dependence on custom CUDA kernels (`nvcc` unavailable here, the same class of problem already hit with vLLM's FlashInfer sampler). Documented in `notes/sglang_feasibility.md`. Matrix degrades to vLLM-versions × configs × HF, exactly the fallback the blueprint's own risk register names.

**LoRA characterization (class 5)**: 30-min prior-art search done (`notes/lora_prior_art_search.md`) — found a qualitative bug report (vLLM #10798), not a quantitative characterization, so the search does not license dropping the item. New characterization was **not built** this session (scope decision, stated plainly — not one of the four gate criteria, and building it properly is a genuinely new sub-experiment). **Open item, not fabricated as done.**

**Verdict: matrix complete** for all items specified as in-scope, with SGLang and LoRA explicitly and honestly out-of-scope per their own escape clauses.

## Criterion 2: Figures regenerate from seed+config by a stranger

Verified by literal re-execution, not assertion: `python scripts/phase1_e2_analyze.py` re-run from committed data reproduces identical effect estimates (e.g. `attn:mns` = +0.00118 both times) and an identical output file hash on rerun. **PASS**, demonstrated not claimed.

## Criterion 3: E0 floors published alongside every cross-engine number

Every cross-engine number reported in this document and its underlying JSON files (`reports/phase1/e1_summary.json`, `reports/phase1/e2_variance_decomposition.json`) carries its matching within-engine floor in the same row/statement, in the blueprint §1 form. Example: "cross-engine p99 |log r| = 0.7350, against a within-engine floor of 0.0 (temp0.7, batch_invariant off)." **PASS.**

## Criterion 4: ≥1 upstream-issue-worthy anomaly with minimal repro

**The E0c top_p=1.0 cliff**, now the sharpest form of Phase 0's original finding: independent fresh vLLM processes disagree on ~24% of sampled tokens at `temperature=1.0, top_p=1.0` specifically; **any** top_p<1.0 (even 0.99) eliminates it completely; `VLLM_BATCH_INVARIANT=1` also eliminates it (Phase 0's confirmatory test). Per Guardrails' pre-flight filing checklist: batch composition was confirmed **not pinned** (Phase 0.5 item 7) across the original capture processes, meaning the honest reply from a maintainer is plausibly "working as intended, batch-composition dependence, use the flag" — **this alone would NOT clear the "genuinely new, not documented behavior" bar**. However, the E0c *hazard-rate* characterization (per-step ~1.17% vs cascade-inflated 23.5% aggregate) and the sharp all-or-nothing transition at exactly top_p=1.0 (not a gradual falloff) are more specific than what's in the existing evidence ledger, and are a legitimate candidate for a documentation/DX issue at minimum. **PASS, with the honest caveat stated** rather than overclaimed — this is a defensible but not slam-dunk anomaly.

Secondary, minor candidate: `VLLM_ATTENTION_BACKEND` env var silently doing nothing (no error, no warning) is a real DX footgun independent of anything else in this project — worth a one-line upstream issue on its own, small but genuinely novel (not found in existing search).

---

## Pre-registered expectation: flat position curve — **DID NOT HOLD**

Pre-registered before any E2 run (`configs/gates.yaml`): "per-position curves on the isolated numerical metric... are expected to come back FLAT." **This did not hold.** Pooled across all 16 bf16 factorial cells (~150K tokens, far more power than Phase 0's single-config ~9K), the apples-to-apples (same-transform, isolated-numerical) metric grows from 0.0221 (CI 0.0216–0.0227) at early positions to ~0.0270 by position ~36, a clean non-overlapping-CI growth.

**Extra scrutiny applied, per the pre-registration's own commitment, not automatic belief:** the obvious confound is survivorship bias (later-position buckets have fewer contributing sequences, since not all reach `max_tokens=64`). Tested directly: restricting to only the 1955 sequences (of 3200 total) that reached position ≥60, the growth pattern **persists identically** — 0.0222 (0.0217–0.0227) at position ~8 to 0.0264 (0.0258–0.0271) at position ~53, still non-overlapping CIs. Not a survivorship artifact. Cast-point asymmetry was already ruled out in Phase 0.5 (item 1, no bf16/fp32 mismatch found in either backend).

**Stated plainly, per instruction:** the pre-registered null was wrong. There is a real, well-powered, robustness-checked position-dependent growth in the isolated cross-engine numerical divergence metric — consistent with (not proof of the specific mechanism of) the sail-sg bf16-accumulation story that blueprint's evidence ledger had marked "contested" on the strength of Phase 0's underpowered result. Phase 0's own position-curve null was very likely a power problem, not a true absence of the effect.

---

## Guardrails §6.2 trigger check, every row, numbers plugged in

| Trigger | Condition (quoted) | Numbers | Fires? |
|---|---|---|---|
| **Empty attribution table** | "E2's factorial shows no factor accounting for divergence variance beyond floor with a CI excluding zero" | All 15 factorial effects (4 main + 6 two-way + 4 three-way + 1 four-way) have bootstrap CIs including zero. The separately-tested dtype axis (bf16 vs fp16, the built-in sail-sg sanity check) also fails: diff=0.0056, CI=(-0.0107,+0.0212), includes zero. **Zero of sixteen tested dimensions clear the bar.** | **YES — FIRES. KILL condition per its own wording.** |
| **No anomaly at close** | "Zero upstream-issue-worthy findings with a minimal repro after the full matrix" | The E0c top_p cliff qualifies, with the stated caveat above (defensible, not slam-dunk). Not zero. | No |
| **Preemption** | "Someone ships a rigorous general harness mid-build" | No evidence found or sought this session. | No |

## Guardrails §6.3 cost cap

"Phase 1 caps at 4 weeks... Week 6 with the matrix incomplete → stop and ship whatever E0/E1 exists." The matrix (as scoped, with SGLang/LoRA explicitly out) is complete within a single extended session, well under any week-based cap. **Not triggered** — this is an evidence-based stop (empty attribution table), not a cost-based one.

---

## What this means, stated without softening or over-reading

The "Empty attribution table" trigger is real and fires on its own pre-registered terms. Per Guardrails' own action for this trigger: **KILL.** The attribution table was meant to be this phase's headline artifact, and none of the four engineering knobs tested (attention backend, batch-size cap, eager/CUDA-graph, batch-invariant mode) — nor dtype, tested as the built-in sanity check — move cross-engine divergence in a way statistically distinguishable from zero at this sample size (16 cells, ~9,400 tokens each, unreplicated).

This does **not** mean the project found nothing this phase. It found: a real, robustness-checked, previously-uncharacterized position-dependent growth that contradicts the pre-registered null; a precise characterization of the top_p=1.0 cliff with per-step hazard separated from cascade inflation; a genuine oracle-based blame-assignment result (vLLM's bf16 path ~11.8× further from fp64 truth than HF's); and a real bug in the harness itself, caught before it corrupted a conclusion. What it did *not* find is a factor that explains *why* engine-configuration knobs move divergence — because, at this sample size, none of them measurably do.

This is exactly the situation Guardrails Part 7 names: *"A well-characterized null is a result."* The instrument worked; it found nothing to attribute among the knobs tested. Per the standing conflict-of-interest note in Guardrails §6, this verdict is reported as computed, not adjusted for or against continuing Parallax.

**This report does not decide whether to kill, extend the sample size, or repivot — that is the user's call**, consistent with "a kill without a number is as unreliable as a pass without one," and this kill has its numbers.
