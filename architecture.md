# Parallax — Authoritative Blueprint v3

**Status:** AUTHORITATIVE. Supersedes v2 and everything before it. Revised 2026-07-30 against actuals from Phases 0, 0.5, 1, and 1.5.

**Project state:** measurement complete through Phase 1.5. Engineering report drafted. Dataset built, not pushed. One upstream issue filed. **Remaining work is analysis, correction, and release — plus exactly one authorized new run (§7, Phase 1.9).**

**Companion files:** `parallax_guardrails.md` (failure patterns, engineering rules, kill triggers), `parallax_fix_list.md` (prioritized outstanding work). Three files total. No fourth.

**Hardware:** RTX 3050, 6GB VRAM, Ampere sm_86, single GPU, WSL2/Ubuntu on native filesystem, zero cloud spend.

---

## 1. The claim

**Original claim (v2), retained for the record:**

> A harness that tells you whether your training–inference mismatch actually *matters*: it measures trainer↔rollout logprob divergence against a within-engine noise floor, with defensible statistics, localizes sources by controlled ablation, and places the result on a measured dose-response curve from divergence magnitude to gradient corruption — reproducible on a single consumer GPU.

**Claim as delivered (use this one until dose-response exists):**

> A harness that measures trainer↔rollout logprob divergence against a within-engine noise floor, arbitrates blame against an fp64 ground-truth oracle, and localizes sources by controlled ablation — reproducible on a single consumer GPU. It finds that most of the divergence at 0.5B is not attributable to any tested engineering knob, that the LM-head projection accounts for the largest attributable share, and that engine determinism does not deliver trainer alignment.

The dose-response half is **future work, declared, not delivered.** Any public artifact must use the delivered claim. Promising the undelivered half is the §9.1 failure in a new costume.

**The reporting sentence that is the methodological contribution:**

> "Cross-engine p99 |log r| = X, against a within-engine floor of Y — a Z× excess."

Where the floor is bitwise zero, the ratio is undefined and must be reported as such, never as a large finite multiplier.

**Never claim:** first tool to measure mismatch; first to separate determinism from alignment; a fix; a training framework; a paper.

---

## 2. Evidence ledger

### Verified by own runs — safe to state publicly

**Instrument properties**
- Teacher-forced scoring at fixed prompts has no detectable self-noise: two independent fresh vLLM processes scoring the identical realized sequence via `prompt_logprobs` are bitwise identical (n=2 process repeats; mean, p99, max all 0.0). This is the enabling result. **Phrase as "no detectable self-noise at n=2," not "exactly zero" — n=2 bounds the floor below detection, it does not establish zero.**
- One documented exception: `temp=0.3/top_p=0.95` with `VLLM_BATCH_INVARIANT` off — mean 0.00198, CI (0.00124, 0.00279), p99 0.0534. Collapses to bitwise zero with the flag on. The floor is config-dependent and was measured, not assumed.
- HF fp32 vs fp32 at fixed batch: bitwise identical, 1671/1671 tokens.
- Teacher-forced redesign cut interval width from 0.0319 to 0.00065 (~49×) by removing the token-rarity confound, not by adding data.

**Floors**
- E0a (within-HF): exactly zero at fixed batch composition across 12 cells. **But batching the same sequence with different neighbors moves its logprob: mean 0.02069, CI (0.01940, 0.02196), p99 0.1410.** The HF reference side is itself batch-composition-sensitive — a finding in its own right.
- E0c: at `temp=1.0/top_p=1.0` only, independent same-seed vLLM processes disagree on 23.5% of sampled tokens (aggregate), 41.5% sequence-level first-divergence rate, mean per-step hazard 1.17%. **A cliff at exactly top_p=1.0** — every value from 0.99 down to 0.8 gives exactly 0.0%. Eliminated to 0/9670 by `VLLM_BATCH_INVARIANT=1`. Mechanism: batch-composition-dependent numerics in the decode loop, cascade-amplified (84–97% of downstream tokens mismatch after first divergence). `logprobs_mode` ruled out directly.
- Batch composition was **not** pinned across the E0c capture processes. Therefore this quantifies documented batch-composition dependence; it is **not** cross-process nondeterminism at fixed composition, and must not be claimed as such.

**Cross-engine and oracle**
- Apples-to-apples cross-engine mean |log r|: 0.02309 (temp=1.0), 0.02531 (temp=0.7), 0.02899 (temp=0.3).
- fp64 CPU oracle (20 prompts): HF-bf16 0.01501 (0.01263, 0.01755); vLLM-bf16 0.17712 (0.15126, 0.20066); HF-fp32 0.0000027. **vLLM-bf16 is ~11.8× further from ground truth than HF-bf16.** HF-fp32's near-exact oracle match validates the oracle pipeline. *Ratio CI outstanding — see fix list.*

**Attribution (2⁵ teacher-forced factorial, 32 cells, unreplicated)**
- `lm_head_precision` main effect: **+0.00508, CI (+0.00470, +0.00549)** (corrected prompt-level bootstrap, P0-5 — was (+0.00475,+0.00540) under an invalid per-cell-independent resample, 1.23× narrower than the correct interval), 97.6% of explained factorial variance. Straddles the pre-registered ±0.005 materiality bound (lower inside, upper outside) → recorded Outcome C, no extension; unaffected by the correction.
- `batch_invariant`: +0.00063, CI (+0.00045, +0.00079) (corrected; was (+0.00031,+0.00096), 0.53× wider before correction — the fix *tightened* this one, direction opposite the factorial's own dominant effect), 1.5% of variance, wrong direction. **Holm-Bonferroni across all 31 effects at family-wise α=0.05: survives** (3 of 31 effects survive: `max_num_seqs`, `batch_invariant`, `lm_head_precision`). Real and distinguishable from noise at the family level, still tiny and wrong-direction — treat the sign as suggestive of a mechanism, not as evidence determinism helps alignment.
- Attention backend, batch-size cap, eager/CUDA-graph, and all interactions: <0.3% each of variance explained. **`max_num_seqs` (batch-size cap) is the exception to "negligible":** effect +0.00028, only 0.29% of variance, but survives Holm-Bonferroni correction across all 31 effects (P0-5/P0-4) — real and distinguishable from noise despite being practically tiny. No other factor or interaction survives the correction.
- Divergence-minimizing cell: mean 0.01245 (0.01177, 0.01316), p99 0.08643. Maximizing cell: mean 0.01882 (0.01769, 0.02000). Ratio 0.6615 (0.6100, 0.7176). **Total swing across all tested settings is 0.00637; divergence at best settings remains 0.01245, unexplained by anything tested.** Do not phrase this as a percentage "attributable to configuration."

**Rarity — verified, standalone (no longer paired with a position contrast, see "Verified, narrowed and re-scoped" below)**
- Divergence concentrates at low-probability tokens in both head-precision conditions (slopes −0.01926 bf16, −0.01411 fp32). Level-normalized against each condition's own mean |log r| (not a borrowed proxy — P0-2 correction): ratio of normalized slopes (fp32/bf16) = **1.0156, CI (1.0014, 1.0308)** at the true n=200-prompt clustering (P0-5). Excludes exact equality by a small but real margin — level-invariant to within ~3%.
- Phase 0.5 rarity slope at temp=0.3, free-running: −0.520, CI (−0.542, −0.502). Different config and scoring method — qualitative comparison only.
- **Not claimed:** a dissociation between rarity and position behavior. Position growth is established as real (see below), but whether it is proportional or disproportionate to level changes — the comparison a dissociation claim needs — is undetermined (the LM-head ratio-of-ratios question, still unresolved at n=121).

**Bugs found and handled (all belong in the methods appendix)**
- `VLLM_ATTENTION_BACKEND` env var silently no-ops in vLLM 0.26.0; correct mechanism is the `attention_backend=` kwarg. Caught via a suspiciously exact-zero effect; all 8 affected cells regenerated before any conclusion. Filed as vllm#50292 (2026-07-29).
- Qwen2.5-0.5B ties `lm_head.weight` to `embed_tokens.weight`; in-place casting would corrupt embedding lookups. Forward pass decomposed instead; two fp32 implementations verified bitwise identical.
- Sign inversion in the gate outcome classifier. Did not change the result; fixed anyway.

### Resolved — formerly open
- **The 0.0297 anomaly.** Was within-vLLM free-running noise under unpinned batch composition. Not cast-point asymmetry (audited: both backends upcast to fp32 before log-softmax). The correct teacher-forced floor at that config is bitwise zero. **No longer blocks anything.**

### Verified, narrowed and re-scoped (moved back from "Contested" 2026-07-30, second pass)
- **Position accumulation at 0.5B — real, but narrower and more fragile than originally published, not a corpus-wide reversal.** Both the Phase 1 free-running claim (0.0221→0.0270, "non-overlapping CIs") and the Phase 1.5 teacher-forced by-head-dtype claim (bf16 0.0164→0.0185, fp32 0.0118→0.0127) were bootstrapped on `(engine_config, prompt)` as the cluster unit — 16 correlated re-scores of the same prompt treated as independent (P0-5, P0-6). Audited at the true prompt-level clustering, with the unfiltered and survivorship-controlled analyses recognized as non-equivalent tests, not two co-equal readings:
  - **Unfiltered (n=200) is confounded, not informative either way** — later position buckets contain fewer contributing prompts, mixing the within-sequence position effect with between-prompt cohort differences. Growth CI (−0.0003, 0.0062) from this analysis is not evidence against growth; it's an uninterpretable mixture.
  - **Survivorship-controlled (all 16 configs reach position ≥60, n=114) is the methodologically correct test** — a fixed cohort contributing to every bucket, within-sequence by construction. **Bucket-coverage verified**: all 114 prompts, across all 16 configs (1824/1824 pairs), reach the full position 63, not just ≥60 — no partial-bucket composition drift. Growth CI (0.0010, 0.0080) excludes zero: **real, but fragile** (lower bound close to zero at n=114) and scoped to the 57% of prompts reaching near-full length, not the general case.
  - Phase 1.5 (teacher-forced, n=121 true prompts, same bucket-coverage check clean at 121/121): bf16-head growth alone is established (CI 0.0005–0.0035, excludes zero, consistent with the above). **What remains undetermined:** whether fp32 head disproportionately shrinks that growth — fp32-head growth alone is not confidently nonzero (CI −0.0001, 0.0020), and the ratio-of-ratios CI (−0.2371, 1.0461) spans both zero-effect and full-proportionality.
  - **Status: position accumulation at 0.5B is real on the correct analysis, narrow and fragile, restricted to a 57%-of-corpus cohort — not the robust, corpus-wide reversal originally reported. The LM-head's specific role in that growth remains undetermined.** See `reports/phase1_9/p0_5_prompt_level_recheck.md` and `reports/phase1_9/p0_6_phase1_position_audit.md`.

### Still unverified — do not cite publicly without a direct read
- Batch-invariant modes cost ~1.6–2.1× latency. **Not measured here.** Fix list item.
- TIS default in TRL's `GRPOTrainer` — read from source per the report; treat as verified only for the version read, and state the version.
- Miles bitwise SGLang↔FSDP alignment via FA3/DeepGEMM (Hopper-only).
- TRL #4159 raw-vs-processed temperature trap.
- **arXiv 2605.14220** — v2 listed this as the framing citation. It appears nowhere in the report and was never verified. **Drop it** unless a direct read confirms it. The sail-sg mitigation paper is cited in the report as arXiv:2510.26788; these are different artifacts and must not be conflated.
- FP16-reduces-divergence (sail-sg): **the instrument check for this is still outstanding** — the only test run used the discarded free-running design and returned a zero-spanning interval. See §7, Phase 1.9.

---

## 3. Competitive map

| Artifact | Does | Does not |
|---|---|---|
| rollout-diff (`rylinjames/easyinference`, verl discussion #5984 — third-party, not official verl) | Per-token deltas, pairwise engine comparison, coarse position-bucket outlier histogram | No clustered statistics, no true per-position curves, no cross-engine matrix, no floor, no oracle; 0.01 threshold admittedly ad hoc |
| NeMo-RL `gen_kl_error` | K3 KL, one scalar per microbatch, in-loop | No position resolution, no clustering, no cross-engine concept; a training diagnostic, not a measurement tool |
| vLLM `vime`, `train_rollout_logprob_abs_diff` | In-framework aggregate metric across models/hardware | Same category as `gen_kl_error`: one number, no floor, no CIs, no matrix, no oracle |
| Miles "Truly On Policy" | Bitwise SGLang↔FSDP/Megatron alignment | A fix, not a methodology; Hopper-only kernels, outside declared scope |
| sail-sg Precision-RL (arXiv:2510.26788) | FP16-everywhere mitigation; mantissa-width argument | A finding + fix; no floor, no oracle-referenced blame |
| TRL `vllm_importance_sampling_correction` | TIS as the default correction | Correction without measurement — applied regardless of whether the user's divergence needed it |
| vLLM/SGLang batch-invariant modes | Engine self-consistency | Not trainer alignment — §10 of the report separates them with matched-scale intervals |

**Position:** the rigorous, engine-agnostic middle layer none of these are — floor, oracle, clustered statistics, and controlled attribution together. Not "first." Not "only."

---

## 4. Scope

Dense models ≤1B, single consumer GPU (Ampere), **vLLM vs HF transformers reference** (SGLang attempted and dropped — install exceeded its 30-minute budget at 70+ minutes and failed; the v2 fallback clause was invoked as written), pre-FA3 stacks.

**Out of reach, stated publicly:** MoE routing mismatch, multi-GPU parallelism effects, Hopper-only kernel paths, production-scale batch dynamics, staleness/weight-sync divergence, sequence lengths beyond 64 tokens.

The methodology generalizes; the measurements stop at the boundary — which is what every consumer-GPU and small-lab RL user runs. **The claim is now cross-config and cross-version, not cross-engine plural.** Say so.

---

## 5. Divergence taxonomy — with measurement status

| # | Class | Status |
|---|---|---|
| 1 | Semantic/API — raw vs processed logprobs, transform application point | **Measured.** The 0.0297 investigation resolved this; calibration only, no novelty claimed. |
| 2 | Numerical/kernel — dtype, attention backend, reduction order, eager vs graph | **Measured, partially attributed.** LM-head precision dominates the attributable share; two-thirds of divergence at best settings remains unattributed. |
| 3 | Sampling-transform | **Measured** via the apples-to-apples metric that isolates it out. |
| 4 | Batch-composition / engine self-consistency | **Measured** on both sides — E0c (vLLM, 23.5% cliff) and E0a (HF, 0.02069). |
| 5 | Adapter-serving (LoRA path vs merged weights) | **Not measured.** Prior-art search found only a qualitative report (vllm#10798); genuinely open. |
| 6 | Staleness/weight-sync | Not measured, by design. |

v2 noted that "Phase 0's only real finding lives in class 4, not class 2." **That is now obsolete** — class 2 carries the project's main results.

---

## 6. Measurement substrate — as actually built

### Scoring rule
Teacher-forced in E0a/E0b/E1/E2. E0c is free-running **by design**, measuring engine self-consistency as a distribution, and is never used as a floor for a teacher-forced metric.

### Corpus — spec amended to actual
**200 prompts, `tatsu-lab/alpaca`, deterministic slice, `max_tokens=64`.** v2 specified 500–1000 pairs with deliberately-seeded low-probability continuations. Neither was done. Amending the spec rather than the corpus, because every existing measurement is on this corpus and re-basing it would break comparability across all four phases.

Consequences to state publicly:
- **n = 200 bootstrap clusters** everywhere. State it beside every interval.
- Rare tokens arrived incidentally from natural text, not by construction. The rarity effect is therefore **plausibly understated** relative to a rare-token-enriched corpus — which is the conservative direction, and worth saying.
- Any future corpus extension creates a comparability break and must be reported as a separate corpus, not pooled.

### Metric hierarchy — in this order
1. **Per-token importance ratio** `r = exp(logp_A − logp_B)`: full distribution **plus exceedance fractions at 1e-3 / 1e-2 / 1e-1**. Primary. *Currently absent from the report — fix list.*
2. **Per-rarity breakdown** — bin by trainer logprob.
3. **Per-position profile.**
4. **fp64-oracle distance per side** — blame assignment, with a bootstrapped ratio and the cluster count stated.
5. **Sequence-level** — sum of per-token log-ratio, max |Δ|, mean K3 KL. *Currently absent — fix list.*
6. **ESS** — effective sample size from importance weights. The translation layer that converts a divergence number into a practitioner action. *Currently absent — fix list.*

Mean-only reporting is forbidden. The tail is the phenomenon.

### Statistics
- Prompt-clustered bootstrap, always. Clustering unit and cluster count stated at every table.
- Every number carries a CI — including ratios of two quantities that each have one.
- **Multiple comparisons:** any gate or claim over a multi-effect family states a correction or a pre-specified effect-size threshold. "CI excludes zero" alone is invalid across 31 effects (~1.5 spurious exclusions expected at 95%).
- Distributions and exceedance fractions, not means alone.

### Reproducibility
Every results file carries torch / transformers / vllm versions, CUDA driver, GPU model, seed, config hash, corpus hash. Every number in the writeup regenerates from **one** documented command with no manual aggregation steps.

### Environment
- `python3.14-dev` required (`-venv` alone silently breaks vLLM's Triton JIT at engine init).
- `VLLM_WSL2_ENABLE_PIN_MEMORY=1` (WSL2 pinned-memory disabled by default → `RuntimeError: UVA is not available`).
- `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer top-p sampler needs full `nvcc`).
- Model: Qwen2.5-0.5B-Instruct. vLLM 0.26.0, `gpu_memory_utilization≈0.7`, short `max_model_len`.
- `VLLM_ATTENTION_BACKEND` does **not** work in 0.26.0 — use the `attention_backend=` kwarg.

---

## 7. Phases and gates

### Gate discipline

Every criterion: **an executable predicate**, carrying **a number**, committed to `configs/gates.yaml` **before** the run it judges. Prose is commentary; the encoded predicate is authoritative. Conjunctive unless marked otherwise in advance.

**When an instruction conflicts with an artifact committed before the run it describes, the committed artifact wins.** Report the conflict; do not resolve it in the record. This rule was tested in practice and held — including against the reviewer.

Separate the **process verdict** (extend / stop / retry) from the **scientific question** (is the effect material). The first is a gate label. The second is answered in the writeup with intervals, never with a word.

---

### Phase 0 — COMPLETE (with debt, all since cleared)
Environment scripted; A1 confirmed by source read; TRL #4159 artifact detected as calibration; class-4 self-consistency finding with `VLLM_BATCH_INVARIANT` before/after and one ruled-out alternative. Gate was passed 2-of-3 with (b) exempted post-hoc — the failure that produced Phase 0.5 and the gate-discipline rules above.

### Phase 0.5 — COMPLETE, 4-of-4, no exemptions
Cast-point audit (no asymmetry; both sides upcast to fp32). HF↔HF bitwise rig check passed. 0.0297 resolved. Teacher-forced E0b scorer built. Batch composition confirmed **not** pinned (item 7), which correctly downgraded the 24% claim and kept it out of the issue tracker.

### Phase 1 — COMPLETE
E0a, E0b, E0c, E1 with fp64 oracle, E2 factorial. SGLang dropped per the fallback clause. The `VLLM_ATTENTION_BACKEND` bug found and all affected cells regenerated. The "empty attribution table" trigger fired on the free-running design; diagnosed as underpowered rather than absent effect; extension authorized with a precision criterion.

**Pre-registration reversal, recorded:** v2 pre-registered flat position curves as the expected null. The data contradicted it. Reported as a reversal, not retrofitted. **Status update, 2026-07-30:** the analysis behind this reversal used an invalid resampling unit; corrected and re-verified at a narrower scope (real, fragile, restricted to a 57%-of-corpus cohort, not the corpus-wide effect as published) — see §2 "Verified, narrowed and re-scoped" and §12. Recorded here as the historical claim made at the time, per the rule that committed history is not rewritten — the contradiction is logged, not erased.

### Phase 1.5 — COMPLETE (amendment; not in v2)
Teacher-forced 2⁵ factorial adding LM-head precision as a fifth axis — a direct falsification test of Phase 1's "unattributable accumulation" claim against the literature's leading explanation. Outcome C against the ±0.005 bound; one-session cap held; no extension. Determinism≠alignment extracted with a matched-scale interval.

Recorded here so the phase structure still describes the project.

### Phase 1.9 — CLOSE-OUT (current). Analysis + correction + one authorized run.

Everything in `parallax_fix_list.md`. Two things are load-bearing:

1. **Report corrections P0-1 through P0-4** — two of them change stated conclusions and must land before anything goes public.
2. **The FP16 instrument check** — the one authorized new run. v2 §7 Phase 1 required validating the method against the published FP16-reduces-divergence result; the only attempt used the discarded free-running design and returned a zero-spanning interval. Re-run as a single axis (bf16 vs fp16) in the teacher-forced design. Pre-register before running:
   - **PASS:** CI excludes zero in the direction fp16-reduces-divergence → instrument validated against external ground truth.
   - **INFORMATIVE NULL:** CI excludes zero-and-narrower-than ±0.002 → "the FP16 mitigation's benefit does not manifest at 0.5B," a scope finding worth stating.
   - **FAIL:** interval wide → instrument validation unresolved; say so in the report and stop. No third attempt.
   - Cap: one session. No additional axes.

**Phase 1.9 gate:** all P0 and P1 fix-list items closed; report regenerates every number from one command; dataset pushed; blueprint ledger current.

### Phase 2 — Ceiling-raisers. Re-scoped; two items already banked.

| # | Item | Status |
|---|---|---|
| 3(b) | Determinism ≠ alignment (the conflation test) | **DONE** — matched-scale intervals, report §10 |
| 3(a) | Batch-invariant: invariance on consumer Ampere + real latency cost | **HALF** — invariance done, latency unmeasured (fix list) |
| 6 | Dataset publication | **BUILT, NOT PUSHED** — no `HF_TOKEN`, no namespace |
| 2 | Version-regression across 3–4 vLLM releases | Not started. Cheapest remaining item; the harness's CI reason-to-exist. |
| 1 | Dose-response curve (offline, gradient cosine + ESS vs injection magnitude) | Not started. Highest ceiling, ~4 weeks, **not authorized** |
| 4 | Offline counterfactual (IS ratios, truncation rates, ESS under TIS/MIS/none) | Not started. Partially unlocked by the ESS fix-list item. |
| 5 | One small live GRPO run (existence proof, no claim) | Not started |
| — | LoRA adapter-serving (class 5) | Not started, genuinely open |

**Authorization rule:** Phase 2 items 1, 2, 4, 5 and LoRA are decided **after** Phase 1.9 closes and the three-week clock on vllm#50292 resolves. Not before.

### Phase 3 — deferred, untouched
Sandboxed rollout determinism / gVisor substrate. One README paragraph until Phase 2 ships.

---

## 8. Repo layout

As built, plus what the fix list adds:

```
parallax/
  README.md                  # delivered claim, competitive map, scope, taxonomy, non-goals
  pyproject.toml             # pinned
  configs/
    gates.yaml               # executable predicates, committed pre-run
    corpus.lock              # 200-prompt alpaca slice hash
  harness/
    backends/{hf,vllm}_backend.py
    prompts.py  runner.py  metrics.py  stats.py
  scripts/                   # one per experiment + one per reported number
  experiments/*.yaml
  results/                   # parquet/csv, committed
  figures/
  notes/{cast_points,A1_literature_check,sglang_feasibility}.md
  reports/
    decisions.md             # every gate firing, dated, with the number
    parallax_report.md       # the engineering report
    phase*/                  # per-phase JSON + MD
  dataset_release/           # consolidated parquet + schema README + GPU-free repro snippet
```

**Architecture rules:** engines are sealed black boxes, never hooked (observer effect — instrumentation forces eager mode and changes kernel selection). One process on the GPU at a time. Every experiment a YAML config, every result a committed table, every figure one command. If a number can't be regenerated by a documented command, it doesn't go in the writeup.

---

## 9. Not-to-do list

**Claims**
1. Never "first tool to measure the mismatch." Never "first to separate determinism from alignment" — unverified primacy, and the grep pass caught this drift once already.
2. Never present the processed-logprobs temperature trap as a finding.
3. Never present "GRPO with/without TIS" as a result.
4. Never make training-collapse reproduction a headline claim.
5. Never report a cross-engine number without its floor. Where the floor is bitwise zero, the ratio is **undefined** — say so, never substitute a large finite number.
6. Never claim the 24% E0c result as cross-process nondeterminism at fixed batch composition. Composition was not pinned.
7. Never state "engineering configuration accounts for X% of divergence" from a min/max cell ratio. There is no knobs-off baseline; a min cell is a different setting, not an absent cause.
8. Never promise the dose-response curve in a cold email or README until it exists.

**Engineering**
9. No per-layer activation hooks.
10. No token-level bootstrap. Prompt-clustered, with cluster count stated.
11. No colocate mode on 6GB.
12. No trusting announcements over code reads.
13. No careless cross-dtype log-softmax. fp32 from raw logits on both sides, cast points documented.
14. No free-running comparison used as a teacher-forced floor.
15. No mean-only reporting. Distributions and exceedance fractions.
16. No one-at-a-time sweeps sold as attribution.
17. No "exactly zero" for an n=2 bitwise agreement. Phrase as bounded below detection at the stated repeat count.
18. No unbootstrapped ratios of two bootstrapped quantities.

**Scope**
19. No third or fourth inference engine. SGLang is dropped; the claim narrowed accordingly.
20. No implementing your own TIS/MIS/GSPO variants.
21. No MoE / multi-GPU.
22. No leaderboard site, no plugin system, no framework, no config DSL.
23. No workshop paper. Ledger owns that slot.
24. No new experiment axis in Phase 1.9 beyond the single authorized FP16 check.

**Process**
25. No Phase 2 item started before Phase 1.9's gate closes.
26. No planning document beyond this file, the guardrails, and the fix list.
27. No gate criterion that isn't an executable predicate committed pre-run.
28. No reclassifying a criterion after seeing results — including by the reviewer.
29. Any gate over a multi-effect family states a multiple-comparison correction or an effect-size threshold.
30. A week with no committed code or logged data failed, regardless of what was read.

---

## 10. Cold-defense syllabus

- Importance sampling from first principles; truncation's bias–variance trade; TIS vs MIS vs sequence-level.
- PPO/GRPO mechanics; the three-policy distinction; why clipping can't fix infrastructure off-policyness.
- Logprob semantics per engine: raw vs processed, where temperature and top-p apply, prompt vs generation logprobs, per version.
- bf16 vs fp16 mantissa widths; why error accumulates autoregressively; sources of kernel nondeterminism (reduction order, split-K, batch-dependent scheduling) — and why forward passes *are* deterministic at fixed shape.
- Batch invariance: what the kernels change; why determinism ≠ alignment; **your own +0.00063 wrong-direction result and why you treat its sign as suggestive.**
- ESS derivation from importance weights; why it's the practitioner-facing summary.
- K3 KL estimator bias/variance vs naive estimators.
- **Your own numbers, cold:** why the position-growth conclusion changed after the head-dtype split; why min/max isn't attribution; why the oracle ratio needed a bootstrap; why 200 clusters.

Karpathy build-nanogpt and RLHF-book GRPO **as-needed against real blockers**, not as a prerequisite gate.

---

## 11. Conversion strategy

- Every anomaly → minimal repro → upstream issue within days. Credibility compounds through issues, not stars.
- **Filed:** vllm#50292 (`VLLM_ATTENTION_BACKEND` no-op). Three-week response clock from 2026-07-29.
- **Not filed, correctly:** the 24% E0c result. Composition wasn't pinned, so the expected reply is "working as intended, use the flag."
- **Cold-email hook — v2's version is unsendable** (it promises dose-response, version-regression, and determinism verification; you have one). **Updated 2026-07-30 (P2-6), previous version here was itself stale** — it said batch-invariant mode delivers "no detectable trainer-alignment benefit," which Phase 1.9's family-wise correction (P0-4) overturned (the effect is real, small, and adverse, not undetectable), and it used the pre-P0-3-correction "two-thirds survives" percentage-attributable framing. Current version:

  > "I built a harness that measures training–inference logprob divergence against a within-engine noise floor and an fp64 ground-truth oracle, on a single consumer GPU. It finds that vLLM's bf16 path sits ~11.8× further from fp64 truth than HF's; that the LM-head projection is the largest attributable source, but divergence at the best tested settings (0.01245) remains unexplained by anything tested; that fp16 measurably reduces divergence relative to bf16 at 0.5B (validating the instrument against a published external effect for the first time); and that vLLM's batch-invariant mode eliminates engine self-inconsistency entirely while having a small, statistically robust *adverse* effect on trainer alignment, not a beneficial one. Dataset and one-command repro for every figure."

  Specific findings are mandatory. No bracket left unfilled.
- Audiences in order: prime-rl/verifiers, TRL maintainers, vLLM/SGLang RL users, sail-sg authors.
- Phase 1.9's report is shareable standalone. Do not hold it for Phase 2.

---

## 12. Risk register — updated

| Risk | Status |
|---|---|
| Sub-gate (d) — harness measures itself | **Closed.** Cast points audited, rig check passed. |
| Sub-gate (c) — signal inside engine noise | **Closed.** Floors bitwise zero at two configs; nonzero-and-cleared at the third. *p99 ratio still uncomputed at temp=0.3 — fix list.* |
| Position structure absent at 0.5B | **Falsified, narrower scope, re-verified 2026-07-30.** The original falsification rested on `(engine_config, prompt)`-pooled clustering (P0-5/P0-6). At true prompt-level clustering, correctly distinguishing the confounded unfiltered analysis from the methodologically valid survivorship-controlled one (bucket-coverage checked clean): growth is real but narrow, fragile, and scoped to the 57% of prompts reaching near-full length — not the corpus-wide effect originally published. See §2. |
| SGLang won't fit | **Materialized.** Fallback taken as written; claim narrowed. |
| Attribution table empty | **Materialized, then resolved** by removing the sampling confound. Diagnosis was design, not absence. |
| Someone ships a rigorous general harness | Checked 2026-07-30: no. More point tools appeared (`vime`). Ship Phase 1.9 publicly. |
| Bitwise alignment becomes default everywhere | Low — latency cost blocks it, and that cost is still unmeasured here. |
| Over-investment relapse | **High.** §9.19–9.24. The deliverable is a report and a dataset. |
| Document proliferation | **Contained at three files.** No fourth. |
| Post-hoc criterion reinterpretation | **Materialized — from the reviewer, and refused by the executor.** The precedence rule in §7 is now permanent. |
| Undelivered claim leaks into a public artifact | **New, med-high.** v2's claim and cold-email hook both promise dose-response. §1 and §11 supersede them. |