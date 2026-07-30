# Parallax — Fix List (Phase 1.9 close-out)

**Generated 2026-07-30.** Consolidates the report review and the blueprint-compliance audit into one ordered queue. Governing doc: `parallax_blueprint_v3.md`. Failure patterns: `parallax_guardrails.md`.

**Rule for this phase: exactly one new run is authorized (P1-1). Everything else is analysis on committed data, or writing.** If an item appears to need a capture that doesn't exist, stop and report it — do not capture.

**Legend**
- **P0** — a stated conclusion is wrong or self-contradictory. Blocks any public release.
- **P1** — a blueprint requirement is unmet, or a headline number is not defensible.
- **P2** — accuracy and completeness. Should land before release, doesn't block correctness.
- **P3** — decisions, not work. Deferred by rule until P0/P1 close.

---

## P0 — Wrong or contradictory claims. Fix before anything is public.

### P0-5. Invalid resampling unit in pooled Phase 1.5 analyses (found in review, ahead of everything else)
**Problem.** Every Phase 1.5 quantity pooled across the 16 engine configs (attn_backend × max_num_seqs × enforce_eager × batch_invariant) was bootstrapped with an invalid resampling unit. Two distinct bugs, not one:

1. `scripts/phase1_5_position_by_head.py` and `scripts/phase1_5_rarity_by_head.py` pool the 16 configs sharing a head dtype into one dataframe keyed by `cell + "_" + prompt_idx`, and bootstrap on *that* as the cluster id. Since all 16 configs replay the identical frozen sequence per prompt (teacher-forced, no new generation), this treats 16 correlated re-scores of the same prompt as 16 independent clusters — the true prompt count is 121 (position, survivorship-controlled) / 200 (rarity), not the 1936/3200 the reported `n_prompts` field claims. Anti-conservative: overstates precision.
2. `scripts/phase1_5_e2_analyze.py` (the 2⁵ factorial variance decomposition) does **not** have that bug — it resamples real `prompt_idx` values — but resamples **independently per cell** within each bootstrap iteration, breaking the pairing that makes a factorial contrast (a difference between cell means over the *same* 200 prompts) precise. This is a different, largely conservative bug (opposite direction from bug 1).

**Verification, not assumption:** re-bootstrapped every pooled quantity with prompt as the true resampling unit, carrying all configs for each resampled prompt (`scripts/phase1_9_p0_5_prompt_level_recheck.py`, full old-vs-new table in `reports/phase1_9/p0_5_prompt_level_recheck.md`). Results diverge by quantity — **audited individually, no blanket correction factor applies**:

- **lm_head_precision:** barely moves. Old CI (+0.00475,+0.00540), new (+0.00470,+0.00549) — 1.23× wider, Outcome C unchanged.
- **batch_invariant:** gets *tighter*, not wider. Old CI (+0.00031,+0.00096), new (+0.00045,+0.00079) — 0.53× the old width, still excludes zero in the same (wrong) direction. The hypothesis that this effect would lose significance under correct clustering is **refuted** by direct test.
- **Position growth ratio-of-ratios (P0-1's central number):** does **not** survive. Old (flawed-clustering) CI (0.4655, 0.8004); true prompt-level CI **(−0.2371, 1.0461)** — spans both zero-effect and proportional territory. fp32-head growth alone is no longer confidently nonzero (CI (−0.0001, 0.0020), includes zero) at the true n=121. **The "LM head contributes disproportionately to position growth" claim is not defensible at this sample size — P0-1's fix must be rewritten as a downgrade, not a refinement.**
- **Rarity level-normalized-slope ratio (P0-2):** essentially unchanged. Old CI (1.0093, 1.0218), true CI (1.0014, 1.0308) at n=200 — barely wider, same conclusion.
- Four smaller factorial effects (`mns`, `eager`, `mns:bi`, `attn:head`) newly cross the naive CI-excludes-zero bar under correct pairing. This *strengthens* the case for P0-4's family-wise-correction option, not weakens it — more candidates now clear the uncorrected bar.

**Audited, confirmed clean (genuine prompt_idx clustering, no fix needed):** `phase0_5_e0b_vllm_floor.py`, `phase1_e0a_hf_floor.py`, `phase1_e0c_analyze.py`, `phase1_e1_hf_reference.py`, `phase0_5_rig_check.py`, `phase0_5_importance_ratios.py`, `phase0_5_rarity_axis.py`, `03_analyze.py`, `phase1_5_residual.py` (verified n_prompts=200 on both min/max cells directly).

**Noted, not corrected here (out of P0-5's scope — a historical, already-gated Phase 1 result, not a Phase 1.9 pooled quantity):** `scripts/phase1_e2_analyze.py` (Phase 1's original 4-factor factorial, predecessor to Phase 1.5's) has the same independent-per-cell-resampling pattern as bug 2 above. Given bug 2's correction narrowed most non-dominant effects in the 1.5 factorial, re-checking Phase 1's EMPTY_ATTRIBUTION_TABLE gate firing under proper pairing might change which of its 16 effects exclude zero. Flagging for the methods appendix / a future session — not reopening a closed, already-logged gate outcome without being asked.

**Fix.** Done — the recheck script and table above are the fix. Re-evaluate P0-1 through P0-4 against the corrected intervals in Stage B:
- P0-1: rewrite as a downgrade (point estimate suggestive of disproportionate contribution, not statistically defensible at n=121 — say so plainly, do not claim the finding).
- P0-2: unaffected, proceed as planned.
- P0-3: unaffected (editorial fix, no CI dependency).
- P0-4: unaffected in substance, strengthened in justification (more effects now clear the naive bar, sharpening the need for the family-wise-correction discussion).

**Cost:** one committed script, analysis on existing data, no new capture.

### P0-1. §9's position-growth conclusion contradicts its own table
**Problem.** §9 concludes "position-growth is *not* the LM-head projection." The table above it shows:
- bf16 head: 0.0164 → 0.0185, absolute growth **+0.0021**
- fp32 head: 0.0118 → 0.0127, absolute growth **+0.0009**

The fp32 head removes ~57% of absolute growth. Test whether that's mere level-scaling:
- level ratio (fp32/bf16) = 0.0118/0.0164 = **0.72**
- growth ratio (fp32/bf16) = 0.0009/0.0021 = **0.43**

Growth drops *more than proportionally* to level → the LM head contributes **disproportionately** to the position-dependent component.

**Fix.**
1. Compute the growth ratio and level ratio properly, with paired prompt-clustered bootstrap CIs on both, and on their ratio-of-ratios.
2. Rewrite §9's conclusion: the LM-head projection accounts for roughly half the position-growth mechanism; a residual growth of ~+0.0009 (CIs non-overlapping) survives it.
3. State explicitly that the pre-registered interpretation rule was binary (persists / collapses / ambiguous) and **did not anticipate partial attenuation**. Say the rule was under-specified and report both numbers. **Do not retrofit "ambiguous."**

**Cost:** analysis on existing data. Output: `reports/phase1_9/position_attenuation.{json,md}`.

**CLOSED, outcome differs from the fix as specified above.** P0-5's clustering audit found the growth ratio (0.43 above) was itself computed from rounded table values (correct full-precision value: 0.46) AND the entire ratio-of-ratios computation used an invalid `(cell, prompt)` clustering unit. At the true n=121 prompts, the disproportionate-contribution claim **does not survive**: ratio-of-ratios CI (−0.2371, 1.0461), fp32-head growth CI (−0.0001, 0.0020) includes zero. Rewritten in `reports/parallax_report.md` §9 as **undetermined at this sample size**, not as a refined "roughly half" finding. See `reports/phase1_9/p0_5_prompt_level_recheck.md`.

### P0-2. The rarity/position dissociation is unclaimed — and it's the sharpest result
**Problem.** Normalizing the rarity slopes by divergence level:
- bf16: 0.01926 / 0.0164 ≈ 1.17
- fp32: 0.01411 / 0.0118 ≈ 1.20

Essentially identical. So **rarity concentration is level-invariant and untouched by the LM head; position growth is not and is roughly half LM-head.** Two structural signatures with different mechanistic origins. Neither alone is as interesting as the contrast.

**Fix.**
1. Compute level-normalized rarity slopes properly with CIs (the numbers above use the position table's first bucket as a level proxy and the configs differ — redo it against the correct per-condition level).
2. Make the dissociation §9's headline sentence.
3. State the config/scoring caveat where the Phase 0.5 free-running slope (−0.520) is mentioned — qualitative comparison only.

**Cost:** analysis on existing data. Output: `reports/phase1_9/structure_dissociation.{json,md}`.

**CLOSED, dissociation dropped, rarity result stands.** The dissociation required position to be an established non-proportional effect (P0-1); it is not, at the true sample size. Rarity's own level-invariance is real and reported standalone: ratio of normalized slopes 1.0156, CI (1.0014, 1.0308) at true n=200 (essentially unchanged from the flawed-clustering CI of (1.0093, 1.0218) — rarity's true independent-prompt count was already close to its claimed count, unlike position's). "Level-invariant to within ~3%" (not ~2% — corrected). No contrast claim made. See `reports/phase1_9/p0_5_prompt_level_recheck.md`.

### P0-3. "Engineering configuration accounts for the remaining 33.8%" is a category error
**Problem.** min/max = 0.6615 measures the **swing across tested settings**, not configuration's causal share. The min cell doesn't have knobs "off" — there is no knobs-off baseline. Setting the head to fp32 changes a setting; it doesn't remove a cause.

**Fix.** Replace the sentence with:
> Total swing across all 32 tested cells is 0.00637 in mean |log r|, of which the LM-head axis accounts for 0.00508. At the divergence-minimizing settings, divergence remains 0.01245 (CI 0.01177–0.01316), unexplained by anything tested in this factorial.

Delete every percentage-attributable phrasing. Add to the not-to-do list (already in blueprint v3 §9.7).

**Cost:** editing. No computation.

**CLOSED.** Applied as specified in `reports/parallax_report.md` §8.

### P0-4. `batch_invariant` is used as a headline after being used to prove such effects are noise
**Problem.** The argument that killed the "CI excludes zero" gate criterion was precisely that `batch_invariant` (+0.00063, CI 0.00031–0.00096) clears that bar while being 1.5% of variance and pointing the wrong way, with ~1.5 spurious exclusions expected across 31 effects at 95%. That argument was accepted. §10 then builds a full section on that same effect.

**Fix — pick one and apply it consistently:**
- (a) Apply a family-wise correction (Bonferroni–Holm or equivalent) across the 31 effects and report whether `batch_invariant` survives; or
- (b) State in §10 that the effect sits at the family-wise noise expectation and that the robust claim is **the absence of a large alignment benefit**, with the sign as suggestive only.

Recommended: **(b)**, plus a one-line note that (a) was considered. It is honest and still strong:
> Batch invariance buys complete self-consistency and no detectable alignment benefit; the point estimate is slightly adverse but within family-wise noise expectation for a 31-effect family.

**Cost:** editing, or ~20 min if doing the correction.

**CLOSED, did (a) not (b).** After P0-5's correction, more effects clear the naive per-effect bar with tighter intervals, not fewer — the case for a real family-wise problem got stronger. Ran Holm-Bonferroni across all 31 effects on the corrected bootstrap (`scripts/phase1_9_p0_4_holm_bonferroni.py`): **3 of 31 survive at family-wise α=0.05** — `lm_head_precision`, `batch_invariant`, `max_num_seqs` (p < 0.0002 each). `batch_invariant` is not a family-wise artifact; §10 rewritten to say so, replacing the "at the family-wise noise expectation" hedge.

### P0-6. Phase 1's published position-curve reversal used the same invalid clustering as P0-5 (urgent, found in review, ahead of Stage B)
**Problem.** §9's pre-registration-reversal claim (0.0221→0.0270, "non-overlapping CIs", ~150K tokens across 16 bf16 free-running E2 cells) — called the report's strongest credibility signal — had no surviving script and was never verified against the true clustering unit.

**Fix.** Reconstructed from `reports/phase1/e2/*.parquet` (`scripts/phase1_9_p0_6_phase1_position_audit.py`). Confirmed: same `(engine_config, prompt)`-pooled clustering bug as P0-5. At true prompt-level clustering: unfiltered (n=200) growth CI (−0.0003, 0.0062) includes zero, does not survive; survivorship-controlled to prompts where all 16 configs reach position ≥60 (n=114) growth CI (0.0010, 0.0080) excludes zero, survives narrowly at a much smaller magnitude. **Neither the reversal nor the pre-registered null is established — CONTESTED.**

**REVISED, second pass (found in review): the unfiltered and survivorship-controlled analyses are not co-equal.** The unfiltered analysis is confounded by cohort composition (later buckets have fewer contributing prompts) — its null is not evidence against growth, not a valid competing test. The survivorship-controlled analysis is the methodologically correct one (fixed cohort, within-sequence by construction), and passes a bucket-coverage check (all 114 prompts × 16 configs = 1824/1824 pairs reach the true global max position 63, not just the ≥60 threshold — no partial-bucket drift; same check on Phase 1.5's n=121 subset, also 100% clean). **Revised verdict: position accumulation at 0.5B is real on the correct analysis — growth CI (0.0010, 0.0080) at n=114 — but narrow and fragile (lower bound close to zero), scoped to the 57% of prompts reaching near-full length, not the corpus-wide effect originally published.** `architecture.md` §2 renamed from "Contested" to "Verified, narrowed and re-scoped"; §12 risk register reverted from Open back to Falsified-at-narrower-scope. Both committed scripts (`phase1_9_p0_6_phase1_position_audit.py`, `phase1_9_p0_5_prompt_level_recheck.py`) now compute and print the bucket-coverage check directly, not as an ad hoc verification.

**CLOSED, both passes.** `reports/parallax_report.md` §9/§11 rewritten to state this precisely — which analysis is valid and why, the coverage check, and the resulting narrow-but-real verdict.

**Cost:** one committed script (two, after the coverage-check addition), analysis on existing data, no new capture.

---

**Standing requirement for everything below (P0-5/P0-6's lesson, made explicit rather than left implicit):** every interval reported states its resampling unit and its **true** n — not a pseudo-cluster count. This is now the report's most likely point of attack from a knowledgeable reader; stating it everywhere converts that vulnerability into a demonstrated strength (an invalid bootstrap found and corrected before publication, not after).

## P1 — Unmet blueprint requirements and undefensible headline numbers.

### P1-1. The FP16 instrument check — the one authorized new run
**Problem.** Blueprint (v2 §7 Phase 1, v3 §7 Phase 1.9) requires validating the method against the published FP16-reduces-divergence result as a built-in instrument check. The only attempt used the discarded free-running design and returned CI (−0.0107, +0.0212) — spanning zero. Phase 1.5 replaced the dtype axis with LM-head precision rather than re-testing it. **The instrument has never been validated against an external published effect in the design that actually has power.**

**Fix.** Single-axis bf16 vs fp16 in the teacher-forced design, same corpus, same statistics. **Pre-register in `configs/gates.yaml` before running, as an executable predicate:**
- **PASS** — CI excludes zero in the fp16-reduces-divergence direction → instrument validated externally.
- **INFORMATIVE NULL** — CI excludes zero *and* is narrower than ±0.002 → "the FP16 mitigation's benefit does not manifest at 0.5B" is a scope finding worth stating.
- **FAIL** — interval wide → validation unresolved. Say so in the report. **No third attempt.**

Cap: one session. No additional axes. Note the tension to resolve in the writeup: sail-sg's mantissa-width argument predicts a real effect, Relax reports ~7.7× reduction at 4B — if it's absent at 0.5B that is a scale-dependence finding, not a failed instrument.

**Cost:** one session, one axis.

**CORRECTED PREDICATE, found in review before the run (not after) — the original above is defective and superseded.** "INFORMATIVE NULL — CI excludes zero and is narrower than ±0.002" is self-contradictory (a null requires the interval to *include* zero, not exclude it), and the original had no adverse-direction outcome at all — the same defect class as the ±0.005 boundary problem elsewhere in this project. Effect `d = mean|log r|(bf16) − mean|log r|(fp16)`, prompt-clustered, true n stated:
- **PASS** — `ci_lo > 0`: fp16 confidently reduces divergence. Instrument validated externally.
- **ADVERSE** — `ci_hi < 0`: fp16 confidently *increases* divergence — contradicts the published direction at this scale, an upstream-question candidate (`batch_invariant` already came back adverse-and-robust once this session; not hypothetical).
- **INFORMATIVE NULL** — `ci_lo < 0 < ci_hi` **and** `max(|ci_lo|,|ci_hi|) < 0.002`: no effect larger than 0.002 exists. The published effect would be ~0.022 at this baseline (sail-sg's 7.7× at 4B applied to this project's ~0.025 apples-to-apples baseline) — a substantive scale-dependence finding, not underpowered.
- **INCONCLUSIVE** — `ci_lo < 0 < ci_hi` **and** wider than ±0.002: instrument validation unresolved. No second attempt.

Single axis, single test — no multiple-comparison correction applies.

**CLOSED. Outcome: PASS.** Predicate committed to `configs/gates.yaml` (Phase 1.9 P1-1) before the effect was computed. Whole-model bf16 vs fp16, teacher-forced, both attention backends, on Phase 0's frozen temp=0.7/top_p=0.9 corpus (`scripts/phase1_9_p1_1_vllm_dtype_capture.py`, `scripts/phase1_9_p1_1_analyze.py`). Pre-flight clean: dtype honored (engine-reported, not the passed argument), zero inf/NaN across all 4 vLLM cells and both HF references. **d = bf16 − fp16 = +0.01533, 95% CI (+0.01442, +0.01628), n=200 true prompts** — `ci_lo > 0`, consistent in both direction and magnitude across both backends independently (+0.0155 FLASH, +0.0152 TRITON). The instrument reproduces the published fp16-reduces-divergence effect for the first time this project has attempted it, at 0.5B (the literature's tested scales start at 4B). Written up `reports/parallax_report.md` §8.5.

### P1-2. Sub-gate criterion (c) has never actually been evaluated
**Problem.** Blueprint defines (c) as cross-engine **p99** |log r| ≥ 5× within-engine teacher-forced **p99**. At temp=1.0 and 0.7 the floor is bitwise zero → ratio undefined → correctly reported as "unbounded," but that is a non-evaluation. At temp=0.3 the floor p99 is 0.0534 and **is** computable; §6 reports only the mean excess (14.6×).

**Fix.** Compute the p99 ratio at temp=0.3 with a paired prompt-clustered bootstrap CI. Add a row to §6. State plainly that (c) is evaluable at exactly one config and undefined at the other two — that's a property of a bitwise-zero floor, not a gap in the work.

**Cost:** one line of analysis.

**CLOSED.** Cross-engine p99 (apples-to-apples) = 0.4288, floor p99 = 0.0534, ratio **8.03×, 95% CI (6.45, 10.12)**, paired prompt-clustered bootstrap, n=200 true clusters (`scripts/phase1_9_stage_c_analysis.py`). Entire CI clears the 5× bound. Added to `reports/parallax_report.md` §6, with the "(c) evaluable at exactly one config" statement made explicit.

### P1-3. ESS is missing — the blueprint's stated translation layer
**Problem.** Blueprint §6 metric 6 and §7 Phase 2 item 4 both make ESS load-bearing: it converts "mean |log r| = 0.023" into "your 256-sample batch is effectively N samples," which is the number a practitioner acts on. Absent from the report entirely.

**Fix.** Compute ESS from the per-token importance weights on logged data, per config and per factorial cell, with prompt-clustered CIs. Report as its own short section with the practitioner sentence filled in. Also unlocks part of Phase 2 item 4.

**Cost:** analysis on existing data.

**CLOSED, then corrected in Stage C.1 (found in review before publication, not after).** ESS computed per config (sequence-level importance weight w=exp(Σ per-token log r), Kish's ESS=(Σw)²/Σw²) and for the min/max factorial cells. The initial headline pairing (raw HF vs vLLM processed) showed ESS/N collapsing 94.1%→22.1%→12.9%, but this pairing is the same one whose ~13× cross-engine growth is documented elsewhere in this project as predominantly the TRL #4159 sampling-transform gap — Stage C.1 confirmed the ESS "collapse" is mostly the same calibration artifact: apples-to-apples ESS/N is 94.1%→**88.1%**→**64.6%**, CIs non-overlapping between temp=1.0 and temp=0.3 (a real, smaller decline survives). **Corrected practitioner sentence, `reports/parallax_report.md` §6: ~129 effective samples of 200 at temp=0.3 (64.6%), not ~26.** The headline-pairing number is not cited as this report's ESS finding.

### P1-4. Exceedance fractions absent — metric #1 in the hierarchy
**Problem.** Blueprint §6 mandates the importance-ratio distribution **plus** the fraction of tokens with |log r| exceeding 1e-3 / 1e-2 / 1e-1, and §9.15 forbids mean-only reporting ("the tail is the phenomenon"). The report gives means and p99s. These were computed in Phase 0.5 and never carried into the writeup. Also missing: **K3 KL** and **sequence-level log-ratio sums** (metric #5).

**Fix.** Add exceedance-fraction tables for every config and for the min/max factorial cells. Add K3 KL and sequence-level sums. This is the difference between "uniformly tiny" and "99% zero, 1% catastrophic" — different projects, and the report currently can't distinguish them.

**Cost:** analysis on existing data.

**CLOSED.** Exceedance fractions per config pulled from the existing (Phase 0.5) computation into §6. K3 KL and sequence-level sums (Σ log r, max |log r| per sequence, mean K3 KL per sequence) computed per config and for the min/max factorial cells, all prompt-clustered with the true n stated. `reports/parallax_report.md` §6, §8.

### P1-5. The 11.8× oracle ratio has no CI, on 20 clusters
**Problem.** Each side has a CI; the ratio doesn't. And 20 prompts = 20 bootstrap clusters, which is thin. This is the project's most quotable number and currently the least defensible.

**Fix.** Bootstrap the ratio directly (paired, prompt-clustered), report the interval, and state the cluster count beside it. If the interval is wide, say so — a wide interval on a 11.8× point estimate is still a strong claim.

**Cost:** analysis on existing data.

**CLOSED.** Paired bootstrap on the ratio directly: **11.80×, 95% CI (10.62, 13.16), n=20 true clusters** (`scripts/phase1_9_stage_c_analysis.py`, reconstructed from Phase 0's temp=0.7 capture matched against the fp64 oracle's 1089 tokens — reproduces the point estimate exactly as a sanity check before trusting the CI). Interval is not wide relative to the point estimate; even its lower bound is a substantial multiplier. Added to `reports/parallax_report.md` §7.

### P1-6. Number reconciliation across sections
**Problem A.** §6 reports 0.02531 at temp=0.7; §8's *worst* of 32 cells is 0.01882. The worst tested configuration is better than the headline cross-engine number. Presumably different scoring paths or corpora; the report never says.

**Problem B.** §9's opening cites 0.0221→0.0270 from "16 bf16-dtype factorial cells (~150K tokens)" — the Phase 1 free-running factorial — then the table gives 0.0164→0.0185 from the Phase 1.5 teacher-forced one. Both labelled "bf16 factorial cells."

**Fix.** Label every number with its experiment ID, scoring method (free-running vs teacher-forced), and corpus. Add an explicit reconciliation note wherever two sections give different values for a nominally similar quantity. A reader who spots an unexplained discrepancy assumes an error and stops reading.

**Cost:** editing plus a provenance audit of the report's tables.

**CLOSED, both problems, plus one found during the audit that wasn't anticipated.**
- **Problem A resolved, not just labeled:** these are genuinely different metrics, not the same metric measured twice. §8's teacher-forced factorial scores with `SamplingParams(temperature=1.0, top_p=1.0)` (identity transform) regardless of which frozen corpus is replayed — so it's a **raw-vs-raw** comparison, not apples-to-apples (which reapplies the *real* sampling temperature/top_p to HF's logits). Direct test: vLLM-raw vs. HF-raw at temp=0.7 (both sides untransformed) = **mean 0.01868, CI (0.01757, 0.01987), n=200** — this interval *contains* the factorial's worst-cell value (0.01882) and sits far from the apples-to-apples number (0.02531). Not an error; a different, valid, even more isolated numerical-only comparison. Written up in `reports/parallax_report.md` §8, cross-referenced from §6.
- **Problem B resolved** as part of P0-6: §9 now labels both numbers with experiment ID, scoring method, and true n at every mention.
- **Found during the audit, not anticipated by this item: §4's method section itself described the invalid `(cell, prompt)` pooling as the project's standing bootstrap convention** ("resamples whole prompts (or whole prompt×cell units where multiple factorial cells are pooled)") — actively documenting the P0-5 bug as correct methodology. Fixed to state the corrected rule (resample true prompts, carry all configs per resampled prompt) as the standing convention.

### P1-7. "Exactly 0.0" overstates an n=2 result
**Problem.** Two independent processes agreeing bitwise bounds the floor below the detection threshold at n=2. It does not establish zero. E0c shows the machinery for nonzero exists at the same config under free-running; teacher-forcing suppresses it.

**Fix.** Global phrasing change: "no detectable self-noise at n=2 process repeats (bitwise identical)" wherever "exactly zero" now appears as a floor claim. State the repeat count. This strengthens rather than weakens §5's point about the temp=0.3 exception being informative.

**Cost:** editing.

**CLOSED.** Swept §4 (enabling finding) and §5 (E0a, E0b, E0c ×2) and §10 (batch-invariant self-consistency claim) — all floor/self-consistency claims now phrased as "no detected mismatches/no detectable self-noise at n=2 process repeats," not "exactly 0.0"/"exactly zero." One instance in §6 (explaining why "unbounded" is reported rather than a fabricated ratio) left as-is — it's describing the concept, not asserting the floor as an established fact.

### P1-8. Dataset built but not published
**Problem.** Blueprint Phase 2 item 6. `dataset_release/` is committed with consolidated parquet, schema README, and a GPU-free snippet that reproduces +0.00508 — but no HF push (no `HF_TOKEN`, no namespace specified).

**Fix.** Authenticate and push. Verify the GPU-free snippet runs against the *published* dataset, not the local copy. Link it from the report's §13 and §14.

**Cost:** minutes, once credentials exist.

### P1-9. Blueprint ledger stale in six places
Superseded by `parallax_blueprint_v3.md`, which already: resolves the 0.0297 anomaly, moves position-accumulation to verified, falsifies the position-absent risk, records SGLang as materialized, records the pre-registration reversal, and adds Phase 1.5 as an amendment.

**Fix.** Commit v3 to the repo, archive v2, and confirm no script or doc still references v2's ledger.

**Cost:** minutes.

**CLOSED, in Stage 0.5.** `architecture.md` is v3, committed. No separate v2 file ever existed on disk to archive (only the pre-v2 original, archived as `docs/archive/blueprint_v1_superseded.md`). Every "v2" mention remaining in `architecture.md` is explicitly framed as historical/superseded ("Original claim (v2), retained for the record", "v2's version is unsendable"). Confirmed: zero "v2" references in `reports/parallax_report.md`.

---

## P2 — Accuracy and completeness.

### P2-1. §13 breaks its own one-command rule
The E0a row says "per cell + manual aggregation." §4 and §13's preamble both assert one command, no manual steps. **Write the aggregation script or change the claim.** Same audit for every other row — verify each command actually produces the number as printed.

**CLOSED. Every analysis row in §13 re-run this pass; two gaps found and closed, one number's provenance fixed:**
- **E0a**: "manual aggregation" was real. Wrote `scripts/phase1_e0a_analyze.py` — reproduces `reports/phase1/e0a_floors.json` exactly (batch-composition effect: mean 0.02069, CI 0.01940–0.02196, matching the report verbatim).
- **E0b**: same gap, undocumented — the capture script only captures one run; nothing aggregated the floor. Wrote `scripts/phase0_5_e0b_analyze.py` — reproduces `e0b_floors.json` and `e0b_floors_full_configset.json`, byte-identical on the first (after fixing a bug in my own first draft that had nulled out the `cross_engine_p99_temp1_topp1` field instead of computing it — caught before committing).
- **Oracle (§7)**: HF-fp32-vs-fp64 (the oracle-pipeline validation number, mean 2.7e-6) was previously reproducible only by assembling code fragments. Added to `scripts/phase1_9_stage_c_analysis.py`.
- Every other analysis row re-run and diffed against committed output: byte-identical, or differing only in a `git_commit` metadata field / bootstrap-draw-count precision.
- Capture-only rows (E0a/E0b/E0c raw cells, the 2⁵ factorial matrix) explicitly **not** re-executed — stated as such, not silently skipped.
- §13 preamble now states the shell every command assumes and confirms every row is a single invocation, per the session's own standing requirement.

### P2-2. Batch-invariant latency cost unmeasured
Blueprint Phase 2 item 3(a) requires the real latency cost against the reported 1.6–2.1×. It's a wall-clock measurement of the same configs already being run, and it's the number a practitioner deciding whether to enable the flag actually needs. Report as wall-clock per generation, matched configs, flag on vs off, with variance across repeats.

### P2-3. Corpus deviation must be stated, not fixed
Blueprint specified 500–1000 pairs with deliberately-seeded rare tokens; actual is 200 alpaca prompts, deterministic slice, no seeding. **Amend the spec, not the corpus** — re-basing would break comparability across all four phases. State in the report: n=200 bootstrap clusters beside every interval; rare tokens arrived incidentally, so the rarity effect is plausibly *understated* relative to an enriched corpus (the conservative direction).

**CLOSED.** `reports/parallax_report.md` §4 rewritten with the spec-deviation statement and the incidental-rare-tokens/conservative-direction caveat, both previously absent from the report body (only present in `architecture.md`'s ledger).

### P2-4. §1 leads with a claim it retracts
The report opens with the full v2 claim including dose-response, then withdraws half in the next sentence. Lead with the delivered claim (blueprint v3 §1) and put dose-response in future work. A claim you retract reads as scope you failed rather than scope you declined.

**CLOSED.** `reports/parallax_report.md` §1 rewritten to lead with the delivered claim, updated to also reflect this session's own new findings (fp16 PASS, §8.5). Dose-response stated as future work in its own sentence, not retracted mid-paragraph.

### P2-5. Drop or verify arXiv 2605.14220
v2 listed it as the framing citation; it appears nowhere in the report and was never verified. Drop it unless a direct read confirms it. Do not conflate it with sail-sg's arXiv:2510.26788 — different artifacts.

**CLOSED, already satisfied.** Confirmed via search: this citation appears nowhere in `reports/parallax_report.md`. Nothing to drop.

### P2-6. Cold-email hook rewrite
v2's hook promises dose-response, version-regression tracking, and determinism verification. One of three exists. Use blueprint v3 §11's replacement, which is built only from delivered findings.

**CLOSED, and the "already-fixed" v3 replacement was itself found stale in this pass.** `architecture.md`'s existing replacement hook claimed batch-invariant mode delivers "no detectable trainer-alignment benefit" — overturned by P0-4's family-wise correction (the effect is real, small, and adverse). Also used the pre-P0-3 "two-thirds survives" percentage-attributable framing. Rewritten to reflect the corrected findings plus the FP16 PASS result.

### P2-7. Blueprint §8's repo layout does not describe the repo
*Discovered during Phase 1.9 Stage 0 inventory.* As-built uses `common/` (4 files: `repro.py`, `stats.py`, `sampling_transform.py`, `__init__.py`) where §8 describes a `harness/` package (`backends/{hf,vllm}_backend.py`, `prompts.py`, `runner.py`, `metrics.py`, `stats.py`), and `data/` + `reports/` where §8 says `results/`. Missing entirely: `pyproject.toml`, `configs/corpus.lock`, `experiments/*.yaml`, `figures/`.

**Fix.** Correct the blueprint's §8 to describe as-built. Do not refactor the repo to match the document — that's the surface-not-evidence failure the guardrails name, spent on a document, not a number.

**Two exceptions assessed as genuinely cheap** (reported here, not created — assess-before-create per instruction):
- **Pinned dependency manifest.** The reproducibility rule (§6 "every number carries versions... in the output") is currently satisfied only in per-run metadata JSON, not as a single published, installable pin. A full `pip freeze` in the venv is 198 packages (the vLLM transitive closure) — too noisy to hand-maintain. A minimal pinned manifest of the 8 direct deps actually imported by `common/`/`scripts/` (`torch==2.11.0`, `transformers==5.14.1`, `vllm==0.26.0`, `numpy==2.4.6`, `pandas==3.0.5`, `pyarrow==25.0.0`, `PyYAML==6.0.3`, `datasets==5.0.0`) as either `pyproject.toml` deps or a `requirements.txt` is a few minutes of work.
- **`configs/corpus.lock`.** A corpus hash is already computed and sitting in `dataset_release/manifest.json` (`corpus_hash`). Writing it out to a dedicated `configs/corpus.lock` is copying one existing value, not a new computation.

Both are additive files, not renames or moves — no refactor risk. Recommend doing both in Stage E as part of the release-mechanics pass, pending confirmation.

**CLOSED, both created in Stage E, generated programmatically.** `scripts/generate_pinned_manifest.py` produces `requirements.txt` from `importlib.metadata` + each package's own runtime `__version__`, diffing the two — **found one real mismatch this way**: `torch`'s pip-metadata version (`2.11.0`) drops the CUDA build tag that `torch.__version__` preserves (`2.11.0+cu130`); pinned using the runtime value since that's what actually identifies the installed build. This is exactly the class of error a hand-typed manifest would silently produce (the earlier assessment's hand-typed list happened to get all 8 right, but this session's own P0-5/P0-6 pattern — cheap-to-make, invisible-once-written errors — is precisely why "generate, never hand-type" is now the rule, not just a preference). `configs/corpus.lock` copies the existing `corpus_hash` from `dataset_release/manifest.json` — one value, reused, not recomputed.

### P2-8. Environment invocation was undocumented
*Discovered during Phase 1.9 Stage 0.* This session's default shell (Windows git-bash) has no access to the project's venv/CUDA — every real command must run inside WSL2 Ubuntu, and `wsl.exe`'s Windows↔Linux interop mangles argv-forwarding wrappers and multi-statement `-lc` strings (confirmed by direct test: a wrapper script silently dropped arguments containing spaces/flags). **Fix.** Documented in `CLAUDE.md` ("Shell requirement") and must be stated beside every command in the report's reproduction table (P2-1). No further action here — closure entry only, so it appears in the log.

### P2-9. Deferred items register
Items deferred for authorization reasons (not skipped, not forgotten) are listed in **Deferred items** below, with the reason and the phase each moves to. A deferral that isn't written down reads as an omission later.

### P2-10. The "~49× interval-width reduction" claim compared two different axes, not two designs
**Problem**, found in review. §8's opening compared Phase 1's free-running bf16-vs-fp16 (whole-model dtype) CI width against Phase 1.5's `lm_head_precision` (bf16-head vs fp32-head, output-projection-only) CI width, attributing the narrowing to switching from free-running to teacher-forced scoring. Verified: Phase 1.5's factorial never tested a whole-model bf16-vs-fp16 axis (no such cells exist in `reports/phase1_5/e2tf/`) — these are different axes, not the same comparison under two designs.

**CLOSED.** Claim dropped from `reports/parallax_report.md` §8, not recomputed — a genuinely matched comparison doesn't exist yet. Will exist once P1-1 (the authorized FP16 instrument-check run, teacher-forced bf16-vs-fp16) lands; report it then.

### P2-11. `max_num_seqs` surviving Holm-Bonferroni, and its connection to E0a, wasn't in the report
**Problem**, found in review. §8 dismissed `max_num_seqs` by variance share alone (0.29%, grouped with "everything else <0.3%") without noting it's one of only 3 of 31 effects statistically robust at the family-wise level (P0-4). Separately, its existence as a batch-size-cap effect on the vLLM side was never connected to §5's E0a finding that the **HF** side is batch-composition-sensitive (mean 0.02069) — one coherent story split across two sections with no cross-reference.

**CLOSED.** `reports/parallax_report.md` §8 rewritten: three robust effects, not one (`lm_head_precision` dominant in magnitude; `max_num_seqs` and `batch_invariant` small-but-robust), plus the E0a cross-reference paragraph. §10 also rewritten: `batch_invariant`'s effect restated as "small but statistically robust adverse effect" (was "essentially nothing"), flagged as a candidate upstream *question* (not a bug report) for release mechanics — not filed this session, no new scope authorized.

---

## Deferred items

| Item | Reason deferred | Moves to |
|---|---|---|
| P2-2 (batch-invariant latency, wall-clock) | Requires a new capture (timing runs at matched configs, flag on/off). Phase 1.9 authorizes exactly one new run (P1-1, the FP16 instrument check); this would be a second. | Post-1.9 continuation — can share environment setup with Phase 2 item 2 (version-regression) if that gets authorized. |

---

## P3 — Decisions, deferred by rule until P0/P1 close.

- **Phase 2 item 2 (version-regression across vLLM releases).** Cheapest remaining item; gives the harness a CI reason to exist; now a precise instrument because teacher-forced scoring has no self-noise.
- **Phase 2 item 1 (dose-response curve).** Highest ceiling, ~4 weeks, **not authorized.**
- **Phase 2 items 4, 5 and LoRA class 5.** Item 4 partially unlocked by P1-3.
- **The 3-week clock on vllm#50292** (filed 2026-07-29). No response by ~2026-08-19 → the harness has no external verifier; ship the report and stop per the kill conditions.

---

## Execution order

0. **P0-5, P0-6** — found in review, resampling-unit correction (factorial + position/rarity) and the Phase 1 position-curve audit it made urgent. **CLOSED.**
1. **P0-1, P0-2** — rewritten against P0-5/P0-6's corrected intervals, not the original fix-list wording. **CLOSED.**
2. **P0-3, P0-4** — editing, and the family-wise correction (done, not the rephrasing). **CLOSED.**
3. **P1-2, P1-5, P1-3, P1-4** — analysis batch on committed data.
4. **P1-1** — the one authorized run. Criteria committed to `gates.yaml` first.
5. **P1-6, P1-7, P2-1** — provenance and phrasing audit across the whole report.
6. **P1-8, P1-9, P2-2 through P2-6** — release mechanics.
7. Log each closure in `reports/decisions.md` with the date and the number.

## Definition of done for Phase 1.9

- [x] All P0 items closed; no stated conclusion contradicts a table (P0-1 through P0-6; P0-1/P0-2 downgraded, not just refined, where the data required it)
- [x] P1-1 run complete with its outcome recorded against pre-registered predicates — **PASS**
- [x] Criterion (c) evaluated where evaluable, declared undefined where not (temp=0.3 only, 8.03× CI 6.45–10.12)
- [x] ESS, exceedance fractions, K3 KL, sequence-level sums present (ESS reclassified in Stage C.1 — headline collapse was calibration, apples-to-apples decline is the real, smaller finding)
- [x] Oracle ratio bootstrapped, cluster count stated (11.80×, CI 10.62–13.16, n=20)
- [x] Every number labelled with experiment ID, scoring method, corpus (standing requirement added after P0-5/P0-6, applied throughout Stage C/D/E)
- [x] No "exactly zero" floor claims; repeat counts stated (P1-7)
- [x] Every §13 command verified to produce the number as printed (P2-1; two aggregation gaps found and closed, one number's provenance fixed)
- [ ] Dataset pushed; GPU-free snippet verified against the published copy — **blocked on credentials** (P1-8; user declined to supply HF_TOKEN/namespace this session, asked explicitly)
- [x] Blueprint v3 committed, v2 archived (confirmed already satisfied, Stage 0.5 / P1-9)
- [x] Repo committed (every stage committed incrementally, working tree clean)