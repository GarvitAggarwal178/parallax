# Decisions log

One line per firing: date, trigger, number. Guardrails Part 6.

---

**2026-07-28 — Phase 0.5 item 7 (precondition check, not a trigger itself).**
Batch composition was **NOT pinned** across the two capture processes behind the 24% self-consistency finding (`temp1.0_topp1.0__raw_logprobs` vs `temp1.0_topp1.0__processed_logprobs`).

Evidence (`phase0_run.log`, both engine-init blocks): `enable_chunked_prefill=True`, `max_num_batched_tokens=8192`, no `max_num_seqs` override, "Asynchronous scheduling is enabled" logged at every engine instantiation. `scripts/01_capture_vllm.py` submits all 200 prompts in a single `llm.generate()` call with no request pacing, staggering, or scheduler-determinism flag. No code path or log evidence guarantees identical per-step batch membership across independent process runs.

**Consequence for Guardrails §6.1:** if criterion (c) fails later in this phase, the applicable row is **Compound kill** ("(c) fails AND batch composition was not pinned across capture processes" → KILL), not Repivot. This does not by itself kill anything — (c) has not been evaluated yet (that requires item 5, E0b) — it only determines which branch fires *if* (c) fails.

---

**2026-07-28 — Phase 0.5 sub-gate: PASSED, 4 of 4 criteria, no exemptions.**

- (a) Present: PASS. Cross-engine mean |Δlogp| CI excludes zero at all 3 configs (e.g. temp=1.0: 0.0231, CI 0.0217-0.0245, n=199 prompts).
- (b) Structured: PASS via rarity axis (disjunctive, pre-registered). Trend slope CI excludes zero at all 3 configs (e.g. temp=0.3: slope −0.52043, CI −0.54165 to −0.50182). Position axis alone was weak/marginal and is not the basis for the pass.
- (c) Above floor: PASS at temp=1.0/top_p=1.0 (the config item 5 specified). Cross-engine p99 |log r| = 0.14695 vs within-engine teacher-forced E0b floor = exactly 0.0 (4-run matrix, off/on VLLM_BATCH_INVARIANT, both bitwise-identical). Ratio unbounded, clears the 5× threshold trivially. Not independently re-verified at the other 2 configs (out of item 5's specified scope).
- (d) Harness self-noise: PASS. Cast-point audit (item 1) found no fp32/bf16 asymmetry between backends. HF fp32 rig check (item 2): 1671/1671 tokens bitwise identical across independent processes, 0.0 max diff. Self-noise ≈0%, well under the 10% threshold.

**0.0297 anomaly: resolved.** Confirmed as genuine within-vLLM free-running-mode noise (branch 2 of blueprint §2), driven by unpinned batch composition (item 7) — not a cast-point bug (branch 1, refuted by item 1) and not a matched/mismatched-token contamination artifact (branch 3, checked directly on temp1.0_topp1.0 raw data and refuted — the reported number was already computed on the token-identity-matched subset).

**Guardrails §6.1 trigger check:** Terminal kill — no ((a) CI excludes zero). Compound kill — no ((c) does not fail, so the AND-condition is false regardless of item 7's not-pinned finding). Repivot — no ((c) does not fail). Fix — no ((d) passes, no asymmetry found). Not-a-kill — moot, (b) passed. **No trigger fires. Phase 1 is unblocked.**

Full report: `reports/phase0_5_gate_report.md`.

---

**2026-07-28 — Phase 1 gate: EMPTY ATTRIBUTION TABLE trigger fires (Guardrails §6.2).**

E2 factorial (16 cells, 2^4 design on attention_backend x max_num_seqs x enforce_eager x batch_invariant, all bf16) + dtype anchor (bf16 vs fp16 sail-sg sanity check): **0 of 16 tested effects have a bootstrap CI excluding zero.** Largest point estimate (attn:mns interaction) is 0.00118 against a CI of (-0.00446,+0.00660). dtype diff (bf16-fp16) is 0.0056 against CI (-0.0107,+0.0212).

Per configs/gates.yaml phase1_triggers.empty_attribution_table: condition met, action KILL.

Also: pre-registered flat-position-curve expectation did NOT hold (real, robustness-checked growth 0.0221->0.0270 across position, survivorship bias explicitly ruled out via a 1955-sequence full-length-only subset showing the identical pattern). Reported per pre-registration commitment, not treated as automatic belief until scrutinized.

Also: a real bug was found and fixed mid-phase -- VLLM_ATTENTION_BACKEND env var does not exist in vLLM 0.26.0 (silently ignored, no error); correct mechanism is LLM(attention_backend=...). 8 of 16 E2 cells were regenerated after the fix before any conclusion was drawn.

Full report: reports/phase1_gate_report.md

---

**2026-07-29 — Phase 1.5 gate: OUTCOME C (fail-and-stop), lm_head_precision effect real but knife-edge.**

Teacher-forced 2^5 factorial (32 cells, removes free-running token-rarity confound). lm_head_precision main effect (bf16-fp32): +0.00508, CI (+0.00475,+0.00540) -- tight, excludes zero, correct direction (fp32 reduces divergence), but straddles the pre-registered +/-0.005 practical-significance bound (ci_lo just inside, ci_hi just outside). Per configs/gates.yaml phase1_5 pre_registered_outcomes: does not clear outcome A (needs ci_lo > 0.005) or outcome B (needs ci_hi <= 0.005). Outcome C by the rule as written.

Per phase1_5_kill_conditions.wide_ci: STOP, writeup only, no third attempt. Session cap respected -- not extended to try to resolve the knife-edge.

Also: found and fixed a sign-inversion bug in the outcome-classification code (checked for CI confidently below -0.005 instead of above +0.005 for outcome A) before trusting the result. Did not change the outcome for this data (both versions agree on C by elimination) but was fixed regardless.

Also: determinism-not-alignment writeup extracted with the tight CI, per the review's revised path. Landed differently than predicted -- VLLM_BATCH_INVARIANT shows a real (CI excludes zero) but tiny effect on trainer-engine divergence (+0.00063, CI +0.00031 to +0.00096), not the clean zero the review's framing anticipated, and in the wrong direction (batch-invariant mode very slightly increases divergence from the trainer even as it fully eliminates self-inconsistency, 24%->0%). Reported as computed.

Full reports: reports/phase1_5_gate_report.md, reports/phase1_5_determinism_not_alignment.md

---

2026-07-29 — Phase 1.5 recorded as Outcome C per gates.yaml (ci_lo > 0.005), committed pre-run at 3e19283. A post-hoc proposal to relabel this PASS-informative under a looser "CI excludes zero" reading was raised and **rejected**: that reading is unsound across 31 effects (~1.5 expected spurious exclusions at 95%), and the pre-run encoding takes precedence over post-hoc reinterpretation per Guardrails Pattern 1. Result unaffected: lm_head_precision +0.00508, CI (+0.00475, +0.00540). Consequence unchanged: stop, no extension, no retry, proceed to writeup.

---

**2026-07-30 — Phase 1.9 Stage 0: fix-list item P2-2 (batch-invariant latency) deferred, not skipped.**

P2-2 requires a new capture (wall-clock timing at matched configs, `VLLM_BATCH_INVARIANT` on/off, with repeats for variance). Phase 1.9 authorizes exactly one new experimental run this session (P1-1, the FP16 bf16-vs-fp16 instrument check); P2-2 would be a second. Deferred to the post-1.9 continuation, where it can share environment setup with Phase 2 item 2 (version-regression) if that gets authorized. Logged per fix_list.md "Deferred items" register (P2-9).

---

**2026-07-30 — Phase 1.9 P0-5, found in review: invalid resampling unit in pooled Phase 1.5 analyses. Fourth bug this project has caught before publication (methods appendix).**

`scripts/phase1_5_position_by_head.py` / `scripts/phase1_5_rarity_by_head.py` bootstrapped on `cell + "_" + prompt_idx` as the cluster id when pooling the 16 engine configs sharing a head dtype — 16 correlated re-scores of the same teacher-forced sequence treated as independent clusters (true n=121/200 prompts, not the 1936/3200 the old `n_prompts` field claimed). Separately, `scripts/phase1_5_e2_analyze.py` (the 2⁵ factorial) resampled real prompts but independently per cell, breaking the pairing a repeated-measures contrast needs — a different, largely conservative bug, not the same one.

Recomputed every pooled quantity with prompt as the true resampling unit (`scripts/phase1_9_p0_5_prompt_level_recheck.py`; full old-vs-new table `reports/phase1_9/p0_5_prompt_level_recheck.md`). Outcome, audited per-quantity, no blanket correction factor:

- `lm_head_precision`: CI (+0.00475,+0.00540) → (+0.00470,+0.00549), 1.23× wider. Outcome C unchanged.
- `batch_invariant`: CI (+0.00031,+0.00096) → (+0.00045,+0.00079), **0.53× — tighter, not wider.** Directly refutes the hypothesis (raised in review) that this effect would lose significance under correct clustering.
- Position growth ratio-of-ratios (P0-1's central number): CI (0.4655,0.8004) → **(−0.2371,1.0461)** at true n=121 — spans zero-effect and proportional territory both. **P0-1's "disproportionate LM-head contribution" claim does not survive; downgraded to a directional-only observation, not a defensible finding.**
- Rarity level-normalized-slope ratio (P0-2): CI (1.0093,1.0218) → (1.0014,1.0308) at true n=200 — essentially unchanged.

Audited and confirmed clean (genuine prompt-level clustering already, no fix needed): E0a/E0b/E0c/E1 floors, rig check, Phase 0.5 importance-ratio/rarity analyses, Phase 0's `03_analyze.py`, Phase 1.5's residual script. Noted but explicitly not corrected: Phase 1's original 4-factor factorial (`phase1_e2_analyze.py`) shares bug 2's pattern — out of P0-5's scope since it's a historical, already-gated result; flagged for a future session rather than reopening a closed gate outcome unprompted.

---

**2026-07-30 — P0-6 (urgent, requested ahead of Stage B): the Phase 1 published position-curve reversal used the same invalid clustering as P0-5, and does not survive intact.**

The report's §9 headline claim ("pooled across all 16 bf16-dtype factorial cells, divergence grows from 0.0221 to ~0.0270, non-overlapping CIs") — the evidentiary basis for the pre-registration-reversal claim the report called its strongest credibility signal — was reconstructed from `reports/phase1/e2/*.parquet` (no surviving script; none was ever committed for this number, itself a reproducibility gap). Reconstruction matches the published claim closely under the same `(engine_config, prompt)`-pooled clustering P0-5 found invalid (`scripts/phase1_9_p0_6_phase1_position_audit.py`).

At the true prompt level: **unfiltered (n=200), the growth CI includes zero (−0.0003, 0.0062) — does not survive.** Restricted to prompts where all 16 engine configs independently generated to near-full length (n=114, a stricter survivorship criterion than the original per-(cell,prompt) 1955/3200 subset, which had the same clustering bug as the claim it was checking), **growth CI (0.0010, 0.0080) excludes zero — survives, narrowly, at a much smaller magnitude than published.**

**Verdict, stated as computed, not forced to either clean outcome:** this is neither "the reversal stands" nor "the pre-registered null stands." Position accumulation at 0.5B is **CONTESTED**. `architecture.md` §2 updated: position accumulation moved from "Verified by own runs" to a new "Contested — pending resampling-unit audit" section; §12 risk register row "Position structure absent at 0.5B" reverted from **Falsified** to **Open**. `reports/parallax_report.md` §9 and §11 rewritten to state the contested status plainly, drop the now-unsupported "dissociation" framing (P0-2), and stop citing the position-growth mechanism as evidence for where the §8 residual most plausibly lives.

---

**2026-07-30 — Stage B: P0-1 through P0-4 closed, rewritten against the corrected (P0-5/P0-6) intervals, not the original fix-list wording.**

- **P0-1 (position-growth vs. LM head): downgraded, not refined.** The disproportionate-contribution claim does not survive at the true n=121 prompts — ratio-of-ratios CI (−0.2371, 1.0461), fp32-head growth CI (−0.0001, 0.0020) includes zero. Report now states both "LM head contributes disproportionately" and "fp32-head growth is real" as **undetermined**, point estimates given as directional only. This supersedes the original fix-list wording, which assumed the disproportionate-contribution finding would merely need refined ratios — it does not survive at all.
- **P0-2 (rarity/position dissociation): rarity stands alone, dissociation dropped.** Rarity's level-invariance (ratio 1.0156, CI 1.0014–1.0308 at true n=200) is verified and reported as a standalone result. The "sharpest mechanistic result available" dissociation framing is retracted — it required position to be an established non-proportional effect, which per P0-6 it is not.
- **P0-3 (min/max category error): applied as originally specified.** "Engineering configuration accounts for the remaining 33.8%" replaced with the swing/residual phrasing the fix list specified; note that `architecture.md`'s ledger already carried the corrected phrasing pre-session, only `reports/parallax_report.md` needed the edit.
- **P0-4 (batch_invariant family-wise correction): did the correction, not the rephrasing.** Holm-Bonferroni across all 31 effects on the corrected bootstrap (`scripts/phase1_9_p0_4_holm_bonferroni.py`): **3 of 31 survive** — `lm_head_precision`, `batch_invariant`, `max_num_seqs` (p < 0.0002 each). `batch_invariant`'s effect (+0.00063, CI 0.00045–0.00079 corrected) is not a family-wise artifact; report and ledger both updated to say so plainly instead of hedging with "at the family-wise noise expectation."

Commit: scripts `phase1_9_p0_4_holm_bonferroni.py`, `phase1_9_p0_6_phase1_position_audit.py`; reports `phase1_9/p0_4_holm_bonferroni.{json,md}`, `phase1_9/p0_6_phase1_position_audit.{json,md}`; edits to `architecture.md`, `reports/parallax_report.md`, `fix_list.md`.

---

**2026-07-30 — P0-6 revised, second pass: the unfiltered and survivorship-controlled position analyses are not co-equal, and the survivorship-controlled one passes a bucket-coverage check. Verdict upgraded from "contested" to "real, narrow, fragile."**

Review of the first-pass P0-6 report correctly identified that treating the unfiltered (n=200) and survivorship-controlled (n=114) analyses as jointly "contested" understated what the correct analysis establishes. The unfiltered analysis is confounded by cohort composition (later buckets have fewer contributing prompts) and its null result is not evidence against growth, not a valid competing test. The survivorship-controlled analysis is the methodologically correct one — a fixed cohort contributing to every bucket, within-sequence by construction.

**Bucket-coverage check, run as requested before trusting this:** verified all 114 survivorship-controlled prompts, across all 16 engine configs (1824/1824 `(prompt, config)` pairs), reach the full position 63 — not just the ≥60 threshold used to select them. No partial-bucket composition drift within the last bucket. Same check on Phase 1.5's teacher-forced n=121 subset: also 100% full-length (121/121).

**Revised verdict:** position accumulation at 0.5B is real on the methodologically correct analysis — growth CI (0.0010, 0.0080) at n=114, excludes zero — but narrow, fragile (lower CI bound close to zero), and scoped to the 57% of prompts reaching near-full length, not the corpus-wide effect originally published. `architecture.md` §2 section renamed from "Contested" to "Verified, narrowed and re-scoped"; §12 risk register row reverted from Open back to **Falsified, narrower scope** — the original falsification stands, just not at the magnitude or corpus coverage originally claimed. `reports/parallax_report.md` §9 rewritten accordingly.

**Two additional corrections made in the same pass, both found in review, neither previously in the report:**

1. **The "~49× interval-width reduction" claim (§8 opening) has been dropped, not recomputed.** It compared Phase 1's free-running bf16-vs-fp16 (whole-model dtype) CI width against Phase 1.5's `lm_head_precision` (bf16-head vs fp32-head, output-projection-only) CI width — verified these are not the same axis (Phase 1.5's factorial never tested a whole-model bf16-vs-fp16 comparison; no such cells exist in `reports/phase1_5/e2tf/`). The claim conflated a design change (teacher-forced vs. free-running) with an axis change (whole-model dtype vs. head-only precision). Removed; a genuinely matched comparison will exist once Stage D's authorized P1-1 run (bf16 vs fp16, teacher-forced) lands.
2. **`max_num_seqs` surviving Holm-Bonferroni was a finding the report wasn't stating.** §8 previously dismissed it by variance share alone (0.29%, grouped with "everything else <0.3%"), without noting it is one of only 3 of 31 effects statistically robust at the family-wise level. Rewritten: three robust effects, not one — `lm_head_precision` dominates magnitude, `max_num_seqs` and `batch_invariant` are small-but-robust. Cross-referenced to §5's E0a finding (HF-side logprobs are batch-composition-sensitive, mean 0.02069) as one coherent story — batch configuration affects numerics on both sides of the comparison — previously split across two sections with no cross-reference.

`reports/parallax_report.md` §10 also rewritten: `batch_invariant`'s effect restated as "small but statistically robust adverse effect on trainer alignment" (not "essentially nothing"), and flagged as a candidate upstream question (not a bug report) for release mechanics, not filed this session.

Commit: edits to `architecture.md`, `reports/parallax_report.md`, `fix_list.md`. No new scripts this pass (bucket-coverage check and the two corrections were verified inline, not committed as separate analysis scripts — see fix_list.md note on reproducibility of the coverage check).

---

**2026-07-30 — Stage C: P1-2 through P1-7 closed. Committed data only, no new capture.**

All computed by the new `scripts/phase1_9_stage_c_analysis.py`, every interval stating its clustering unit and true n:

- **P1-2:** gate criterion (c) evaluated on p99, not just the mean, at the one config where it's defined (temp=0.3, floor nonzero). Ratio **8.03×, 95% CI (6.45, 10.12)**, n=200 true prompts, paired bootstrap. Clears the 5× bound entirely.
- **P1-3:** ESS computed per config and for the min/max factorial cells (headline pairing; **reclassified in Stage C.1 below before this became a public claim** — see that entry for the corrected number).
- **P1-4:** exceedance fractions (existing Phase 0.5 computation, never previously surfaced), K3 KL, and sequence-level metrics (Σ log r, max |log r| per sequence, mean K3 KL per sequence) added per config and for the min/max factorial cells.
- **P1-5:** oracle ratio bootstrapped directly: **11.80×, 95% CI (10.62, 13.16), n=20 true clusters** — reproduces the exact point estimate as a sanity check before trusting the interval.
- **P1-6:** both fix-list problems resolved (not just labeled) — Problem A traced to a genuine metric difference (§8's factorial is raw-vs-raw, not apples-to-apples; direct test confirms vLLM-raw-vs-HF-raw at temp=0.7 falls inside §8's factorial range and far from the apples-to-apples number). Problem B already resolved in P0-6. **Found during the audit, not anticipated:** §4's method section was itself describing the invalid `(cell, prompt)` pooling as the project's standing bootstrap convention — fixed to state the corrected rule.
- **P1-7:** global phrasing sweep, §4/§5/§10 — "no detected mismatches/no detectable self-noise at n=2 process repeats" everywhere a floor claim previously said "exactly 0.0"/"exactly zero."

---

**2026-07-30 — Stage C.1: ESS collapse reclassified as predominantly calibration (TRL #4159), not a novel finding. Caught in review before publication.**

Stage C's reported ESS/N collapse (94.1%→22.1%→12.9% across temp 1.0→0.7→0.3) was computed with `logr = hf_logprob_raw − vllm_logprob_processed` — the **headline** pairing, the same one whose ~13× cross-engine growth across these three configs is documented elsewhere in this project (§6 apples-to-apples vs. headline comparison, Phase 0's calibration check) as predominantly the sampling-transform gap itself (TRL #4159), not novel divergence.

Recomputed with the apples-to-apples pairing (`scripts/phase1_9_stage_c1_ess_confound_check.py`, same transform reapplied to HF's logits, finite subset): ESS/N is 94.1% / **88.1%** / **64.6%** at temp 1.0/0.7/0.3 — the collapse at temp=0.7 (94%→22%) almost entirely disappears (94%→88%). **A smaller, real decline survives**: apples-to-apples ESS CI at temp=1.0 (183.7, 190.6) and temp=0.3 (110.5, 155.2) do not overlap.

**Classification: the originally-reported collapse is predominantly calibration — the harness correctly detecting the documented TRL #4159 semantic trap, zero novelty claimed, per guardrails Part 2.** The defensible finding is the apples-to-apples decline: ESS/N falls from 94.1% to 64.6% (not 12.9%) at temp=0.3 — real, CI-confirmed, but a materially smaller effect than the uncorrected number implied. `reports/parallax_report.md` §6 rewritten with both numbers, the headline-pairing figure explicitly not carried forward as a claim. `fix_list.md` P1-3 closure note corrected to match.

Commit: script `phase1_9_stage_c1_ess_confound_check.py`, report `phase1_9/stage_c1_ess_confound_check.json`; edits to `reports/parallax_report.md` §6, `fix_list.md`.

Commit: script `phase1_9_stage_c_analysis.py`, report `phase1_9/stage_c_analysis.json`; edits to `reports/parallax_report.md` (§4, §6, §7, §8, §13), `fix_list.md`.

---

**2026-07-30 — Stage D: P1-1 FP16 instrument check, the one authorized new run this session. Outcome: PASS.**

Predicate corrected before the run: `fix_list.md`'s original P1-1 predicate was self-contradictory ("INFORMATIVE NULL: CI excludes zero and is narrower than ±0.002" — a null requires the interval to *include* zero) and had no adverse-direction outcome. Corrected predicate (PASS/ADVERSE/INFORMATIVE_NULL/INCONCLUSIVE, full definitions in `configs/gates.yaml` Phase 1.9 §P1-1) committed as its own commit (`29946f1`), before this analysis was run, per this project's own precedence rule.

Design: whole-model dtype (bf16 vs fp16), teacher-forced, both attention backends (FLASH_ATTN, TRITON_ATTN), on Phase 0's frozen temp=0.7/top_p=0.9 corpus (200 prompts) — the matched comparison Stage C's P1-6 audit established had never been run (Phase 1 tested this axis under the discarded free-running design; Phase 1.5 tested LM-head-only precision, not whole-model dtype).

Pre-flight, before trusting any of it: dtype confirmed honored via the engine's own reported config (`torch.float16`/`torch.bfloat16`, not the passed argument — the `VLLM_ATTENTION_BACKEND` no-op precedent), zero inf/NaN across all 4 vLLM cells and both HF references (fp16's narrower dynamic range was a real risk, checked directly).

**Result: d = mean|log r|(bf16) − mean|log r|(fp16) = +0.01533, 95% CI (+0.01442, +0.01628), n=200 true prompts** (paired bootstrap, true-prompt-level, both backends carried per resampled prompt — not `(backend, prompt)` pseudo-clusters, per P0-5's standing rule). `ci_lo > 0` → **PASS**. Consistent across both backends independently (+0.0155 FLASH, +0.0152 TRITON). Bf16/fp16 ratio 7.67× — close to sail-sg/Relax's published ~7.7× at 4B, noted as a point-estimate coincidence, not claimed as meaningful agreement (different scale, different corpus).

**This is the first time this project's instrument has reproduced a published external effect.** Written up `reports/parallax_report.md` §8.5.

Commit: script `phase1_9_p1_1_vllm_dtype_capture.py`, `phase1_9_p1_1_analyze.py`; predicate `configs/gates.yaml` (separate commit `29946f1`); reports `phase1_9/p1_1/*`, `phase1_9/p1_1_fp16_instrument_check.json`; new HF references `reports/phase1/e1/e1_{fp16,bf16}_cuda_temp0.7_topp0.9.parquet`; edits to `reports/parallax_report.md` §8.5/§13, `fix_list.md`.

---

**2026-07-30 — Stage E, first batch: P1-9, P2-3 through P2-7 closed. P1-8 marked blocked-on-credentials (user declined to supply HF_TOKEN/namespace this session, asked explicitly, not guessed).**

- **P1-9:** confirmed already satisfied — `architecture.md` is v3, committed; no separate v2 file ever existed to archive (only the pre-v2 original, archived in Stage 0.5); zero "v2" references in `reports/parallax_report.md`.
- **P2-3:** `reports/parallax_report.md` §4 rewritten with the corpus spec-deviation statement and the incidental-rare-tokens/conservative-direction caveat — previously only in `architecture.md`'s ledger, not the report body.
- **P2-4:** §1 rewritten to lead with the delivered claim (dose-response as a separate future-work sentence, not a mid-paragraph retraction), updated to reflect this session's fp16 PASS finding.
- **P2-5:** confirmed already satisfied — arXiv 2605.14220 appears nowhere in the report.
- **P2-6:** cold-email hook in `architecture.md` rewritten — **the existing "v3 replacement" was itself found stale**: it claimed batch-invariant delivers "no detectable trainer-alignment benefit" (overturned by P0-4) and used the pre-P0-3 percentage-attributable framing. Corrected, plus the FP16 result added.
- **P2-7:** `requirements.txt` and `configs/corpus.lock` created, both additive, no repo refactor. `scripts/generate_pinned_manifest.py` generates the former programmatically (`importlib.metadata` diffed against each package's runtime `__version__`) — **found one real mismatch this way**: `torch`'s pip-metadata version (`2.11.0`) silently drops the CUDA build tag (`torch.__version__` = `2.11.0+cu130`); pinned using the runtime value. `configs/corpus.lock` copies the existing hash from `dataset_release/manifest.json`.

Commit: scripts `generate_pinned_manifest.py`; new files `requirements.txt`, `configs/corpus.lock`; edits to `reports/parallax_report.md` (§1, §4), `architecture.md` (§11), `fix_list.md`.

---

**2026-07-30 — Stage E: P2-1 reproduction audit. Every analysis row in §13 re-run; two undocumented manual-aggregation gaps closed, one number's provenance fixed.**

Re-ran every analysis-producing row in `reports/parallax_report.md` §13 and diffed the output against the committed file. Two real gaps found, matching the fix list's own suspicion about E0a and extending it to E0b (not previously named):

- **E0a**: "capture per cell + manual aggregation" was accurate — no committed script computed the floor from the 12 raw cells. Wrote `scripts/phase1_e0a_analyze.py`; reproduces `reports/phase1/e0a_floors.json`'s batch-composition effect exactly (mean 0.02069, CI 0.01940–0.02196).
- **E0b**: same gap, previously undocumented as a gap at all — the capture script (`phase0_5_e0b_vllm_floor.py`) only captures one run; nothing in the repo computed the floor comparison between two runs. Wrote `scripts/phase0_5_e0b_analyze.py`. **Caught a bug in my own first draft before committing**: it nulled out the `cross_engine_p99_temp1_topp1` field (0.14695...) instead of computing it, which would have silently deleted a committed number. Fixed to compute it from Phase 0's own headline data; final output is byte-identical to the original `e0b_floors.json`.
- **Oracle (§7)**: the HF-fp32-vs-fp64 oracle-validation number (mean 2.7×10⁻⁶) was reproducible only by assembling code fragments across two files, not one documented command. Added to `scripts/phase1_9_stage_c_analysis.py`.

Every other analysis row (Stage C/C.1/D scripts, P0-5/P0-6 rechecks, Holm-Bonferroni, residual, importance ratios) re-run fresh this pass: byte-identical output, or differing only in a `git_commit` metadata field or bootstrap-draw-count precision (e.g. `n_boot` 1000→2000 in the E0b full-configset file, a benign improvement, not a data change).

Capture-only rows (E0a/E0b/E0c raw cells, the 2⁵ factorial matrix) explicitly **not** re-executed this pass — re-running them means redoing GPU captures, not verifying reproducibility, and would risk non-determinism for no informational gain given how extensively the committed captures have already been cross-validated this session. Stated as a scope boundary in §13, not silently skipped.

§13 preamble now states the shell every command assumes (real WSL2, venv activated — not the Windows-side default) and confirms every row is a single script invocation, per the session's own standing requirement (P2-8).

Commit: scripts `phase1_e0a_analyze.py`, `phase0_5_e0b_analyze.py`; edits to `scripts/phase1_9_stage_c_analysis.py` (HF-fp32 addition), `reports/phase1/e0a_floors.json`, `reports/phase0_5/e0b_floors_full_configset.json` (benign `n_boot` precision change only), `reports/parallax_report.md` §13, `fix_list.md`.

---

**2026-07-30 — Stage E: second upstream candidate (`batch_invariant`'s adverse effect) assessed and drafted. NOT filed.**

Prior-art check before drafting anything, per guardrails' own filing rule ("if the likely reply is 'working as intended,' don't file it"): searched vLLM's GitHub issues (none address numerical alignment with an external reference — all are hardware/feature-support bugs) and read vLLM's own blog post on bitwise-consistent train-inference RL directly, not assumed from its title. **Confirmed it's a different mechanism**: that post achieves KL=0.0 via coordinated bitwise-matched kernel-sharing between vLLM and TorchTitan specifically (analogous to this project's own "Miles" competitive-map entry), not a measurement of what plain `VLLM_BATCH_INVARIANT` does to alignment with an *independent*, non-coordinated reference. This project's finding is not duplicative.

Drafted question (not bug report), full prior-art writeup, and filing recommendation in `notes/batch_invariant_upstream_candidate.md`. **Recommendation: file once the dataset/report is public and there's a repro link to point to (P1-8, currently blocked on credentials) — not this session, no approval requested or given for actual submission.**

Commit: new file `notes/batch_invariant_upstream_candidate.md`.
