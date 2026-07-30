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
