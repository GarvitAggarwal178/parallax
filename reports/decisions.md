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
