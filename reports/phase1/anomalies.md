# Phase 1 anomalies log

Per `configs/gates.yaml` criterion `anomaly_logged`: each entry states whether it's a minimal-repro-ready, genuinely-new finding (not just documented behavior), per Guardrails' pre-flight filing checklist.

---

## 1. FILED — `VLLM_ATTENTION_BACKEND` env var silently ignored

**Filed:** [vllm-project/vllm#50292](https://github.com/vllm-project/vllm/issues/50292), 2026-07-29.

**Repro (<1 min for a maintainer):** set `VLLM_ATTENTION_BACKEND=TRITON_ATTN`, construct `LLM(...)`, observe the log still reports `Using AttentionBackendEnum.FLASH_ATTN backend.` with no warning. The correct mechanism is `LLM(attention_backend="TRITON_ATTN")`.

**Genuinely new, not documented behavior:** confirmed via full-package source grep (`grep -rl ATTENTION_BACKEND` across vllm 0.26.0 — zero matches for the literal env var name) before filing. Searched existing issues/PRs first; found related-but-distinct items, no exact duplicate.

**How it was found:** a suspicious *exactly zero* effect for the `attn` factor in E2's factorial (every FLASH/TRITON cell pair bit-identical to 4 decimal places) — caught before it corrupted the attribution-table conclusion, not after.

## 2. NOT FILED — E0c top_p=1.0 cliff

**Status:** defensible, not slam-dunk (per `reports/phase1_gate_report.md` criterion 4) — not filed this session.

Independent fresh vLLM processes disagree on ~24% of sampled tokens at `temperature=1.0, top_p=1.0` exactly; any top_p<1.0 (even 0.99) or `VLLM_BATCH_INVARIANT=1` eliminates it completely. Per-step hazard (~1.17%) separated from cascade-inflated aggregate (23.5%).

**Why not filed:** batch composition was confirmed **not pinned** across the original capture processes (Phase 0.5 item 7). The most likely maintainer reply is "working as intended — batch-composition dependence, use `VLLM_BATCH_INVARIANT`" (i.e. documented behavior, not novel), which fails Guardrails' own filing bar ("if the likely reply is 'working as intended, use the flag,' don't file it"). What *would* be novel — and would justify filing — is the sharp all-or-nothing character of the transition (a cliff exactly at top_p=1.0, not a gradual falloff as top_p decreases) plus the clean hazard/cascade separation, neither of which is in the existing evidence ledger. Left open pending a decision on whether that's enough to file as a documentation/characterization issue rather than a bug.
