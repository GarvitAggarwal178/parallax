# LoRA adapter-serving prior-art search (Phase 1, item 6)

**Time budget:** ~30 min per blueprint §7. **Decision: search complete, new characterization NOT built this session — flagged as open, not dropped and not fabricated as done.**

## What was found

[vllm-project/vllm#10798](https://github.com/vllm-project/vllm/issues/10798) — "[Bug]: LoRa adapter responses not matching peft/transformers response." Closed, 8 comments. Reports that a vLLM-served LoRA adapter produces qualitatively wrong outputs (doesn't reflect the fine-tune at all) compared to the same adapter applied via HF `peft`.

## Why this does not count as "existing characterization" (blueprint's drop condition)

The issue is a **qualitative content bug report** — the adapter's output looks like the base model didn't apply the adapter at all (wrong domain knowledge, wrong facts), not a **quantitative logprob-divergence characterization** in the sense this project measures (per-token deltas, importance ratios, statistics). It's evidence the space is under-characterized, not evidence the characterization already exists. Per blueprint's own branching ("if that search turns up existing characterization, report it and drop this item") — it does not, so the item remains technically open.

## Why it's not being built this session anyway

- Building this properly (load a real LoRA adapter in both vLLM and HF, run the same teacher-forced pipeline used throughout this project, get real statistics) is a genuinely new sub-experiment, not a config tweak on existing scripts.
- LoRA characterization is **not** one of the four explicit Phase 1 gate criteria in blueprint §7 (matrix complete / figures regenerate / floors published / anomaly logged) — it's listed separately in §8's "done-and-defensible checklist," a broader Phase-1-adjacent deliverable, not a gate blocker.
- This session has already covered E0a/E0b/E0c/E1/E2 in full with real rigor (including finding and fixing a genuine bug in the E2 design). Adding a full new LoRA experimental thread now risks exactly the over-investment pattern Guardrails names as this project's highest-likelihood failure mode.

**Status: open, not blocking the Phase 1 gate.** A future session should either build the characterization properly or make the same 30-min-search-then-drop call fresh (prior art may have changed).
