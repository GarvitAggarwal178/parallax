> **SUPERSEDED 2026-07-30.** This is the pre-v2 original blueprint, kept for provenance only. The live, authoritative blueprint is `architecture.md` at the repo root ("Authoritative Blueprint v3"). Do not read this file for current scope, gates, or status — it predates Phase 0 and still lists the GPU as 4GB (actual: 6GB).

# Training↔Inference Divergence Conformance Harness — Project Blueprint

**Status:** FINAL. This is the last planning document. The next artifact produced for this project is code.
**Working name:** Parallax (same weights viewed through two engines; the apparent displacement is the measurement). Rename if you want — spend zero minutes on it.
**Hardware:** RTX 3050 4GB (Ampere, sm_86), single GPU, zero cloud spend.
**Target duration:** ~9 weeks of evenings/weekends alongside GovernAI + coursework.

---

## 1. The claim (memorize this — it is the cold email, the README first line, and the interview answer)

> A harness that tells you whether your training-inference mismatch actually *matters*: it measures trainer↔rollout logprob divergence with defensible statistics, localizes its sources by controlled ablation, and places the result on a measured dose-response curve from divergence magnitude to gradient corruption — reproducible on a single consumer GPU.

What it is NOT (never claim these): the first mismatch measurement tool, a fix for the mismatch, a training framework, a paper.

---

## 2. Evidence ledger — what is verified vs. what you must still verify

### Verified (dated, sourced — safe to state publicly)
- The phenomenon is real and central: divergent kernels/numerics/parallelism make rollout policy ≠ training policy even with identical weights, turning on-policy RL silently off-policy (arXiv 2605.14220, May 2026; sail-sg FP16 paper; ServiceNow vLLM V0→V1 migration post).
- Divergence accumulates autoregressively with sequence position (BF16 rounding accumulation — sail-sg FP16 result).
- vLLM logprobs are batch-composition-dependent; π_rollout is not even a fixed distribution under load. Batch-invariant modes exist in vLLM (`VLLM_BATCH_INVARIANT`) and SGLang, at ~1.6–2.1× reported latency cost (Thinking Machines batch-invariant-ops; vLLM docs/FAQ).
- Point diagnostic tools exist: `rollout-diff` (verl discussion #5984, Apr 2026 — per-token deltas, ad-hoc 0.01 threshold), NeMo-RL `gen_kl_error` (K3 KL estimator + case study).
- TIS is the DEFAULT in TRL's GRPOTrainer (`vllm_importance_sampling_correction=True`); TIS/MIS variants are config strings. Miles ships bitwise-exact "Truly On Policy" (SGLang↔FSDP/Megatron) plus TIS/MIS.
- The raw-vs-processed logprobs temperature trap is documented and fixed (TRL issue #4159; `logprobs_mode="processed_logprobs"`).

### Unverified assumptions — each has a check and a deadline
| # | Assumption | Check | When |
|---|---|---|---|
| A1 | rollout-diff and NeMo gen_kl_error do NOT do clustered statistics, position-resolved analysis, or cross-engine matrices | Read their actual code, not announcements (2 hrs) | Week 1, day 1 |
| A2 | No published token-level dose-response study (divergence magnitude → gradient corruption) exists | 1-hr targeted search + check citations of 2605.14220 | Before starting Phase 2 |
| A3 | LoRA adapter-serving vs merged-weights divergence is uncharacterized | 30-min search when you reach that work item | Phase 1, week 4 |
| A4 | Divergence at 0.5B is large enough to characterize cleanly (not lost in noise floor) | The week-1 repro answers this empirically | Week 1 |
| A5 | vLLM + Qwen-0.5B-class runs acceptably on 4GB (gpu_memory_utilization tuning, small max_model_len) | Environment setup day | Week 1, day 1–2 |

If A1 fails (they already do rigorous stats/matrices) → differentiation shrinks; report back before continuing.
If A4 fails → project dies cheaply. That is a success of process, not a failure.

---

## 3. Competitive map (know this cold — first question any reviewer asks)

| Artifact | What it does | What it doesn't do |
|---|---|---|
| rollout-diff (verl #5984) | Per-token logprob deltas, verl↔vLLM, severity thresholds | Thresholds are vibes (author asks if 0.01 "makes sense"); no CIs, no localization, no cross-engine, framework-tied |
| NeMo-RL gen_kl_error | Aggregate K3 KL monitoring in-framework | One number; no attribution, no statistics, NeMo-only |
| Miles "Truly On Policy" | Bitwise SGLang↔FSDP alignment; TIS/MIS | A fix, not a measurement methodology; SGLang-internal; FA3/DeepGEMM = Hopper-only |
| sail-sg Precision-RL | FP16-everywhere as mitigation + method comparison | A finding + fix; not a reusable measurement harness |
| TRL TIS/MIS flags | Default correction in GRPOTrainer | Correction without measurement — no one knows if their divergence needed correcting |
| Batch-invariant modes (vLLM/SGLang) | Engine self-consistency | Determinism ≠ trainer-alignment; nobody verifies these third-party (your Phase 2 item) |

**Your position:** the rigorous, engine-agnostic middle layer none of them are — measurement methodology + attribution + actionable thresholds. "The definitive measurement, not the first."

---

## 4. Scope statement (publish verbatim in README — the honesty IS the signal)

Dense models ≤1B params, single consumer GPU (Ampere-class), vLLM + SGLang vs HF transformers reference, pre-FA3 stacks. **Out of measurement reach:** MoE routing mismatch (R3 territory), multi-GPU parallelism effects, Hopper-only kernel paths, production-scale batch dynamics. The taxonomy and methodology generalize; the measurements stop at the stated boundary. This boundary happens to cover exactly what every consumer-GPU and small-lab RL user runs.

---

## 5. Divergence taxonomy (the analytical spine — every measurement maps to one class)

1. **Semantic/API mismatch** — raw vs processed logprobs, temperature scaling application point, chat-template/tokenization/detokenization differences, prompt-logprobs vs generation-logprobs semantics per engine.
2. **Numerical/kernel** — bf16 vs fp16 vs fp32, attention backend choice, reduction order, eager vs CUDA-graph paths.
3. **Sampling-transform** — where temp/top-p/top-k truncation is applied and whether trainer-side replicates it.
4. **Batch-composition dependence** — same request, different batch → different logprobs; behavior policy is load-dependent.
5. **Adapter-serving** — LoRA-path kernels vs merged-weight serving (your candidate novel class, gated on A3).
6. **Staleness/weight-sync** — acknowledged in taxonomy, explicitly NOT measured (requires live async infra you don't have).

---

## 6. Architecture (sequential by necessity — 4GB forces it, offline design makes it a feature)

```
Stage A: CAPTURE      vLLM / SGLang → generate on N prompts, dump per-token:
                      token ids, rollout logprobs (raw AND processed), sampling
                      config, engine version, seed, batch context → Parquet
Stage B: RECOMPUTE    HF transformers forward on the SAME sequences:
                      bf16, fp16, fp32 (GPU) + fp64 oracle (CPU) → Parquet
Stage C: ANALYSIS     per-token δ, K3 KL, per-position curves, prompt-clustered
                      bootstrap CIs, importance ratios, truncation rates, ESS
Stage D: ABLATION     seeded config-matrix orchestrator (the experiment runner —
                      load-bearing, not polish; a matrix is hundreds of runs)
Stage E: REPORT       plots + CSV + one regeneration script per figure
                      ("every graph has a seed and a config")
```

Rules baked into the architecture:
- Engines are **sealed black boxes**. Localization = controlled config diffs + fp64 oracle arbitration. Never hooks.
- fp64 CPU oracle arbitrates blame: measure each side's distance from truth, not just the gap between them. Only feasible because the model is small — the hardware constraint is the method.
- One process on the GPU at a time. Dump to disk, swap. No colocate.
- Every run: seed + config hash in the output. Non-reproducible run = discarded run.

**Environment:** Linux or WSL2 (vLLM does not run on native Windows — resolve day 1, not week 3). Models: Qwen2.5-0.5B / Qwen3-0.6B primary; SmolLM-135M fallback if memory forces it. vLLM: `gpu_memory_utilization≈0.7`, short `max_model_len`, eager vs CUDA-graph kept as an ABLATION AXIS (both change numerics — that's data, not an inconvenience).

---

## 7. Phase plan with hard gates

### Phase 0 — Week 1 (kill-switch week)
1. **Day 1 (2 hrs, timeboxed):** read rollout-diff source + NeMo gen_kl_error case study. Resolve A1. If still "verifying the landscape" on Wednesday → stop reading, start building; the repro kills or confirms harder than any search.
2. Environment: WSL2/Linux + vLLM + 0.5B model running. Resolve A5.
3. **The repro:** same weights, 200 prompts; sample from vLLM, recompute logprobs in HF; per-token deltas + KL across 3 temperature/top-p settings. Deliberately hit the processed_logprobs trap **as calibration** — if your harness doesn't detect a documented bug, your harness is wrong. Claim zero novelty for it.
4. **Gate:** divergence is measurable, structured, above noise floor (A4). Yes → Phase 1. No → project dead, report back, metastability project promotes.

### Phase 1 — Weeks 2–5 (the baseline matrix: the trustworthy instrument)
- Full matrix: {vLLM, SGLang} × {bf16, fp16} × {≥3 sampling configs} × {batch sizes incl. size-1} × {eager, CUDA-graph}. HF fp32 + fp64 oracle references.
- Statistics: prompt-clustered bootstrap CIs (NEVER token-level — tokens are autocorrelated within sequences and clustered within prompts; token-level CIs are fiction). Per-position divergence curves mandatory. Batch-composition variance measured, not just point estimates.
- Ablation attribution: which config axis moves divergence how much; validate method against the known FP16-reduces-divergence result (a built-in sanity check for your instrument).
- fp64 blame assignment: "engine X's bf16 path is Nx further from oracle than HF's at position P."
- LoRA-serving characterization (gate on A3 check first).
- **Gate:** matrix complete, every figure regenerates from seed+config, ≥1 upstream-issue-worthy anomaly logged (even if not yet filed).

### Phase 2 — Weeks 6–9 (the ceiling-raisers — ONLY after Phase 1 gate passes)
1. **Dose-response curve (centerpiece, built LAST):** inject calibrated synthetic divergence into logged rollout logprobs; compute policy gradient on the same logged batch with trainer vs perturbed logprobs (LoRA → gradients fit in 4GB trivially); measure gradient cosine similarity + norm ratio vs injection magnitude, ESS as intermediate variable. Place real engine pairs on the curve. Resolve A2 immediately before starting. This converts "KL=0.02" into "your 256-batch is effectively ~71 samples, below/above where TIS matters" — the conformance criterion nobody else has.
2. **Version-regression tracking:** identical matrix across 3–4 vLLM releases (pip install is the only cost). Undocumented regression/improvement = finding + upstream issue + the harness's reason to exist in CI.
3. **Determinism-mode verification:** (a) does batch-invariant mode deliver invariance on consumer Ampere, at what real latency cost; (b) the conflation test — does engine determinism reduce *trainer-engine* divergence or only engine self-variance? Determinism can mean consistently-wrong. Either outcome is content.
4. **Offline counterfactual analysis:** on logged data, compute importance-ratio distributions, truncation rates, ESS under TIS/MIS/none. NO live collapse demo as a claim.
5. **One small live GRPO run:** existence proof that the harness plugs into a real TRL loop. Carries no scientific claim. Timeboxed to one weekend.
6. **Dataset publication:** full per-token logprob dumps (prompts, tokens, both sides, configs, seeds) as an HF dataset. Anyone can redo your statistics without a GPU.

### Phase 3 — explicitly deferred, do not touch
Sandboxed rollout determinism / gVisor execution substrate (the Cleanroom inheritance). Exists only as one paragraph in the README's future-work section until Phases 0–2 ship.

---

## 8. Done-and-defensible checklist

- [ ] Divergence matrix: ≥2 engines × ≥2 precisions × ≥3 sampling configs × batch variation, prompt-clustered CIs, per-position curves
- [ ] Ablation-based source attribution + fp64 oracle blame assignment
- [ ] Dose-response curve: injection magnitude → gradient cosine/ESS, real engine pairs placed on it
- [ ] Version-regression table across ≥3 vLLM releases
- [ ] Determinism-mode verification (invariance + the determinism≠alignment test)
- [ ] Offline counterfactual: IS ratios, truncation rates, ESS under TIS/MIS/none
- [ ] LoRA-serving divergence characterization (or documented negative result)
- [ ] ≥1 upstream issue/PR grounded in a harness finding, with minimal repro
- [ ] HF dataset published; every figure regenerable from seed+config by a stranger
- [ ] README: claim, competitive map, scope statement, taxonomy, non-goals with one-sentence justifications

---

## 9. THE NOT-TO-DO LIST (every warning issued, consolidated — read before every phase)

**Claims that will get you killed by the first knowledgeable reader:**
1. Never claim "first tool to measure the mismatch" — rollout-diff and NeMo gen_kl_error exist; position against them explicitly or die by hyperlink.
2. Never present the processed_logprobs temperature trap as a finding — TRL #4159 documented and fixed it. It is calibration only.
3. Never present "GRPO with/without TIS" as a result — it is a default config flag in TRL. Offline counterfactual analysis replaced it.
4. Never make training-collapse reproduction a headline claim — collapse demos in the literature run at scales your card cannot reach; your success must not depend on it.

**Engineering traps:**
5. No per-layer activation hooks into vLLM/SGLang — observer effect: instrumentation forces eager mode / changes kernel selection, perturbing the numerics you're measuring. Black-box ablation + fp64 oracle replaced this. If you catch yourself monkey-patching a model runner, stop.
6. No token-level bootstrap — clustered-at-prompt or nothing.
7. No colocate mode on 4GB — sequential dump-and-swap only.
8. No trusting announcements over code reads — this plan's original existence-check failed exactly this way. Read source.

**Scope creep (the over-investment pattern — your named failure mode):**
9. No third or fourth inference engine — two engines + HF reference spans the claim. A third is collecting.
10. No implementing your own TIS/MIS/GSPO variants — the frameworks won; you measure, they fix.
11. No MoE / R3 / multi-GPU anything — outside hardware reach, stated in scope, stays there.
12. No live leaderboard website — maintenance liability in a demo costume. README table across versions captures the value.
13. No plugin system, no "framework," no config DSL — the moment a plugin interface appears, senior signal has reverted to junior signal. It is a harness and a report.
14. No workshop paper from this project — Ledger owns your workshop slot. This project's written outputs are an engineering report + upstream issues. Splitting dilutes both.
15. No diurnal/realistic traffic simulation, no observability stack beyond what analysis needs — evidence, not surface.

**Process traps:**
16. No building Phase 2 before Phase 1's gate — the dose-response study is meaningless until the baseline instrument is trustworthy. Designing phase 3 while phase 1 is unbuilt is the planning-relapse in a lab coat.
17. No planning documents after this one — the existence-check timebox rule applies to everything: research phases are 2 hours, not weeks.
18. If a week produces no committed code or logged data, the week failed regardless of what was read.

---

## 10. Cold-defense syllabus (interviewers and issue-thread skeptics will probe exactly these)

- Importance sampling from first principles; why truncation trades bias for variance; TIS vs MIS vs sequence-level variants and when each is wrong.
- PPO and GRPO objective mechanics; the three-policy distinction (π_θ current / π_old^train / π_old^rollout) and why clipping cannot fix infrastructure-level off-policyness.
- Exact logprob semantics per engine: raw vs processed, where temperature/top-p apply, prompt vs generation logprobs, what the API actually returns per version.
- fp16/bf16 mechanics: mantissa widths, why bf16 error accumulates autoregressively, where kernel nondeterminism comes from (reduction order, split-K, batch-size-dependent scheduling — and why forward passes ARE deterministic at fixed shape).
- Batch invariance: what the Thinking Machines kernels actually change, why determinism ≠ trainer-alignment.
- ESS: derivation from importance weights, why it's the right practitioner-facing summary.
- K3 KL estimator: why it's used, its bias/variance properties vs naive estimators.

Learning-sequence tie-in: this project IS the application layer for Karpathy build-nanogpt (logprob computation by hand) and RLHF-book policy-gradients/GRPO. Do those modules as-needed against real blockers, not as a prerequisite gate.

---

## 11. Conversion strategy (the point of the whole thing)

- Every anomaly → minimal repro → upstream issue on vLLM/SGLang/TRL/verl within days of finding it. The harness's credibility compounds through issues, not stars.
- Cold-email hook (final form): *"I built a harness that tells you whether your training-inference mismatch actually matters — measured dose-response from divergence magnitude to gradient corruption, engine-version regression tracking, and independent verification of vLLM's batch-invariant mode, all reproducible on a single consumer GPU. It found [specific finding]."* The bracketed finding is mandatory; without it, don't send.
- Audiences in order: prime-rl/verifiers, TRL maintainers, vLLM/SGLang RL users, the 2605.14220 authors (a "we built the measurement layer your paper implies" email is legitimate once the matrix exists).
- Timing: Phase 1 results are shareable standalone (engineering note + dataset). Don't hold everything for the finished suite — the version-regression finding, if one exists, is a standalone post.

---

## 12. Risk register (one line each)

| Risk | Likelihood | Response |
|---|---|---|
| A4 fails — divergence at 0.5B below clean characterization | Low-med | Week-1 gate; project dies cheap; metastability project promotes |
| Someone ships a rigorous general harness mid-build | Med | Field is hot; mitigate by shipping Phase 1 publicly early; if it happens, pivot remaining effort to verification-of-their-tool + upstream issues |
| Bitwise-alignment modes become default everywhere, shrinking the problem | Low (1.6–2.1× latency cost blocks default-on) | Your determinism-verification item covers this world too — the harness verifies the fix |
| WSL2/driver friction eats week 1 | Med | It's day-1 work precisely so failure surfaces at minimum cost |
| SGLang won't fit 4GB acceptably | Med | Matrix degrades to vLLM-versions × configs × HF; claim adjusts from "cross-engine" to "cross-version/config" — weaker but alive |
| Over-investment relapse | High (pattern) | Sections 9.9–9.15; if in doubt, the deliverable is a report and a dataset, not a system |
