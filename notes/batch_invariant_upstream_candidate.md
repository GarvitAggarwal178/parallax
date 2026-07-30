# Second upstream candidate: `batch_invariant`'s adverse effect on trainer alignment

**Status: assessed and drafted, NOT filed. Recommendation only — needs explicit approval before submission.**

## The finding

Phase 1.9's family-wise correction (P0-4, Holm-Bonferroni across all 31 factorial effects) confirmed `VLLM_BATCH_INVARIANT`'s effect on trainer↔engine divergence is real, not a family-wise artifact: **+0.00063, 95% CI (+0.00045, +0.00079)** (`scripts/phase1_9_p0_4_holm_bonferroni.py`) — small, but statistically robust, and in the **adverse** direction: turning the flag on very slightly *increases* divergence from an independently-computed HF reference, even though it simultaneously eliminates engine self-inconsistency completely (E0c: 23.5% → 0%).

## Prior-art check, done before recommending anything (guardrails pre-flight rule: "if the likely reply is 'working as intended,' don't file it")

Searched vLLM's GitHub issues and vLLM's own blog for this specific question — does plain `VLLM_BATCH_INVARIANT` mode move logprobs closer to or further from an *independent* reference implementation (not a specially-coordinated one)?

- GitHub issues found (#40628, #27433, #32992, #42960, #27059, #29581, #25404) are all about feature support, hardware compatibility (B200/Blackwell), or specific model architectures (GDN/Mamba, VLM). None address numerical alignment with an external reference.
- vLLM's own blog, ["No More Train-Inference Mismatch: Bitwise Consistent On-Policy RL with vLLM and TorchTitan"](https://vllm.ai/blog/2025-11-10-bitwise-consistent-train-inference) (2025-11-10) — checked directly, not assumed from the title. **This is a different mechanism, not the same question.** It achieves KL=0.0 by *sharing bitwise-matched kernels directly between vLLM and TorchTitan* (auditing every kernel invocation for cross-framework bitwise equivalence) — engineering the divergence away by construction, analogous to this project's own competitive-map entry for Miles (§3, FA3/DeepGEMM-based bitwise alignment). It does not measure or discuss what plain `VLLM_BATCH_INVARIANT` alone does to alignment with an *independent*, non-coordinated reference (e.g., stock HF Transformers) — which is exactly this project's finding.

**Conclusion: not duplicative. Genuinely open, and the likely response is not an obvious "working as intended."** Nothing in vLLM's own documentation or blog predicts or explains why enabling batch-invariant mode alone, without coordinated kernel-sharing, would move output slightly further from an independent reference — the intuitive expectation (determinism should help or be neutral) is what this project's result quietly contradicts.

## Recommended framing — a question, not a bug report

> **Title:** Does `VLLM_BATCH_INVARIANT=1` measurably move logprobs away from an independent HF Transformers reference, and is that expected?
>
> **Body:** While measuring trainer↔inference logprob divergence between vLLM and HF Transformers (Qwen2.5-0.5B, teacher-forced, 200-prompt corpus, full factorial across attention backend / batch-size cap / eager-vs-CUDA-graph / batch-invariant), we found `VLLM_BATCH_INVARIANT=1` has a small but statistically robust (family-wise corrected across 31 effects, Holm–Bonferroni) *adverse* effect on divergence from HF's own output: +0.00063 mean |log r|, 95% CI (0.00045, 0.00079). It simultaneously eliminates our own separate measure of engine self-inconsistency completely (23.5% → 0% token-disagreement rate across independent same-seed runs).
>
> This is at 0.5B on Ampere, a much smaller/older setup than the bitwise-consistency work in the TorchTitan integration blog post, which addresses a different question (coordinated kernel-sharing between two specific frameworks) rather than this one (does the flag alone move you toward or away from an arbitrary independent reference).
>
> Is a small adverse shift expected from switching reduction strategies (batch-invariant kernels trading a locally-optimized path for a determinism guarantee)? Is this documented anywhere, and is it a known/accepted trade-off?
>
> Repro + full statistics: [link to dataset/report once published, §14]

## Why a question, not a bug claim

Framed as a question because it plausibly *is* expected behavior (a hypothesis stated in the report, §10: batch-invariant kernels trade a locally-optimized numerical path for a determinism guarantee, and landing marginally further from an arbitrary reference while being perfectly self-consistent wouldn't be surprising) — this project has not verified that hypothesis, only observed the effect. Maintainers engage with "is this expected, and where's it documented" far more readily than a claim framed as a defect (guardrails' own filing rule).

## Recommendation

**File it, once the dataset/report is public and there's a link to point to** (the issue is much stronger with a working repro link than with numbers alone). Do **not** file before that, and do not file this session — no approval requested or given for an actual GitHub submission this pass. Revisit at Stage E's dataset-publication step (P1-8, currently blocked on credentials) or immediately after.
