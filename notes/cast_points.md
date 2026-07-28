# Cast-point audit (Phase 0.5, item 1)

**Question:** where does log-softmax happen in each backend, and in what dtype? This is the leading candidate explanation (Guardrails Pattern 2) for the 0.0297 calibration-gap anomaly at `temp=1.0, top_p=1.0`.

**Method:** direct source read of both backends actually used in this repo. No runs, no inference from behavior — line references below.

## HF backend (`scripts/02_recompute_hf.py`)

- Model loaded with `dtype=torch.bfloat16` (line 53) — the entire forward pass, including the final lm_head projection, executes in bf16.
- `logits = model(input_ids=input_ids).logits[0]` (line 65) — raw logits tensor, bf16.
- `step_logits = logits[prompt_len + pos - 1].float()` (line 70) — **explicit upcast to fp32 before any softmax math.**
- `torch.log_softmax(step_logits, dim=-1)[tok_id]` (line 71) — log-softmax computed in fp32.

**Cast point: bf16 raw logits → fp32 upcast → fp32 log_softmax.**

## vLLM backend (installed package, `vllm/v1/worker/gpu/sample/logprob.py`)

Traced the actual code path used when `logprobs=1` is requested (as this repo's capture script does) — routes through `compute_topk_scores` → `compute_token_logprobs` → the Triton kernel `_topk_log_softmax_kernel`.

```python
# vllm/v1/worker/gpu/sample/logprob.py, _topk_log_softmax_kernel:
max_val = max_val.to(tl.float32)  # type: ignore
...
logits = logits.to(tl.float32)   # NOTE(woosuk): Make sure that logits
                                  # and all following operations use FP32.
e = tl.exp(logits - max_val)
...
lse = tl.log(se)
...
logits = logits.to(tl.float32)
o = logits - max_val - lse       # the reported logprob
```

`compute_token_logprobs` also allocates its output as `dtype=torch.float32` explicitly (`logits.new_empty(..., dtype=torch.float32)`).

**Cast point: bf16 raw logits (from the bf16 model forward pass) → fp32 upcast inside the Triton kernel, with an explicit maintainer comment demanding it → fp32 logsumexp/log-softmax arithmetic.**

## Finding

**No cast-point asymmetry between backends.** Both explicitly upcast to fp32 before the log-softmax/logsumexp normalization arithmetic, applied on top of logits that both originate from a bf16 forward pass. Structurally identical: bf16 matmuls (including the final lm_head projection) → bf16-precision raw logit values → fp32-upcast normalization math → fp32 logprob output.

**This refutes, not confirms, Pattern 2's leading hypothesis as originally stated** ("log-softmax computed in bf16 on one side, fp32 on the other" — blueprint §2, "The 0.0297 problem," branch 1). Both sides already do fp32 log-softmax. A pipeline bug of exactly this shape does not exist at this specific step in either backend as currently implemented.

## Resolution of the 0.0297 anomaly (Phase 0.5, updated after items 2, 5, 7)

Blueprint §2 gave three branches. Each is now resolved by direct evidence, not speculation:

**Branch 1 (cast-point asymmetry) — REFUTED.** See above: both backends compute log-softmax in fp32 from raw logits. No asymmetry exists at this step.

**Branch 3 (the comparison is cross-engine, not within-engine, so the check carries no information) — REFUTED, more precisely.** Checked directly whether 0.0297 is contaminated by mixing matched-token-identity rows with mismatched-identity rows (a genuine category error would look like this): recomputed the raw-vs-processed gap two ways on `temp1.0_topp1.0`. Restricted to token-identity-matched positions only (n=7249): **0.02971** — exactly the number Phase 0 reported (its downstream inner-join with HF data already implicitly filtered to this subset, so the reported number was never contaminated). Including mismatched-identity positions (n=2290, where raw and processed sampled *different* tokens entirely) inflates the naive gap to 0.5066 — a real category error, but not the one that produced 0.0297. **0.0297 is a clean within-vLLM, matched-token-identity quantity**, not a cross-engine number and not a mixed-quantity artifact.

**Branch 2 (within-vLLM run-to-run noise, larger than the cross-engine delta) — CONFIRMED, with the precise mechanism identified.** 0.0297 was computed from two **independent, free-running (sampling) vLLM processes** (`raw_logprobs` mode vs `processed_logprobs` mode, each generating its own 200 completions). Item 5's E0b run tested the equivalent quantity under **teacher-forced** scoring (identical, pre-fixed sequences, no sampling) across independent processes: the result is **exactly 0.0** (bitwise identical, both with and without `VLLM_BATCH_INVARIANT`). This pins the source precisely: it is not generic kernel/reduction-order nondeterminism in a single forward pass (that would show up in E0b too, and it doesn't, at all) — it is specific to **free-running generation's autoregressive batch-composition dynamics**, where per-step batch membership depends on which of the 200 concurrently-submitted requests are still active, and that schedule is not pinned across independent processes (item 7). This is consistent with, and sharpens, item 7's finding: batch composition was not pinned in the original captures, so both the 24% token-identity mismatch (Phase 0) and the 0.0297 value-level noise (this anomaly) are the same underlying phenomenon — **documented batch-composition dependence** (blueprint §2 evidence ledger), not a novel nondeterminism.

0.0297 **is** larger than the 0.0231 cross-engine delta at that config, exactly as branch 2 warned — but only when a free-running-derived quantity is (incorrectly) used as the floor. This is precisely the trap Guardrails Pattern 3 names: free-running results (E0c) must never be used as a teacher-forced floor. The teacher-forced E0b floor (item 5) is 0.0, and that is the number that actually governs gate criterion (c) — the cross-engine signal clears it by an unbounded margin. See the Phase 0.5 gate report for the full criterion-by-criterion resolution.

**Consequence for gate criterion (d):** items 1 and 2 (cast-point audit clean, HF rig bitwise-deterministic) directly demonstrate harness self-noise is ~0%, well under the 10% threshold. The 0.0297 anomaly is real but is not harness self-noise — it is genuine engine-level, free-running-mode batch-composition dependence, external to the measurement pipeline. (d) passes on the strength of items 1+2; nothing in the pipeline needed fixing.
