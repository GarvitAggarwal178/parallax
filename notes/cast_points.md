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

**This does not resolve the 0.0297 anomaly — it eliminates one candidate and redirects attention to blueprint's branch 2** ("within-vLLM run-to-run noise... larger than the 0.023 cross-engine delta"). Phase 0's own follow-up investigation (recorded in README.md, "Major finding") already found vLLM has real, seed-uncontrolled run-to-run numerical nondeterminism at `temp=1.0, top_p=1.0` (24% token disagreement, eliminated to 0% under `VLLM_BATCH_INVARIANT=1`). The 0.0297 calibration gap was computed by comparing logprob *values* reported by two **separate vLLM processes** (one `logprobs_mode="raw_logprobs"`, one `logprobs_mode="processed_logprobs"`) for tokens where the *sampled token id happened to match* — but matching token identity does not imply matching logit values under the same reduction-order nondeterminism that causes the 24% token-identity mismatches. This is tested directly in item 2 below and in the E0b run (item 5), which reuses the already-captured `VLLM_BATCH_INVARIANT` on/off pair.
