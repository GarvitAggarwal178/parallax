"""Temperature + top-p logit processing, mirroring the standard nucleus-sampling
algorithm (same approach as HF's TopPLogitsWarper / vLLM's sampler). Used in
Stage B to compute HF "processed" logprobs comparable to vLLM's
logprobs_mode="processed_logprobs" output. Standard method, no novelty claim.
"""
from __future__ import annotations

import torch


def apply_temperature_top_p(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Returns logits with temperature scaling and top-p (nucleus) masking
    applied (out-of-nucleus entries set to -inf). log_softmax of the result
    gives the "processed" logprobs actually sampled from."""
    if temperature != 1.0:
        logits = logits / temperature

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        # Exclude a token once the cumulative probability *before* it already
        # reached top_p (min_tokens_to_keep=1: the top token is never masked).
        sorted_mask = (cum_probs - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(-1, sorted_idx, sorted_logits)

    return logits
