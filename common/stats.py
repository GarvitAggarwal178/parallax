"""Prompt-clustered bootstrap CI. Section 9 rule #6: "No token-level
bootstrap -- clustered-at-prompt or nothing." Tokens within a prompt are
autocorrelated (one bad forward pass affects every downstream token via KV
cache), so the resampling unit is the prompt, not the token.
"""
from __future__ import annotations

import numpy as np


def prompt_clustered_bootstrap_mean(
    values: np.ndarray,
    prompt_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap CI for the mean of `values`, resampling whole prompts
    (with replacement) rather than individual tokens."""
    rng = np.random.default_rng(seed)
    unique_prompts = np.unique(prompt_ids)
    n_prompts = len(unique_prompts)

    # Precompute per-prompt (sum, count) so each bootstrap resample is O(n_prompts).
    sums = {}
    counts = {}
    for pid in unique_prompts:
        mask = prompt_ids == pid
        sums[pid] = values[mask].sum()
        counts[pid] = mask.sum()

    sum_arr = np.array([sums[p] for p in unique_prompts])
    count_arr = np.array([counts[p] for p in unique_prompts])

    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_prompts, size=n_prompts)
        boot_means[b] = sum_arr[idx].sum() / count_arr[idx].sum()

    point_estimate = values.mean()
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean": float(point_estimate),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_tokens": int(len(values)),
        "n_prompts": int(n_prompts),
        "n_boot": n_boot,
    }
