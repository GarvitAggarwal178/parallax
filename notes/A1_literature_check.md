# A1 resolution — literature/code check (Phase 0, Day 1)

**Timebox:** 2 hours allotted. Actual time spent: ~25 minutes (source was reachable and short; stopped once the question was answered rather than continuing to read for its own sake).

**Question:** Do rollout-diff (verl discussion #5984) or NeMo-RL's `gen_kl_error` already do (a) clustered statistics, (b) position-resolved analysis, or (c) cross-engine comparison matrices?

## rollout-diff (verl discussion #5984)

Important correction to the blueprint's framing: this is **not** an official verl feature. It's a third-party CLI tool called `inferscope`, posted by an external user (`rylinjames`) to verl's "Ideas / Show and tell" discussion category on 2026-04-13. Repo: `github.com/rylinjames/easyinference`, module: `products/inferscope/src/inferscope/benchmarks/rollout_diff.py`.

Read the actual source (not the discussion post):

- **(a) Clustered statistics:** Absent. Only `statistics.mean(all_deltas)` and a manual `_percentile()` helper. No bootstrap, no resampling, no grouping by prompt.
- **(b) Position-resolved analysis:** Partial. `_bucket_position()` buckets token index into coarse ranges (`0-9`, `10-49`, ... `500+`) and `position_histogram` counts how many *already-flagged top divergences* fall in each bucket. This is a histogram of outliers, not a per-position mean/CI/curve over all tokens. No per-position statistics are computed.
- **(c) Cross-engine matrices:** Absent. `diff_request()` and `diff_rollouts()` are hard-coded to exactly two logs (training vs. serving), matched by request ID. No support for 3+ engines/configs in one comparison.

The discussion post itself confirms the author doesn't consider the thresholds rigorous — they explicitly ask "would love feedback on whether the severity thresholds make sense," using a flat 0.01 abs-delta cutoff with 5x/20x multiples for severity tiers. No statistical justification given.

## NeMo-RL `gen_kl_error`

Source: `nemo_rl/algorithms/loss/loss_functions.py` (current path on `main`; note the file moved from a flat `loss_functions.py` into a `loss/` subpackage since the blueprint was written — path drift is real, don't trust cached paths).

```python
gen_kl_error = calculate_kl(
    logprobs=generation_logprobs,
    logprobs_reference=prev_logprobs,
    kl_type=self.reference_policy_kl_type,   # default "k3"
    ...
)
gen_kl_error = masked_mean(gen_kl_error, mask, global_normalization_factor=global_valid_toks).item()
```

- **(a) Clustered statistics:** Absent.
- **(b) Position-resolved analysis:** Absent. `masked_mean(...).item()` collapses to a single scalar per microbatch, logged as one training metric per step.
- **(c) Cross-engine matrices:** Absent, and not applicable to its design — it's an in-training-loop diagnostic comparing generation-time logprobs to train-time logprobs *within one run*, not a standalone cross-engine measurement tool. It has no concept of "engine" as an axis at all.

## Verdict on A1

**A1 holds.** Neither tool does clustered statistics, real position-resolved analysis (as opposed to a coarse outlier histogram), or cross-engine comparison matrices. Both are single-number-or-histogram point diagnostics embedded in a specific framework. This matches blueprint §3's competitive-map claims and does not shrink Parallax's differentiation — proceeding to Phase 0 steps 2–4 as planned.
