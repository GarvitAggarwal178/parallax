#!/usr/bin/env python
"""Phase 0.5, item 5: E0b -- the real within-vLLM teacher-forced floor.

Unlike Phase 0's free-running mechanism investigation (two independent
processes SAMPLING at temp=1.0/top_p=1.0, comparing which tokens got
picked -- that is E0c, a free-running self-consistency claim, and per
Guardrails Pattern 3 must never be used as a teacher-forced noise floor),
this scores IDENTICAL, ALREADY-REALIZED token sequences via
`prompt_logprobs` (teacher-forcing): the model never samples here, it
only reports its own logprob for a token sequence that's already fixed.
Two independent processes scoring the SAME frozen sequences should agree
exactly if the engine's forward pass is deterministic; any residual
delta is the real within-engine floor for a teacher-forced Δlogp metric.

Frozen corpus: the realized sequences from Phase 0's
temp1.0_topp1.0__processed_logprobs capture (data already on disk,
generation not repeated here).
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from common.repro import load_config, run_metadata, set_all_seeds, write_meta  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0.yaml")
    ap.add_argument("--sampling-config", default="temp1.0_topp1.0")
    ap.add_argument("--frozen-source", default="data/stageA_capture/temp1.0_topp1.0__processed_logprobs")
    ap.add_argument("--out-root", default="reports/phase0_5/e0b")
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--batch-invariant", action="store_true")
    args = ap.parse_args()

    config = load_config(args.config)
    set_all_seeds(config["seed"])

    src = Path(args.frozen_source)
    vllm_df = pd.read_parquet(src / "logprobs.parquet")

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=config["model"],
        gpu_memory_utilization=config["gpu_memory_utilization"],
        max_model_len=config["max_model_len"],
        dtype=config["dtype"],
        seed=config["seed"],
        logprobs_mode="processed_logprobs",
        enforce_eager=False,
    )
    sp = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        max_tokens=1,
        prompt_logprobs=1,
        seed=config["seed"],
    )

    prompt_ids = sorted(vllm_df["prompt_idx"].unique())
    tokens_prompts = []
    meta_per_prompt = []
    for pid in prompt_ids:
        group = vllm_df[vllm_df["prompt_idx"] == pid].sort_values("token_pos")
        prompt_token_ids = [int(t) for t in group.iloc[0]["prompt_token_ids"]]
        gen_token_ids = [int(t) for t in group["token_id"].tolist()]
        full_ids = prompt_token_ids + gen_token_ids
        tokens_prompts.append(TokensPrompt(prompt_token_ids=full_ids))
        meta_per_prompt.append((pid, len(prompt_token_ids), gen_token_ids))

    outputs = llm.generate(tokens_prompts, sp)

    records = []
    for (pid, prompt_len, gen_token_ids), out in zip(meta_per_prompt, outputs):
        prompt_logprobs = out.prompt_logprobs  # list, index 0 is None (no context for first token)
        for pos, tok_id in enumerate(gen_token_ids):
            seq_idx = prompt_len + pos  # index into the full sequence / prompt_logprobs
            lp_dict = prompt_logprobs[seq_idx]
            if lp_dict is None or tok_id not in lp_dict:
                continue
            records.append({
                "prompt_idx": pid,
                "token_pos": pos,
                "token_id": tok_id,
                "logprob_teacher_forced": lp_dict[tok_id].logprob,
            })

    df = pd.DataFrame(records)
    df["run_tag"] = args.run_tag
    df["batch_invariant"] = args.batch_invariant

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"e0b_{args.run_tag}.parquet")

    meta = run_metadata(config, stage="phase0.5_E0b", extra={"run_tag": args.run_tag, "batch_invariant": args.batch_invariant})
    write_meta(meta, out_dir / f"meta_{args.run_tag}.json")

    print(f"[E0b {args.run_tag}] batch_invariant={args.batch_invariant} wrote {len(df)} token rows -> {out_dir}")

    del llm
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
