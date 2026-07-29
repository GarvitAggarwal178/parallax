#!/usr/bin/env python
"""Phase 1.5: teacher-forced E2, 5-factor design (configs/gates.yaml
"design"). Extends Phase 0.5's E0b prompt_logprobs pattern (teacher-forced
scoring, no sampling) to the full 2^5 factorial: the original 4 engine
knobs plus lm_head_precision. Scores Phase 0's frozen realized corpus --
no new generation, which is what removes the token-rarity confound that
diluted Phase 1's free-running factorial.

One invocation = one cell.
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
    ap.add_argument("--sampling-config", default="temp0.7_topp0.9")
    ap.add_argument("--frozen-source", default="data/stageA_capture/temp0.7_topp0.9__processed_logprobs")
    ap.add_argument("--out-root", default="reports/phase1_5/e2tf")
    ap.add_argument("--cell-name", required=True)
    ap.add_argument("--max-num-seqs", type=int, default=1)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--attention-backend", default="FLASH_ATTN")
    ap.add_argument("--head-dtype", default="model", choices=["model", "float32"])
    args = ap.parse_args()

    config = load_config(args.config)
    set_all_seeds(config["seed"])

    src = Path(args.frozen_source)
    vllm_df = pd.read_parquet(src / "logprobs.parquet")

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm_kwargs = dict(
        model=config["model"],
        gpu_memory_utilization=config["gpu_memory_utilization"],
        max_model_len=config["max_model_len"],
        dtype=config["dtype"],
        seed=config["seed"],
        logprobs_mode="processed_logprobs",
        enforce_eager=args.enforce_eager,
        max_num_seqs=args.max_num_seqs,
        attention_backend=args.attention_backend,
    )
    if args.head_dtype == "float32":
        llm_kwargs["hf_overrides"] = {"head_dtype": "float32"}
    llm = LLM(**llm_kwargs)

    sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=1, prompt_logprobs=1, seed=config["seed"])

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
        prompt_logprobs = out.prompt_logprobs
        for pos, tok_id in enumerate(gen_token_ids):
            seq_idx = prompt_len + pos
            lp_dict = prompt_logprobs[seq_idx]
            if lp_dict is None or tok_id not in lp_dict:
                continue
            records.append({"prompt_idx": pid, "token_pos": pos, "token_id": tok_id, "logprob": lp_dict[tok_id].logprob})

    df = pd.DataFrame(records)
    df["cell_name"] = args.cell_name

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"e2tf_{args.cell_name}.parquet")

    meta = run_metadata(
        config,
        stage="phase1_5_E2_teacher_forced",
        extra={
            "cell_name": args.cell_name,
            "max_num_seqs": args.max_num_seqs,
            "enforce_eager": args.enforce_eager,
            "attention_backend": args.attention_backend,
            "head_dtype": args.head_dtype,
        },
    )
    write_meta(meta, out_dir / f"meta_e2tf_{args.cell_name}.json")

    print(f"[E2tf {args.cell_name}] wrote {len(df)} token rows -> {out_dir}")

    del llm
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
