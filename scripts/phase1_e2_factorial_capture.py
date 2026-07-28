#!/usr/bin/env python
"""Phase 1, E2: factorial attribution capture. One invocation = one cell of
the design in configs/gates.yaml (E2_design): full 2^4 on
{attention_backend, max_num_seqs, enforce_eager, batch_invariant} at
dtype=bf16 (16 cells), plus 2 dtype-anchor cells (fp16, fp32) at the
reference level of the other 4 factors. All cells scored at ONE sampling
config (temp0.7/top_p0.9) via teacher-forced generation matching Phase 0's
capture design (same prompts, same seed) -- NOT reusing Phase 0's frozen
sequences, because changing engine-side factors (dtype, attention backend)
changes what gets sampled; each cell generates its own sequences and is
compared against a matching HF reference on ITS OWN realized tokens.
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from common.repro import load_config, run_metadata, set_all_seeds, write_meta  # noqa: E402


def build_prompts(config: dict, tokenizer) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(config["prompt_dataset"], split=config["prompt_dataset_split"])
    ds = ds.select(range(config["num_prompts"]))
    prompts = []
    for i, row in enumerate(ds):
        instruction = row["instruction"]
        if row.get("input"):
            instruction = f"{instruction}\n\n{row['input']}"
        messages = [{"role": "user", "content": instruction}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append({"prompt_idx": i, "chat_prompt_text": text})
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0.yaml")
    ap.add_argument("--sampling-config", default="temp0.7_topp0.9")
    ap.add_argument("--cell-name", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-num-seqs", type=int, default=1)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--attention-backend", default=None, help="e.g. FLASH_ATTN, TRITON_ATTN (LLM() kwarg, NOT an env var -- VLLM_ATTENTION_BACKEND does not exist in this vLLM version)")
    ap.add_argument("--out-root", default="reports/phase1/e2")
    args = ap.parse_args()

    config = load_config(args.config)
    sc = next(s for s in config["sampling_configs"] if s["name"] == args.sampling_config)
    set_all_seeds(config["seed"])

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    prompts = build_prompts(config, tokenizer)

    from vllm import LLM, SamplingParams

    llm_kwargs = dict(
        model=config["model"],
        gpu_memory_utilization=config["gpu_memory_utilization"],
        max_model_len=config["max_model_len"],
        dtype=args.dtype,
        seed=config["seed"],
        logprobs_mode="processed_logprobs",
        enforce_eager=args.enforce_eager,
        max_num_seqs=args.max_num_seqs,
    )
    if args.attention_backend:
        llm_kwargs["attention_backend"] = args.attention_backend
    llm = LLM(**llm_kwargs)
    sp = SamplingParams(
        temperature=sc["temperature"],
        top_p=sc["top_p"],
        max_tokens=config["max_new_tokens"],
        logprobs=1,
        seed=config["seed"],
    )
    outputs = llm.generate([p["chat_prompt_text"] for p in prompts], sp)

    records = []
    for p, out in zip(prompts, outputs):
        completion = out.outputs[0]
        for pos, (tok_id, lp_dict) in enumerate(zip(completion.token_ids, completion.logprobs)):
            records.append({
                "prompt_idx": p["prompt_idx"],
                "token_pos": pos,
                "token_id": tok_id,
                "logprob": lp_dict[tok_id].logprob,
                "prompt_token_ids": [int(t) for t in out.prompt_token_ids],
            })

    df = pd.DataFrame(records)
    df["cell_name"] = args.cell_name
    df["dtype"] = args.dtype
    df["max_num_seqs"] = args.max_num_seqs
    df["enforce_eager"] = args.enforce_eager

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"e2_{args.cell_name}.parquet")

    meta = run_metadata(config, stage="phase1_E2", extra={"cell_name": args.cell_name, "dtype": args.dtype, "max_num_seqs": args.max_num_seqs, "enforce_eager": args.enforce_eager})
    write_meta(meta, out_dir / f"meta_e2_{args.cell_name}.json")

    print(f"[E2 {args.cell_name}] wrote {len(df)} token rows -> {out_dir}")

    del llm
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
