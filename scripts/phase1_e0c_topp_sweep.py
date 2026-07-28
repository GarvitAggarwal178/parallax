#!/usr/bin/env python
"""Phase 1, E0c: free-running cross-process self-consistency, its own
separate claim (Guardrails Pattern 3: never used as a teacher-forced
floor). Generates from vLLM at temperature=1.0, sweeping top_p, to locate
the 0%->24% transition Phase 0 found at top_p=1.0 (24%) vs top_p<1.0 (0%,
checked only at 0.9 and 0.95 in Phase 0).

One invocation = one (top_p, run_tag) generation, as its own process
(same design as Phase 0's capture script -- reused corpus/config).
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
    ap.add_argument("--top-p", type=float, required=True)
    ap.add_argument("--run-tag", required=True)
    ap.add_argument("--out-root", default="reports/phase1/e0c")
    args = ap.parse_args()

    config = load_config(args.config)
    set_all_seeds(config["seed"])

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    prompts = build_prompts(config, tokenizer)

    from vllm import LLM, SamplingParams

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
        top_p=args.top_p,
        max_tokens=config["max_new_tokens"],
        logprobs=1,
        seed=config["seed"],
    )
    outputs = llm.generate([p["chat_prompt_text"] for p in prompts], sp)

    records = []
    for p, out in zip(prompts, outputs):
        completion = out.outputs[0]
        for pos, tok_id in enumerate(completion.token_ids):
            records.append({"prompt_idx": p["prompt_idx"], "token_pos": pos, "token_id": tok_id})

    df = pd.DataFrame(records)
    df["top_p"] = args.top_p
    df["run_tag"] = args.run_tag

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"e0c_topp{args.top_p}_{args.run_tag}"
    df.to_parquet(out_dir / f"{out_name}.parquet")

    meta = run_metadata(config, stage="phase1_E0c", extra={"top_p": args.top_p, "run_tag": args.run_tag})
    write_meta(meta, out_dir / f"meta_{out_name}.json")

    print(f"[E0c {out_name}] wrote {len(df)} token rows -> {out_dir}")

    del llm
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
