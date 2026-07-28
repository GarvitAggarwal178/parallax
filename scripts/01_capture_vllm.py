#!/usr/bin/env python
"""Stage A: CAPTURE. Sample prompts from vLLM, dump per-token token ids,
rollout logprobs, sampling config, engine version, seed to Parquet.

One invocation = one (sampling_config, logprobs_mode) pair, run as its own
OS process (architecture rule: "One process on the GPU at a time. Dump to
disk, swap. No colocate."). The Phase-0 driver script invokes this once per
sampling config x {raw_logprobs, processed_logprobs}, plus extra repeats of
one config for the noise-floor measurement.

Reproducible from: --config file + --sampling-config name + --logprobs-mode
+ --run-tag. The config's `seed` is the only randomness source; prompt
selection is a deterministic dataset slice, not a random sample.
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
    """Deterministic prompt slice: first N rows of a fixed dataset/split.
    No seed needed here -- reproducibility comes from dataset name+split
    being fixed and the slice being index-based, not random.sample()."""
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
        prompts.append({"prompt_idx": i, "instruction": instruction, "chat_prompt_text": text})
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0.yaml")
    ap.add_argument("--sampling-config", required=True, help="name field in config's sampling_configs list")
    ap.add_argument("--logprobs-mode", required=True, choices=["raw_logprobs", "processed_logprobs"])
    ap.add_argument("--run-tag", default="", help="suffix for repeat/noise-floor runs, e.g. repeat1")
    ap.add_argument("--out-root", default="data/stageA_capture")
    args = ap.parse_args()

    config = load_config(args.config)
    sc = next((s for s in config["sampling_configs"] if s["name"] == args.sampling_config), None)
    if sc is None:
        raise ValueError(f"sampling config {args.sampling_config!r} not found in {args.config}")

    run_id = f"{args.sampling_config}__{args.logprobs_mode}"
    if args.run_tag:
        run_id += f"__{args.run_tag}"
    out_dir = Path(args.out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    set_all_seeds(config["seed"])

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    prompts = build_prompts(config, tokenizer)
    pd.DataFrame(prompts).to_parquet(out_dir / "prompts.parquet")

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=config["model"],
        gpu_memory_utilization=config["gpu_memory_utilization"],
        max_model_len=config["max_model_len"],
        dtype=config["dtype"],
        seed=config["seed"],
        logprobs_mode=args.logprobs_mode,
        enforce_eager=False,
    )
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
            lp = lp_dict[tok_id]
            records.append(
                {
                    "prompt_idx": p["prompt_idx"],
                    "token_pos": pos,
                    "token_id": tok_id,
                    "logprob": lp.logprob,
                    "prompt_token_ids": list(out.prompt_token_ids),
                }
            )

    df = pd.DataFrame(records)
    df["sampling_config_name"] = args.sampling_config
    df["temperature"] = sc["temperature"]
    df["top_p"] = sc["top_p"]
    df["seed"] = config["seed"]
    df["run_tag"] = args.run_tag
    df["logprobs_mode"] = args.logprobs_mode
    df["engine"] = "vllm"
    df.to_parquet(out_dir / "logprobs.parquet")

    meta = run_metadata(config, stage="A_capture", extra={"sampling_config": sc, "logprobs_mode": args.logprobs_mode, "run_tag": args.run_tag})
    write_meta(meta, out_dir / "meta.json")

    print(f"[stage A] wrote {len(df)} token rows -> {out_dir}")

    del llm
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
