#!/usr/bin/env python
"""Phase 1, E1: HF reference scoring at an arbitrary dtype/device, teacher-
forced on Phase 0's frozen realized sequences. Used for:
  - HF fp32 reference (full 200-prompt corpus, --dtype fp32 --device cuda)
  - CPU fp64 oracle (SCOPED to --n-prompts 20 per configs/gates.yaml's
    explicit scoping decision, --dtype fp64 --device cpu)
  - HF fp16 anchor for E2's dtype sanity check (--dtype fp16 --device cuda)

Single-sequence-at-a-time (no batching) to keep this correct across
devices/dtypes without introducing a second confound.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common.repro import load_config, run_metadata, set_all_seeds, write_meta  # noqa: E402

DTYPE_MAP = {"fp16": torch.float16, "fp32": torch.float32, "fp64": torch.float64, "bf16": torch.bfloat16}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0.yaml")
    ap.add_argument("--sampling-config", default="temp0.7_topp0.9")
    ap.add_argument("--stageA-root", default="data/stageA_capture")
    ap.add_argument("--out-root", default="reports/phase1/e1")
    ap.add_argument("--dtype", required=True, choices=["fp16", "fp32", "fp64", "bf16"])
    ap.add_argument("--device", required=True, choices=["cuda", "cpu"])
    ap.add_argument("--n-prompts", type=int, default=None, help="subset for slow oracle runs; default = all")
    args = ap.parse_args()

    config = load_config(args.config)
    set_all_seeds(config["seed"])

    stageA_dir = Path(args.stageA_root) / f"{args.sampling_config}__processed_logprobs"
    vllm_df = pd.read_parquet(stageA_dir / "logprobs.parquet")

    from transformers import AutoModelForCausalLM

    torch_dtype = DTYPE_MAP[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch_dtype).to(args.device)
    model.eval()

    prompt_ids = sorted(vllm_df["prompt_idx"].unique())
    if args.n_prompts is not None:
        prompt_ids = prompt_ids[: args.n_prompts]

    records = []
    t0 = time.time()
    with torch.no_grad():
        for k, pid in enumerate(prompt_ids):
            group = vllm_df[vllm_df["prompt_idx"] == pid].sort_values("token_pos")
            prompt_token_ids = [int(t) for t in group.iloc[0]["prompt_token_ids"]]
            gen_token_ids = [int(t) for t in group["token_id"].tolist()]
            full_ids = prompt_token_ids + gen_token_ids
            input_ids = torch.tensor([full_ids], device=args.device)
            logits = model(input_ids=input_ids).logits[0]
            prompt_len = len(prompt_token_ids)
            for pos, tok_id in enumerate(gen_token_ids):
                step_logits = logits[prompt_len + pos - 1].to(torch.float64 if args.dtype == "fp64" else torch.float32)
                logprob = torch.log_softmax(step_logits, dim=-1)[tok_id].item()
                records.append({"prompt_idx": pid, "token_pos": pos, "token_id": tok_id, "logprob": logprob})
            del logits
            if args.device == "cuda":
                torch.cuda.empty_cache()
            if (k + 1) % 5 == 0:
                elapsed = time.time() - t0
                print(f"  {k+1}/{len(prompt_ids)} prompts, {elapsed:.1f}s elapsed, {elapsed/(k+1):.2f}s/prompt", flush=True)

    df = pd.DataFrame(records)
    df["dtype"] = args.dtype
    df["device"] = args.device
    df["sampling_config_name"] = args.sampling_config

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"e1_{args.dtype}_{args.device}_{args.sampling_config}"
    df.to_parquet(out_dir / f"{out_name}.parquet")

    meta = run_metadata(config, stage="phase1_E1", extra={"dtype": args.dtype, "device": args.device, "sampling_config": args.sampling_config, "n_prompts": len(prompt_ids)})
    write_meta(meta, out_dir / f"meta_{out_name}.json")

    total_time = time.time() - t0
    print(f"[E1 {out_name}] wrote {len(df)} token rows ({len(prompt_ids)} prompts) in {total_time:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
