#!/usr/bin/env python
"""Phase 1.9, P1-1: the one authorized new run. Whole-model dtype (bf16
vs fp16) teacher-forced capture, on both attention backends, on the same
frozen corpus as the existing 2^5 factorial (Phase 0's temp0.7_topp0.9
realized sequences) -- the matched comparison Stage C's P1-6 audit
established has never been run (Phase 1 tested bf16-vs-fp16 whole-model
under the discarded free-running design; Phase 1.5 tested only the
output-projection precision, not whole-model dtype).

Unlike scripts/phase1_5_e2_teacher_forced_capture.py (which varies
head_dtype via hf_overrides while the rest of the model stays bf16),
this varies `dtype=` on the LLM() constructor itself -- the entire
model's numerical precision, matching the axis Phase 1's original
free-running dtype-anchor check tested.

One invocation = one (dtype, attention_backend) cell.
"""
from __future__ import annotations

import argparse
import gc
import json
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
    ap.add_argument("--out-root", default="reports/phase1_9/p1_1")
    ap.add_argument("--dtype", required=True, choices=["bfloat16", "float16"])
    ap.add_argument("--attention-backend", required=True, choices=["FLASH_ATTN", "TRITON_ATTN"])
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
        dtype=args.dtype,
        seed=config["seed"],
        logprobs_mode="processed_logprobs",
        enforce_eager=False,
        max_num_seqs=1,
        attention_backend=args.attention_backend,
    )

    # Pre-flight: confirm the engine actually honored the requested dtype
    # rather than silently falling back (the VLLM_ATTENTION_BACKEND no-op
    # is the precedent for why this must be checked from the engine's own
    # reported config, not the argument passed in).
    reported_dtype = str(llm.llm_engine.model_config.dtype)
    print(f"[pre-flight] requested dtype={args.dtype}  engine-reported dtype={reported_dtype}")
    if args.dtype not in reported_dtype and ("float16" if args.dtype == "float16" else "bfloat16") not in reported_dtype:
        raise RuntimeError(f"dtype mismatch: requested {args.dtype}, engine reports {reported_dtype} -- STOP, do not trust this cell")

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
    n_inf_or_nan = 0
    for (pid, prompt_len, gen_token_ids), out in zip(meta_per_prompt, outputs):
        prompt_logprobs = out.prompt_logprobs
        for pos, tok_id in enumerate(gen_token_ids):
            seq_idx = prompt_len + pos
            lp_dict = prompt_logprobs[seq_idx]
            if lp_dict is None or tok_id not in lp_dict:
                continue
            lp = lp_dict[tok_id].logprob
            import math
            if not math.isfinite(lp):
                n_inf_or_nan += 1
                continue
            records.append({"prompt_idx": pid, "token_pos": pos, "token_id": tok_id, "logprob": lp})

    if n_inf_or_nan > 0:
        print(f"[WARNING] {n_inf_or_nan} inf/NaN logprobs encountered at dtype={args.dtype} attn={args.attention_backend} -- "
              f"EXCLUDED from output, not filtered silently. This invalidates comparability if nonzero -- report, do not proceed past this cell without flagging.")

    df = pd.DataFrame(records)
    df["cell_name"] = f"dtype{args.dtype}_attn{args.attention_backend}"
    df["dtype"] = args.dtype
    df["attention_backend"] = args.attention_backend

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    cell = f"dtype{args.dtype}_attn{args.attention_backend}"
    df.to_parquet(out_dir / f"p11_{cell}.parquet")

    meta = run_metadata(
        config, stage="phase1_9_p1_1_vllm_dtype_capture",
        extra={"dtype": args.dtype, "attention_backend": args.attention_backend,
               "reported_engine_dtype": reported_dtype, "n_inf_or_nan_excluded": n_inf_or_nan},
    )
    write_meta(meta, out_dir / f"meta_p11_{cell}.json")

    print(f"[P1-1 {cell}] wrote {len(df)} token rows -> {out_dir}  (n_inf_or_nan_excluded={n_inf_or_nan})")

    del llm
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


if __name__ == "__main__":
    main()
