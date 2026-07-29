#!/usr/bin/env python
"""Phase 1.5: HF-side teacher-forced scoring, matched to vLLM's head_dtype
semantics precisely. hidden_states come from the bf16 transformer body
unchanged; only the FINAL lm_head projection is optionally computed with
fp32 inputs (mathematically equivalent to vLLM's fp32-accumulator matmul,
since bf16->fp32 upcast is lossless). This is NOT a full-model fp32 pass,
and does not touch model.lm_head.weight in place (Qwen2.5 ties it to
embed_tokens.weight -- an in-place cast would also corrupt input embedding
lookups, which is not the intervention being tested).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common.repro import load_config, run_metadata, set_all_seeds, write_meta  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0.yaml")
    ap.add_argument("--sampling-config", default="temp0.7_topp0.9")
    ap.add_argument("--frozen-source", default="data/stageA_capture/temp0.7_topp0.9__processed_logprobs")
    ap.add_argument("--head-dtype", required=True, choices=["bf16", "float32"])
    ap.add_argument("--out-root", default="reports/phase1_5/e2tf")
    args = ap.parse_args()

    config = load_config(args.config)
    set_all_seeds(config["seed"])

    src = Path(args.frozen_source)
    vllm_df = pd.read_parquet(src / "logprobs.parquet")

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.bfloat16).to("cuda")
    model.eval()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(), \
        "expected tied embeddings for this model -- design assumption violated, stop and re-check"

    # Cast once, not per-token: the weight tensor doesn't change between
    # tokens, and re-casting a [hidden, vocab] matrix on every single token
    # (up to 64 x 200 times) is wastefully slow for no numerical benefit.
    lm_head_weight_fp32 = model.lm_head.weight.float() if args.head_dtype == "float32" else None

    records = []
    with torch.no_grad():
        for prompt_idx, group in vllm_df.groupby("prompt_idx"):
            group = group.sort_values("token_pos")
            prompt_token_ids = [int(t) for t in group.iloc[0]["prompt_token_ids"]]
            gen_token_ids = [int(t) for t in group["token_id"].tolist()]
            full_ids = prompt_token_ids + gen_token_ids
            input_ids = torch.tensor([full_ids], device="cuda")

            hidden_states = model.model(input_ids=input_ids).last_hidden_state[0]  # [seq_len, hidden], bf16

            prompt_len = len(prompt_token_ids)
            for pos, tok_id in enumerate(gen_token_ids):
                h = hidden_states[prompt_len + pos - 1]  # bf16, unchanged regardless of head_dtype
                if args.head_dtype == "float32":
                    logits = torch.mv(lm_head_weight_fp32, h.float())
                else:
                    logits = torch.mv(model.lm_head.weight, h).float()  # bf16 matmul, upcast only for log_softmax (matches Phase 0/1 cast-point convention)
                logprob = torch.log_softmax(logits, dim=-1)[tok_id].item()
                records.append({"prompt_idx": prompt_idx, "token_pos": pos, "token_id": tok_id, "logprob_hf": logprob})
            del hidden_states
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df["head_dtype"] = args.head_dtype

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"e2tf_hf_head{args.head_dtype}.parquet")

    meta = run_metadata(config, stage="phase1_5_E2_hf_lmhead", extra={"head_dtype": args.head_dtype})
    write_meta(meta, out_dir / f"meta_e2tf_hf_head{args.head_dtype}.json")

    print(f"[E2tf-HF head={args.head_dtype}] wrote {len(df)} token rows -> {out_dir}")


if __name__ == "__main__":
    main()
