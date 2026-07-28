#!/usr/bin/env python
"""Phase 1, E0a: within-HF floor. Teacher-forced scoring of the SAME frozen
realized sequences (reused from Phase 0's temp0.7_topp0.9 capture), across
batch size (does grouping sequences into a batch change the reported logprob
for a given sequence, via padding/attention-mask effects) and attention
implementation (eager vs sdpa), run twice per cell (independent processes)
to get the floor.

One invocation = one (batch_size, attn_impl, run_tag) cell.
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
    ap.add_argument("--stageA-root", default="data/stageA_capture")
    ap.add_argument("--out-root", default="reports/phase1/e0a")
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--attn-impl", required=True, choices=["eager", "sdpa"])
    ap.add_argument("--run-tag", required=True)
    args = ap.parse_args()

    config = load_config(args.config)
    set_all_seeds(config["seed"])

    stageA_dir = Path(args.stageA_root) / f"{args.sampling_config}__processed_logprobs"
    vllm_df = pd.read_parquet(stageA_dir / "logprobs.parquet")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config["model"], dtype=torch.bfloat16, attn_implementation=args.attn_impl
    ).to("cuda")
    model.eval()

    prompt_ids = sorted(vllm_df["prompt_idx"].unique())
    sequences = []  # (prompt_idx, prompt_len, full_ids)
    for pid in prompt_ids:
        group = vllm_df[vllm_df["prompt_idx"] == pid].sort_values("token_pos")
        prompt_token_ids = [int(t) for t in group.iloc[0]["prompt_token_ids"]]
        gen_token_ids = [int(t) for t in group["token_id"].tolist()]
        sequences.append((pid, len(prompt_token_ids), prompt_token_ids + gen_token_ids))

    pad_id = tokenizer.pad_token_id
    records = []
    with torch.no_grad():
        for i in range(0, len(sequences), args.batch_size):
            batch = sequences[i : i + args.batch_size]
            max_len = max(len(s[2]) for s in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
            for j, (_, _, full_ids) in enumerate(batch):
                input_ids[j, : len(full_ids)] = torch.tensor(full_ids)
                attn_mask[j, : len(full_ids)] = 1
            input_ids = input_ids.to("cuda")
            attn_mask = attn_mask.to("cuda")

            logits = model(input_ids=input_ids, attention_mask=attn_mask).logits  # [B, L, V]

            for j, (pid, prompt_len, full_ids) in enumerate(batch):
                gen_token_ids = full_ids[prompt_len:]
                for pos, tok_id in enumerate(gen_token_ids):
                    step_logits = logits[j, prompt_len + pos - 1].float()
                    logprob = torch.log_softmax(step_logits, dim=-1)[tok_id].item()
                    records.append({"prompt_idx": pid, "token_pos": pos, "token_id": tok_id, "logprob": logprob})
            del logits
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df["batch_size"] = args.batch_size
    df["attn_impl"] = args.attn_impl
    df["run_tag"] = args.run_tag

    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"e0a_bs{args.batch_size}_{args.attn_impl}_{args.run_tag}"
    df.to_parquet(out_dir / f"{out_name}.parquet")

    meta = run_metadata(config, stage="phase1_E0a", extra={"batch_size": args.batch_size, "attn_impl": args.attn_impl, "run_tag": args.run_tag})
    write_meta(meta, out_dir / f"meta_{out_name}.json")

    print(f"[E0a {out_name}] wrote {len(df)} token rows -> {out_dir}")


if __name__ == "__main__":
    main()
