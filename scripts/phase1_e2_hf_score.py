#!/usr/bin/env python
"""Phase 1, E2: HF-side scoring of one E2 cell's own realized sequences
(each vLLM cell generates its own tokens; engine-side factors can change
what gets sampled, so each cell is compared against HF scoring of ITS OWN
sequence, not a shared frozen corpus). dtype defaults to bf16 to match the
16-cell factorial; the two dtype-anchor cells (fp16, fp32) are scored with
--dtype matching the vLLM cell's dtype for the sail-sg sanity check.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common.repro import load_config, run_metadata, set_all_seeds, write_meta  # noqa: E402
from common.sampling_transform import apply_temperature_top_p  # noqa: E402

DTYPE_MAP = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0.yaml")
    ap.add_argument("--cell-name", required=True)
    ap.add_argument("--dtype", default="bf16", choices=["fp16", "fp32", "bf16"])
    ap.add_argument("--e2-root", default="reports/phase1/e2")
    ap.add_argument("--sampling-config", default="temp0.7_topp0.9", help="for the processed (apples-to-apples) variant's temperature/top_p")
    args = ap.parse_args()

    config = load_config(args.config)
    set_all_seeds(config["seed"])
    sc = next(s for s in config["sampling_configs"] if s["name"] == args.sampling_config)

    vllm_df = pd.read_parquet(Path(args.e2_root) / f"e2_{args.cell_name}.parquet")

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=DTYPE_MAP[args.dtype]).to("cuda")
    model.eval()

    records = []
    with torch.no_grad():
        for prompt_idx, group in vllm_df.groupby("prompt_idx"):
            group = group.sort_values("token_pos")
            prompt_token_ids = list(group.iloc[0]["prompt_token_ids"])
            gen_token_ids = group["token_id"].tolist()
            full_ids = prompt_token_ids + gen_token_ids
            input_ids = torch.tensor([full_ids], device="cuda")
            logits = model(input_ids=input_ids).logits[0]
            prompt_len = len(prompt_token_ids)
            for pos, tok_id in enumerate(gen_token_ids):
                step_logits = logits[prompt_len + pos - 1].float()
                logprob_raw = torch.log_softmax(step_logits, dim=-1)[tok_id].item()
                processed_logits = apply_temperature_top_p(step_logits, sc["temperature"], sc["top_p"])
                logprob_processed = torch.log_softmax(processed_logits, dim=-1)[tok_id].item()
                records.append({"prompt_idx": prompt_idx, "token_pos": pos, "token_id": tok_id, "logprob_hf": logprob_raw, "logprob_hf_processed": logprob_processed})
            del logits
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df["cell_name"] = args.cell_name
    df["hf_dtype"] = args.dtype

    out_dir = Path(args.e2_root)
    df.to_parquet(out_dir / f"e2_hf_{args.cell_name}.parquet")

    meta = run_metadata(config, stage="phase1_E2_hf", extra={"cell_name": args.cell_name, "dtype": args.dtype})
    write_meta(meta, out_dir / f"meta_e2_hf_{args.cell_name}.json")

    print(f"[E2-HF {args.cell_name}] wrote {len(df)} token rows -> {out_dir}")


if __name__ == "__main__":
    main()
