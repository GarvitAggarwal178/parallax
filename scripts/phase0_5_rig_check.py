#!/usr/bin/env python
"""Phase 0.5, item 2: rig sanity check. HF fp32 vs HF fp32, identical
config/batch/seed, run as two independent processes -> must be bitwise
identical. If not, the reference side is unvalidated and nothing built on
top of it can be trusted (Guardrails Pattern 2, gate criterion (d)).

Reuses the frozen realized token sequences from the Phase 0
temp0.7_topp0.9 capture (data already on disk) as the fixed corpus --
this is a determinism check on the scoring pipeline itself, not a new
generation, so which frozen sequences it scores is arbitrary as long as
they're fixed and reused identically across both invocations.

Usage: run twice with different --out-tag values, then compare.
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
    ap.add_argument("--out-root", default="reports/phase0_5/rig_check")
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--n-prompts", type=int, default=30)
    args = ap.parse_args()

    config = load_config(args.config)
    set_all_seeds(config["seed"])

    stageA_dir = Path(args.stageA_root) / f"{args.sampling_config}__processed_logprobs"
    vllm_df = pd.read_parquet(stageA_dir / "logprobs.parquet")

    from transformers import AutoModelForCausalLM

    # Full fp32, deterministic algorithms forced -- this is the reference
    # rig under test, not the bf16 pipeline used elsewhere in this repo.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.float32).to("cuda")
    model.eval()

    prompt_ids = sorted(vllm_df["prompt_idx"].unique())[: args.n_prompts]

    records = []
    with torch.no_grad():
        for prompt_idx in prompt_ids:
            group = vllm_df[vllm_df["prompt_idx"] == prompt_idx].sort_values("token_pos")
            prompt_token_ids = list(group.iloc[0]["prompt_token_ids"])
            gen_token_ids = group["token_id"].tolist()
            full_ids = prompt_token_ids + gen_token_ids
            input_ids = torch.tensor([full_ids], device="cuda")
            logits = model(input_ids=input_ids).logits[0]
            prompt_len = len(prompt_token_ids)
            for pos, tok_id in enumerate(gen_token_ids):
                step_logits = logits[prompt_len + pos - 1].float()
                logprob = torch.log_softmax(step_logits, dim=-1)[tok_id].item()
                records.append({"prompt_idx": prompt_idx, "token_pos": pos, "token_id": tok_id, "logprob_fp32": logprob})
            del logits
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    out_dir = Path(args.out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"rig_check_{args.out_tag}.parquet")

    meta = run_metadata(config, stage="phase0.5_rig_check", extra={"sampling_config": args.sampling_config, "out_tag": args.out_tag, "n_prompts": args.n_prompts})
    write_meta(meta, out_dir / f"meta_{args.out_tag}.json")

    print(f"[rig check {args.out_tag}] wrote {len(df)} token rows -> {out_dir}")


if __name__ == "__main__":
    main()
