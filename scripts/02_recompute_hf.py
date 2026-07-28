#!/usr/bin/env python
"""Stage B: RECOMPUTE. Teacher-forced HF transformers forward pass on the
EXACT token sequences vLLM generated in Stage A, producing two forms per
token: HF_logprob_raw (native HF distribution, no transform) and
HF_logprob_processed (temperature+top_p applied identically to the sampling
config, mirroring vLLM's processed_logprobs). Both are needed so Stage C can
separate pure numerical/kernel divergence (processed vs processed) from the
naive-trainer-doesn't-replicate-sampling-transform case (processed vLLM vs
raw HF).

One invocation = one sampling config, single HF model load, sequences
processed one at a time (bf16 0.5B model comfortably fits; full-vocab
logits per single sequence do not).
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase0.yaml")
    ap.add_argument("--sampling-config", required=True)
    ap.add_argument("--stageA-root", default="data/stageA_capture")
    ap.add_argument("--out-root", default="data/stageB_recompute")
    ap.add_argument("--canonical-mode", default="processed_logprobs", choices=["raw_logprobs", "processed_logprobs"])
    args = ap.parse_args()

    config = load_config(args.config)
    sc = next((s for s in config["sampling_configs"] if s["name"] == args.sampling_config), None)
    if sc is None:
        raise ValueError(f"sampling config {args.sampling_config!r} not found in {args.config}")

    set_all_seeds(config["seed"])

    stageA_dir = Path(args.stageA_root) / f"{args.sampling_config}__{args.canonical_mode}"
    vllm_df = pd.read_parquet(stageA_dir / "logprobs.parquet")
    prompts_df = pd.read_parquet(stageA_dir / "prompts.parquet")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    model = AutoModelForCausalLM.from_pretrained(config["model"], dtype=torch.bfloat16).to("cuda")
    model.eval()

    records = []
    with torch.no_grad():
        for prompt_idx, group in vllm_df.groupby("prompt_idx"):
            group = group.sort_values("token_pos")
            prompt_token_ids = list(group.iloc[0]["prompt_token_ids"])
            gen_token_ids = group["token_id"].tolist()

            full_ids = prompt_token_ids + gen_token_ids
            input_ids = torch.tensor([full_ids], device="cuda")
            logits = model(input_ids=input_ids).logits[0]  # [seq_len, vocab]

            prompt_len = len(prompt_token_ids)
            for pos, tok_id in enumerate(gen_token_ids):
                # logits at index (prompt_len + pos - 1) predict the token at (prompt_len + pos)
                step_logits = logits[prompt_len + pos - 1].float()
                logprob_raw = torch.log_softmax(step_logits, dim=-1)[tok_id].item()
                processed_logits = apply_temperature_top_p(step_logits, sc["temperature"], sc["top_p"])
                logprob_processed = torch.log_softmax(processed_logits, dim=-1)[tok_id].item()
                records.append(
                    {
                        "prompt_idx": prompt_idx,
                        "token_pos": pos,
                        "token_id": tok_id,
                        "hf_logprob_raw": logprob_raw,
                        "hf_logprob_processed": logprob_processed,
                    }
                )
            del logits
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df["sampling_config_name"] = args.sampling_config
    df["engine"] = "hf_transformers"
    df["dtype"] = "bfloat16"

    out_dir = Path(args.out_root) / args.sampling_config
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "hf_logprobs.parquet")

    meta = run_metadata(config, stage="B_recompute", extra={"sampling_config": sc, "canonical_mode": args.canonical_mode})
    write_meta(meta, out_dir / "meta.json")

    print(f"[stage B] wrote {len(df)} token rows -> {out_dir}")


if __name__ == "__main__":
    main()
