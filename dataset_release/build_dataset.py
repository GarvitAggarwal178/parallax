#!/usr/bin/env python
"""Builds the Parallax dataset release: consolidates the raw per-token
logprob captures from every phase into a small set of clearly-schemed
parquet files, plus a corpus hash and full environment metadata. Reads
only existing repo data -- no new captures.

Run: python dataset_release/build_dataset.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from common.repro import run_metadata, load_config  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(parents=True, exist_ok=True)


def corpus_hash() -> str:
    """Hash of the frozen 200-prompt corpus (tatsu-lab/alpaca, deterministic
    slice) as actually realized in the temp0.7_topp0.9 capture -- prompt
    text + prompt token ids, not just the dataset name, so the hash changes
    if tokenization or the underlying dataset revision ever changes."""
    prompts = pd.read_parquet("data/stageA_capture/temp0.7_topp0.9__processed_logprobs/prompts.parquet")
    payload = prompts[["prompt_idx", "instruction", "chat_prompt_text"]].to_csv(index=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def build_phase0() -> None:
    """Stage A (vLLM raw+processed) and Stage B (HF) for all 3 sampling configs."""
    rows = []
    for cfg in ["temp1.0_topp1.0", "temp0.7_topp0.9", "temp0.3_topp0.95"]:
        for mode in ["raw_logprobs", "processed_logprobs"]:
            d = pd.read_parquet(f"data/stageA_capture/{cfg}__{mode}/logprobs.parquet")
            d = d[["prompt_idx", "token_pos", "token_id", "logprob", "temperature", "top_p", "seed"]].copy()
            d["engine"] = "vllm"
            d["logprobs_mode"] = mode
            d["sampling_config"] = cfg
            rows.append(d)
        hf = pd.read_parquet(f"data/stageB_recompute/{cfg}/hf_logprobs.parquet")
        hf = hf[["prompt_idx", "token_pos", "token_id", "hf_logprob_raw", "hf_logprob_processed"]].copy()
        hf["sampling_config"] = cfg
        hf.to_parquet(OUT / f"phase0_hf_recompute_{cfg}.parquet")
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "phase0_vllm_capture.parquet")


def build_phase1_e1_oracle() -> None:
    for f in Path("reports/phase1/e1").glob("e1_*.parquet"):
        pd.read_parquet(f)[["prompt_idx", "token_pos", "token_id", "logprob", "dtype", "device"]].to_parquet(OUT / f"phase1_e1_{f.stem}.parquet")


def build_phase1_5_factorial() -> None:
    rows = []
    for f in Path("reports/phase1_5/e2tf").glob("e2tf_attn*.parquet"):
        d = pd.read_parquet(f)[["prompt_idx", "token_pos", "token_id", "logprob", "cell_name"]]
        rows.append(d)
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "phase1_5_e2_factorial_vllm.parquet")
    for f in Path("reports/phase1_5/e2tf").glob("e2tf_hf_*.parquet"):
        pd.read_parquet(f).to_parquet(OUT / f"phase1_5_{f.stem}.parquet")


def main() -> None:
    build_phase0()
    build_phase1_e1_oracle()
    build_phase1_5_factorial()

    chash = corpus_hash()
    config = load_config("configs/phase0.yaml")
    meta = run_metadata(config, stage="dataset_release_build", extra={"corpus_hash": chash})
    with open(OUT.parent / "manifest.json", "w") as f:
        json.dump({"corpus_hash": chash, "meta": meta, "files": sorted(p.name for p in OUT.glob("*.parquet"))}, f, indent=2, default=str)

    print(f"corpus_hash: {chash}")
    print(f"wrote {len(list(OUT.glob('*.parquet')))} files to {OUT}")


if __name__ == "__main__":
    main()
