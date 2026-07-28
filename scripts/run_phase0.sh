#!/usr/bin/env bash
# Runs the entire Phase 0 repro from scratch. Requires the venv at
# ~/parallax/.venv to already exist with vllm/torch/transformers installed
# (see README.md "Environment setup").
#
# Each step is its own OS process per the architecture rule "one process on
# the GPU at a time, no colocate" -- this script is a driver, not a
# scheduler; if it dies partway through, rerun it (already-finished stage
# outputs are not overwritten-checked, so `rm -rf data reports` first if you
# want a truly clean re-run).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

# WSL2 disables pinned memory (and therefore vLLM's UVA buffer path) by
# default as a conservative fallback (NVIDIA's CUDA-on-WSL docs note pinned
# memory support is driver/vendor dependent). Confirmed working on this
# machine's WSL2 kernel (>=4.19.121 required; ours is much newer) -- without
# this, engine init fails with RuntimeError: UVA is not available.
export VLLM_WSL2_ENABLE_PIN_MEMORY=1

# FlashInfer's top-k/top-p sampler JIT-compiles a CUDA kernel via nvcc the
# first time top_p<1.0 is used. This machine only has the WSL GPU driver
# passthrough, not the full CUDA toolkit (no nvcc) -- so the JIT compile
# fails with "Could not find nvcc". Falls back to vLLM's native sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0

CONFIG=configs/phase0.yaml
CONFIGS=(temp1.0_topp1.0 temp0.7_topp0.9 temp0.3_topp0.95)
NOISE_FLOOR_CONFIG=temp0.7_topp0.9
NOISE_FLOOR_REPEATS=3

echo "=== Stage A: capture (vLLM) ==="
for name in "${CONFIGS[@]}"; do
  for mode in raw_logprobs processed_logprobs; do
    echo "--- $name / $mode ---"
    python scripts/01_capture_vllm.py --config "$CONFIG" --sampling-config "$name" --logprobs-mode "$mode"
  done
done

echo "=== Stage A (noise floor repeats): $NOISE_FLOOR_CONFIG x $NOISE_FLOOR_REPEATS ==="
for i in $(seq 1 "$NOISE_FLOOR_REPEATS"); do
  echo "--- repeat $i ---"
  python scripts/01_capture_vllm.py --config "$CONFIG" --sampling-config "$NOISE_FLOOR_CONFIG" --logprobs-mode processed_logprobs --run-tag "repeat$i"
done

echo "=== Stage B: recompute (HF transformers) ==="
for name in "${CONFIGS[@]}"; do
  echo "--- $name ---"
  python scripts/02_recompute_hf.py --config "$CONFIG" --sampling-config "$name"
done

echo "=== Stage C: analysis + gate decision ==="
python scripts/03_analyze.py --config "$CONFIG"

echo "=== Done. See reports/phase0/gate_decision.json ==="
