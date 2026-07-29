#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_USE_FLASHINFER_SAMPLER=0

for attn in FLASH TRITON; do
  for mns in 1 16; do
    for eager in T F; do
      for bi in off on; do
        for head in model float32; do
          headname="bf16"; [ "$head" = "float32" ] && headname="fp32"
          cell="attn${attn}_mns${mns}_eager${eager}_bi${bi}_head${headname}"
          if [ -f "reports/phase1_5/e2tf/e2tf_${cell}.parquet" ]; then
            echo "=== $cell (skip) ==="
            continue
          fi
          echo "=== $cell ==="
          if [ "$bi" = "on" ]; then
            export VLLM_BATCH_INVARIANT=1
          else
            unset VLLM_BATCH_INVARIANT
          fi
          eager_flag=""
          [ "$eager" = "T" ] && eager_flag="--enforce-eager"
          python scripts/phase1_5_e2_teacher_forced_capture.py \
            --cell-name "$cell" \
            --max-num-seqs "$mns" \
            --attention-backend "${attn}_ATTN" \
            --head-dtype "$head" \
            $eager_flag 2>&1 | tail -3
        done
      done
    done
  done
done
echo ALL_DONE
