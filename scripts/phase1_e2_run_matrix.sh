#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_USE_FLASHINFER_SAMPLER=0

for attn in FLASH TRITON; do
  for mns in 1 16; do
    for eager in T F; do
      for bi in off on; do
        cell="attn${attn}_mns${mns}_eager${eager}_bi${bi}"
        echo "=== $cell ==="
        if [ "$bi" = "on" ]; then
          export VLLM_BATCH_INVARIANT=1
        else
          unset VLLM_BATCH_INVARIANT
        fi
        if [ -f "reports/phase1/e2/e2_${cell}.parquet" ]; then
          echo "  (skip, already done)"
          continue
        fi
        eager_flag=""
        [ "$eager" = "T" ] && eager_flag="--enforce-eager"
        python scripts/phase1_e2_factorial_capture.py --cell-name "$cell" --dtype bfloat16 --max-num-seqs "$mns" --attention-backend "${attn}_ATTN" $eager_flag 2>&1 | tail -3
      done
    done
  done
done

unset VLLM_BATCH_INVARIANT
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
echo "=== anchor_fp16 ==="
if [ -f "reports/phase1/e2/e2_anchor_fp16.parquet" ]; then
  echo "  (skip, already done)"
else
  python scripts/phase1_e2_factorial_capture.py --cell-name anchor_fp16 --dtype float16 --max-num-seqs 1 2>&1 | tail -3
fi
echo "=== anchor_fp32 ==="
if [ -f "reports/phase1/e2/e2_anchor_fp32.parquet" ]; then
  echo "  (skip, already done)"
else
  python scripts/phase1_e2_factorial_capture.py --cell-name anchor_fp32 --dtype float32 --max-num-seqs 1 2>&1 | tail -3
fi
echo ALL_DONE
