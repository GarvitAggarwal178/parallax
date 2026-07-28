#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

CELLS="attnFLASH_mns1_eagerT_bioff attnFLASH_mns1_eagerT_bion attnFLASH_mns1_eagerF_bioff attnFLASH_mns1_eagerF_bion attnFLASH_mns16_eagerT_bioff attnFLASH_mns16_eagerT_bion attnFLASH_mns16_eagerF_bioff attnFLASH_mns16_eagerF_bion attnTRITON_mns1_eagerT_bioff attnTRITON_mns1_eagerT_bion attnTRITON_mns1_eagerF_bioff attnTRITON_mns1_eagerF_bion attnTRITON_mns16_eagerT_bioff attnTRITON_mns16_eagerT_bion attnTRITON_mns16_eagerF_bioff attnTRITON_mns16_eagerF_bion"

for cell in $CELLS; do
  if [ -f "reports/phase1/e2/e2_hf_${cell}.parquet" ]; then
    echo "=== $cell (skip) ==="
    continue
  fi
  echo "=== $cell ==="
  python scripts/phase1_e2_hf_score.py --cell-name "$cell" --dtype bf16 2>&1 | tail -3
done

if [ ! -f "reports/phase1/e2/e2_hf_anchor_fp16.parquet" ]; then
  echo "=== anchor_fp16 ==="
  python scripts/phase1_e2_hf_score.py --cell-name anchor_fp16 --dtype fp16 2>&1 | tail -3
fi
if [ ! -f "reports/phase1/e2/e2_hf_anchor_fp32.parquet" ]; then
  echo "=== anchor_fp32 ==="
  python scripts/phase1_e2_hf_score.py --cell-name anchor_fp32 --dtype fp32 2>&1 | tail -3
fi
echo ALL_HF_DONE
