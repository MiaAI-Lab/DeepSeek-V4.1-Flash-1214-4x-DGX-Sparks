#!/usr/bin/env bash
# Run on a reserved GB10. The comparison includes every FP32 post and BF16 output.
set -euo pipefail
probe=${1:?path to k3_dmr_test}
tmp=$(mktemp -d)
trap 'rm -f "$tmp/base" "$tmp/new"; rmdir "$tmp"' EXIT
export DSGB10_PF_UP96=1 DSGB10_PF_W2_DMR=1 DSGB10_PF_TMA_L2P=1 DSGB10_PF_DMR_RSB=2
for tma in 1 0; do
  export DSGB10_PF_TMA=$tma
  for rows in 7680 6540; do
    for rank in 0 1 2; do
      timeout 120 "$probe" "$rows" "$rank" 0 "$tmp/base"
      for stall in 0 2000; do
        timeout 120 "$probe" "$rows" "$rank" "$stall" "$tmp/new" --compact
        cmp "$tmp/base" "$tmp/new"
      done
    done
  done
done
