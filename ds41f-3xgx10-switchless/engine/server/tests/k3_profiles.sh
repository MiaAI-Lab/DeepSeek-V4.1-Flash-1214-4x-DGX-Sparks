#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export FLEET=fleet/k3-example.conf
source engine/server/fleet.sh

if (unset FLEET FLEET_FILE; source engine/server/fleet.sh; fleet_load "$FLEET" 2>/dev/null); then
  echo "a launch without a target must not reach a live cluster" >&2
  exit 1
fi

tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

# Synthesize a second valid K3 triangle and a TP4 fleet to exercise validation and atomic reloads.
sed -e 's/spark-/alt-/g' -e 's/192\.168\.1/192.168.2/g' fleet/k3-example.conf > "$tmp_dir/k3-alt.conf"
cat fleet/k3-example.conf > "$tmp_dir/tp4.conf"
cat >> "$tmp_dir/tp4.conf" <<'TP4'
RANK3_NAME=spark-3
RANK3_HOSTNAME=spark-3
RANK3_SSH=user@10.0.0.13
RANK3_NEXT_IP0=192.168.16.1
RANK3_NEXT_IP1=192.168.17.1
RANK3_PREV_IP0=192.168.14.2
RANK3_PREV_IP1=192.168.15.2
RANK3_WEIGHTS=~/dsgb10-k3/weights/rank{rank}.dsw
RANK3_ENGRAM=~/dsgb10-k3/engram
RANK3_SPILL=~/dsgb10-k3/spill
TP4

for f in fleet/k3-example.conf "$tmp_dir/k3-alt.conf"; do
  (
    fleet_load "$f"
    [[ ${#FLEET_WORKERS[@]} == 2 ]]
    for rank in 0 1 2; do
      files=$(fleet_model_files "$rank")
      [[ "$files" == *"rank$rank.dsw"* && "$files" == *"r${rank}of3.bin"* ]]
      for domain in 0 1; do
        src=$(fleet_get "RANK${rank}_NEXT_IP${domain}")
        dst=$(fleet_get "RANK$(((rank+1)%3))_PREV_IP${domain}")
        [[ -n "$src" && "${src%.*}" == "${dst%.*}" && "$src" != "$dst" ]]
      done
    done
  )
done

if (fleet_load "$tmp_dir/tp4.conf" 2>/dev/null); then
  echo "unexpectedly accepted a TP4 fleet" >&2
  exit 1
fi

# Rereading a profile must be atomic even when a previous profile was valid.
fleet_load fleet/k3-example.conf
original=$FLEET_RANK1_SSH
sed '/^RANK1_SSH=/d' "$tmp_dir/k3-alt.conf" > "$tmp_dir/broken.conf"
if fleet_load "$tmp_dir/broken.conf" 2>/dev/null; then
  echo "a missing worker inherited a different triangle's address" >&2
  exit 1
fi
[[ $FLEET_RANK1_SSH == "$original" && $FLEET_RANK0_NAME == spark-0 ]]

sed '/^RANK0_HASHMAP=/d' "$tmp_dir/k3-alt.conf" > "$tmp_dir/no-hashmap.conf"
fleet_load "$tmp_dir/no-hashmap.conf"
[[ -z $(fleet_get RANK0_HASHMAP) && $FLEET_RANK0_NAME == alt-0 ]]

args=(--setenv 'DSGB10_CF_MLP=~/dsgb10-k3/cf.bin' 'a b' 'x$y' '*' 'literal;arg' '')
cmp <(printf '%s\0' "${args[@]}") <(bash -c "printf '%s\\0' $(fleet_args "${args[@]}")")
[[ -z $(fleet_args) ]]
