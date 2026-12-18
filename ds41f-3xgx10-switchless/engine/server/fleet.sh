# The fleet file for the scripts (fleet/homelab.conf says what each key means), read as the engine reads
# it (engine/comm/fleet.cpp): KEY=value lines and # comments; an unknown key, a key twice or any other
# line is an error. Sourced by ringlock.sh (so by run4.sh, ring.sh and service.sh) and engine/comm/run4.sh.
# Launchers select their target explicitly. A compiler's local fleet.conf is
# never a default deployment destination. service.sh exports FLEET on the head.
FLEET=${FLEET:-${FLEET_FILE:-}}

# fleet_load FILE: every key as FLEET_<KEY> (FLEET_GID_INDEX, FLEET_RANK1_SSH, ...), and FLEET_WORKERS:
# ranks 1 and 2's SSH addresses. 1, saying why on stderr, if FILE is not a fleet file the scripts can use.
fleet_load() {
  local f=$1 line n=0 key val k
  if [ -z "$f" ]; then
    echo "fleet: select the intended K3 with FLEET=FILE" >&2
    return 1
  fi
  local skip='^[[:blank:]]*(#.*)?$' re='^([A-Z][A-Z0-9_]*)=([A-Za-z0-9._/~:,@+%{}-]*)([[:blank:]]+(#.*)?)?$'
  local known='^(GID_INDEX|NEXT_DEV[01]|PREV_DEV[01]|BIN_DIR|LOG_DIR|SERVICE_DIR|RING_LOCK|RANK[0-2]_(NAME|HOSTNAME|SSH|NEXT_IP[01]|PREV_IP[01]|NEXT_DEV[01]|PREV_DEV[01]|WEIGHTS|HASHMAP|ENGRAM|ENGRAM_READ_BATCH|SPILL))$'
  local -A parsed=() seen=()
  if [ ! -r "$f" ] || [ -d "$f" ]; then
    echo "fleet: cannot read the fleet file $f (FLEET=FILE)" >&2
    return 1
  fi
  while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    line=${line%$'\r'}
    [[ $line =~ $skip ]] && continue
    if ! [[ $line =~ $re ]]; then
      echo "fleet: $f:$n: not KEY=value (a value has no spaces or quotes): $line" >&2
      return 1
    fi
    key=${BASH_REMATCH[1]} val=${BASH_REMATCH[2]}
    if ! [[ $key =~ $known ]]; then
      echo "fleet: $f:$n: unknown key $key" >&2
      return 1
    fi
    if [ -n "${parsed[$key]+present}" ]; then
      echo "fleet: $f:$n: $key again (line ${seen[$key]})" >&2
      return 1
    fi
    seen[$key]=$n
    parsed[$key]=$val
  done < "$f"
  for k in BIN_DIR LOG_DIR SERVICE_DIR RING_LOCK RANK1_SSH RANK2_SSH GID_INDEX \
      {NEXT,PREV}_DEV{0,1} RANK{0,1,2}_{NEXT,PREV}_IP{0,1}; do
    if [ -z "${parsed[$k]:-}" ]; then
      echo "fleet: $f: no $k" >&2
      return 1
    fi
  done
  # Only publish a complete profile. A reload must not inherit a prior
  # triangle's worker address, optional model paths or interface overrides.
  for k in "${FLEET_PROFILE_KEYS[@]}"; do unset "FLEET_$k"; done
  FLEET_PROFILE_KEYS=("${!parsed[@]}")
  for k in "${FLEET_PROFILE_KEYS[@]}"; do
    printf -v "FLEET_$k" '%s' "${parsed[$k]}"
  done
  FLEET_WORKERS=("$FLEET_RANK1_SSH" "$FLEET_RANK2_SSH")
}

# fleet_get KEY: a key's value as written ("" if the file has none), for keys made from a rank:
# fleet_get "RANK${r}_SPILL"
fleet_get() {
  local v="FLEET_$1"
  echo "${!v:-}"
}

# fleet_local PATH: a path value for this box (rank 0): a leading ~/ is $HOME. On another box a value
# goes into its command line as written, and that box's shell expands the ~/ (fleet_rel: for scp).
fleet_local() {
  case $1 in
    "~") echo "$HOME" ;;
    "~/"*) echo "$HOME/${1#\~/}" ;;
    *) echo "$1" ;;
  esac
}

# fleet_rel PATH: a path value for scp's remote side, where it is relative to the home directory
fleet_rel() {
  case $1 in
    "~") echo . ;;
    "~/"*) echo "${1#\~/}" ;;
    *) echo "$1" ;;
  esac
}

# fleet_rank VALUE R: the value with every {rank} as R, as the engine reads a path (its ~/ stays)
fleet_rank() {
  local p='{rank}'
  echo "${1//"$p"/$2}"
}

# fleet_model_files R: rank R's weight file, hash map and Engram shards, quoted for a command line
# (tools/evict_cache.py takes them, and expands their ~/ on the box that runs it)
fleet_model_files() {
  local e w h
  w=$(fleet_rank "$(fleet_get "RANK${1}_WEIGHTS")" "$1") h=$(fleet_rank "$(fleet_get "RANK${1}_HASHMAP")" "$1")
  e=$(fleet_rank "$(fleet_get "RANK${1}_ENGRAM")" "$1")
  [ -z "$w" ] || printf "'%s' " "$w"
  [ -z "$h" ] || printf "'%s' " "$h"
  [ -z "$e" ] || printf "'%s' '%s' " "$e/engram-l1-r${1}of3.bin" "$e/engram-l14-r${1}of3.bin"
}

# Pass precisely the head's argv through the worker's Bash login shell.
# In particular, keep NAME=~/model literal until fleet_path runs on each rank.
fleet_args() {
  if (( $# )); then printf '%q ' "$@"; fi
}
