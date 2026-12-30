#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 on three DGX Sparks / GB10s connected in a direct 200G
# ConnectX-7 full-mesh triangle (TP=3, K3 — zero switch, zero 2-hop relay).
#
# Uses the native TP=3 engine in ds41f-3xgx10-switchless/ and shares the Rust frontend
# (dsfront) and Vision side-encoder from ds41f-4xgx10-switchless/.
#
# Setup:
#   1. Copy ds41f-3xgx10-switchless/fleet/k3-example.conf to ~/fleet-tp3.conf and edit
#      RANK0..RANK2 hostnames, SSH targets, RDMA devices, link IPs, and weight paths.
#   2. Convert the checkpoint into 3 rank files (rank0.dsw..rank2.dsw) + 3-way Engram shards.
#   3. Run ./start-tp3.sh (stop TP=4/TP=8 first if sharing hardware).
#
# Usage:
#   DRY_RUN=1 ./start-tp3.sh         Preview the plan (uses k3-example.conf if ~/fleet-tp3.conf is absent)
#   ./start-tp3.sh dry-run
#   ./start-tp3.sh [start|restart]   Build if needed, verify 3 ranks, and start the K3 service
#   ./start-tp3.sh status            Show K3 service status
#   ./start-tp3.sh stop [--forget]   Stop all 3 ranks (and optionally clear kept sessions)
#   ./start-tp3.sh forget            Clear kept sessions while stopped
set -euo pipefail
while [[ $# -gt 0 ]]; do
  case "$1" in
    help|-h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    dry-run|--dry-run) export DRY_RUN=1; shift ;;
    --install-cuda-13-5) export INSTALL_CUDA_135=1; shift ;;
    *) break ;;
  esac
done

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
K3_DIR="$ROOT_DIR/ds41f-3xgx10-switchless"
K3_SERVICE_SH="$K3_DIR/engine/server/service.sh"
K3_EXAMPLE_FLEET="$K3_DIR/fleet/k3-example.conf"

# Preserve explicit caller overrides before load_config reads scripts/local.sh.
CALLER_FLEET="${FLEET_FILE:-${FLEET:-}}"
CALLER_SLOTS="${SLOTS:-}"
CALLER_MAX_CTX="${MAX_CTX:-}"

# shellcheck source=scripts/common.sh
source "$ROOT_DIR/scripts/common.sh"
# shellcheck source=scripts/banner.sh
source "$ROOT_DIR/scripts/banner.sh"

# Load shared defaults (model, tokenizer, port, auth, vision) via config.sh, then switch to TP=3 K3.
TP_RANKS=4 load_config
export TP_RANKS=3 FABRIC_MODE=k3-mesh

# Do not let a TP=4 ~/fleet.conf from scripts/local.sh hijack TP=3.
if [[ -n "$CALLER_FLEET" ]]; then
  FLEET_FILE="$CALLER_FLEET"
elif [[ "${DRY_RUN:-0}" == 1 && ! -f "$HOME/fleet-tp3.conf" ]]; then
  FLEET_FILE="$K3_EXAMPLE_FLEET"
else
  FLEET_FILE="$HOME/fleet-tp3.conf"
fi

# K3 defaults (override via environment variables as needed).
SLOTS="${CALLER_SLOTS:-16}"
MAX_CTX="${CALLER_MAX_CTX:-1048576}"
: "${KV_BLOCKS:=32}"
: "${SESSION_GIB:=0.5}"
: "${PREFILL_ROWS:=16320}"
: "${WEAVE_ROWS:=8160}"
: "${RING_CAP:=16777216}"
: "${ENGRAM_CACHE:=512}"
: "${DISK_GIB:=32}"
: "${DRAFT1:=5}"
: "${COMPACT_SCALES:=1}"
: "${MIN_AVAIL_GIB:=100}"

ACTION="${1:-start}"
shift || true
case "$ACTION" in
  start|restart|status|stop|forget) ;;
  *) fail E_USAGE "Unknown argument '$ACTION'. Usage: $0 [start|restart|status|stop [--forget]|forget|dry-run]" ;;
esac

k3_fleet_get() {
  local key="$1"
  awk -F= -v k="$key" '$1 == k { sub(/^[^=]*=/, ""); sub(/[[:blank:]]*(#.*)?$/, ""); print; exit }' "$FLEET_FILE" 2>/dev/null || true
}

k3_expand_rank_path() {
  local raw="$1" r="$2"
  printf '%s\n' "${raw//\{rank\}/$r}"
}

ensure_k3_fleet_file() {
  [[ -f "$FLEET_FILE" ]] || fail E_FLEET "TP=3 fleet file not found: $FLEET_FILE. Copy $K3_EXAMPLE_FLEET to ~/fleet-tp3.conf and edit it for your 3 Sparks."
  local r
  for r in 0 1 2; do
    [[ -n "$(k3_fleet_get "RANK${r}_SSH")" ]] || fail E_FLEET "Missing RANK${r}_SSH in $FLEET_FILE."
  done
  if [[ "$FLEET_FILE" == "$K3_EXAMPLE_FLEET" ]] || grep -q '^RANK0_SSH=user@10\.0\.0\.10$' "$FLEET_FILE"; then
    fail E_FLEET "$FLEET_FILE still contains unedited example placeholders (user@10.0.0.10). Copy $K3_EXAMPLE_FLEET to ~/fleet-tp3.conf and configure your 3 nodes."
  fi
}

ensure_k3_built() {
  ensure_cuda_135
  local bin="${DSGB10_BIN:-$K3_DIR/engine/build/server/dsgb10_rank}"
  local fbin="${DSGB10_FRONT_BIN:-$ENGINE_DIR/frontend/target/release/dsfront}"
  local cache="$K3_DIR/engine/build/CMakeCache.txt"
  local cuda135_nvcc="${CUDA_135_NVCC:-/usr/local/cuda-13.5/bin/nvcc}"
  local need_eng=0 need_front=0 clear_cmake_cache=0
  if [[ "$REBUILD" == 1 || "${CUDA_135_JUST_INSTALLED:-0}" == 1 || ! -x "$bin" ]]; then
    need_eng=1
  elif [[ -n "$(find "$K3_DIR/engine" -maxdepth 3 -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' -o -name 'CMakeLists.txt' \) -newer "$bin" -print -quit 2>/dev/null)" ]]; then
    need_eng=1
  fi
  if [[ -f "$cache" && -x "$cuda135_nvcc" ]] && ! grep -qs "^CMAKE_CUDA_COMPILER:FILEPATH=${cuda135_nvcc}$" "$cache"; then
    need_eng=1
    clear_cmake_cache=1
  fi
  if [[ "$REBUILD" == 1 || ! -x "$fbin" ]]; then
    need_front=1
  elif [[ -n "$(find "$ENGINE_DIR/frontend/src" "$ENGINE_DIR/frontend/Cargo.toml" -type f -newer "$fbin" -print -quit 2>/dev/null)" ]]; then
    need_front=1
  fi
  if [[ "$need_eng" == 1 ]]; then
    if [[ "$clear_cmake_cache" == 1 ]]; then
      log "Switching K3 CMake CUDA compiler cache to CUDA 13.5..."
      rm -rf "$K3_DIR/engine/build/CMakeCache.txt" "$K3_DIR/engine/build/CMakeFiles"
    fi
    local cmake_args=(-S "$K3_DIR/engine" -B "$K3_DIR/engine/build" -DCMAKE_BUILD_TYPE=Release)
    if [[ -x "$cuda135_nvcc" ]]; then
      cmake_args+=(-DCMAKE_CUDA_COMPILER="$cuda135_nvcc")
    fi
    log "Building TP=3 K3 engine (ds41f-3xgx10-switchless/engine/build)..."
    cmake "${cmake_args[@]}"
    cmake --build "$K3_DIR/engine/build" -j"$(nproc)" --target dsgb10_rank dsw_convert dsw_verify dsw_patch
  fi
  if [[ "$need_front" == 1 ]]; then
    log "Building shared Rust frontend (dsfront)..."
    cargo build --release --manifest-path "$ENGINE_DIR/frontend/Cargo.toml"
  fi
  [[ -x "$bin" ]] || fail E_BUILD "TP=3 engine binary not found at $bin"
  [[ -x "$fbin" ]] || fail E_BUILD "Frontend binary not found at $fbin"
}

ensure_k3_cfmlp() {
  local src="$ENGINE_DIR/tools/stack4/cfmlp_cml.bin"
  [[ -f "$src" ]] || fail E_CONFIG "Missing confidence-gate weights: $src"
  local want_sha r host
  want_sha=$(sha256sum "$src" | awk '{print $1}')
  for r in 0 1 2; do
    if [[ "$r" == 0 ]]; then
      local local_dst="${CF_MLP_FILE/#\~/$HOME}"
      local got_sha=""
      [[ -f "$local_dst" ]] && got_sha=$(sha256sum "$local_dst" | awk '{print $1}')
      if [[ "$got_sha" != "$want_sha" ]]; then
        cp -f "$src" "${local_dst}.tmp" && mv -f "${local_dst}.tmp" "$local_dst"
      fi
    else
      host=$(k3_fleet_get "RANK${r}_SSH")
      local got_sha
      got_sha=$(ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$host" "sha256sum $CF_MLP_FILE 2>/dev/null | awk '{print \$1}'" || true)
      if [[ "$got_sha" != "$want_sha" ]]; then
        scp -q -o BatchMode=yes "$src" "$host:${CF_MLP_FILE}.tmp"
        ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$host" "mv -f ${CF_MLP_FILE}.tmp $CF_MLP_FILE"
      fi
    fi
  done
}

check_k3_nodes() {
  local r host wpath hpath epath info
  for r in 0 1 2; do
    host=$(k3_fleet_get "RANK${r}_SSH")
    wpath=$(k3_expand_rank_path "$(k3_fleet_get "RANK${r}_WEIGHTS")" "$r")
    hpath=$(k3_expand_rank_path "$(k3_fleet_get "RANK${r}_HASHMAP")" "$r")
    epath=$(k3_expand_rank_path "$(k3_fleet_get "RANK${r}_ENGRAM")" "$r")
    local cmd
    cmd="h=\$(hostname -s); kho=\$(grep -o 'kho=off' /proc/cmdline || echo MISSING); \
w=\$(test -f $wpath && echo ok || echo MISSING); \
e1=\$(test -f $epath/engram-l1-r${r}of3.bin && echo ok || echo MISSING); \
e14=\$(test -f $epath/engram-l14-r${r}of3.bin && echo ok || echo MISSING); \
hm=\$(test -f $hpath && echo ok || echo MISSING); \
printf '%s kho=%s weights=%s engram=%s/%s hashmap=%s\n' \"\$h\" \"\$kho\" \"\$w\" \"\$e1\" \"\$e14\" \"\$hm\""
    if [[ "$r" == 0 ]]; then
      info=$(bash -lc "$cmd") || fail E_SSH "Local rank 0 check failed."
    else
      info=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "$cmd") || fail E_SSH "Cannot reach rank $r ($host) over passwordless SSH."
    fi
    log "Rank $r ($host): $info"
    [[ "$info" != *"kho=MISSING"* ]] || fail E_KHO "Rank $r ($host) is missing kho=off in /proc/cmdline."
    if [[ "$info" == *"MISSING"* ]]; then
      fail E_WEIGHTS "Rank $r ($host) is missing converted TP=3 weights or 3-way Engram shards ($info). See ds41f-3xgx10-switchless/README.md."
    fi
  done
}

build_k3_service_env() {
  local addrs
  addrs=$(detect_listen_addrs)

  local eargs="--max-ctx $MAX_CTX --slots $SLOTS --kv-blocks $KV_BLOCKS --session-gib $SESSION_GIB"
  eargs+=" --prefill-rows $PREFILL_ROWS --weave-rows $WEAVE_ROWS --ring-cap $RING_CAP --engram-cache-mib $ENGRAM_CACHE --disk-gib $DISK_GIB"
  eargs+=" --setenv DSGB10_DRAFT1=$DRAFT1 --setenv DSGB10_WIDE=64 --setenv DSGB10_WIDE_COST=24,2.2,57,1.1"
  eargs+=" --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1"
  eargs+=" --setenv DSGB10_CF_MLP=$CF_MLP_FILE --setenv DSGB10_CF_ALPHA=1.0"
  eargs+=" --setenv DSGB10_CERT=1 --setenv DSGB10_CERT_DELTA=8.5"
  eargs+=" --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2"
  eargs+=" --setenv DSGB10_L2PF=${DSGB10_L2PF:-d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60/c3:plan=wqa+wqb+woa+wob+gate+sh13,u1=wqb,u2=wob,u3=wob,u4=sh13,w1=54,w4=22,p4=16,q4=gate,pr=32}"
  eargs+=" --setenv DSGB10_PF_TUNE=hc,small,down=2560"
  eargs+=" --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_DYN=5 --setenv DSGB10_DRAFT_MAXB=${DSGB10_DRAFT_MAXB:-4}"
  eargs+=" --setenv DSGB10_TOP2=1.5,0.2,1.3,1.1,0.05,3.5"
  eargs+=" --setenv DSGB10_REUSE_EXACT=1 --setenv DSGB10_HEADG=2 --setenv DSGB10_GATE_SEP=1"
  [[ "$COMPACT_SCALES" != 1 ]] || eargs+=" --setenv DSGB10_COMPACT_SCALES=1"
  if [[ "$GSAMPLE" != 0 ]]; then
    eargs+=" --setenv DSGB10_GSAMPLE=$GSAMPLE --setenv DSGB10_GCOUPLE=$GCOUPLE"
  fi
  if [[ "$COPY_DRAFTS" == 1 ]]; then
    eargs+=" --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_LOG=1 --setenv DSGB10_COPY_ENTER=32"
    eargs+=" --setenv DSGB10_COPY_SHARED=0 --setenv DSGB10_COPY_ROWS=64"
    eargs+=" --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2 --setenv DSGB10_BATCH_EXACT=1"
    eargs+=" --setenv DSGB10_EXACT_SOLO=${DSGB10_EXACT_SOLO:-136} --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1"
  fi
  if [[ "$ATTIC" == 0 || "$ATTIC" == off || "$ATTIC" == false ]]; then
    eargs+=" --setenv SPARK_ATTIC=0"
  else
    eargs+=" --setenv SPARK_ATTIC=1 --setenv SPARK_ATTIC_SOCK=$SPARK_ATTIC_SOCK --setenv SPARK_ATTIC_KEY_FILE=$SPARK_ATTIC_KEY_FILE"
  fi
  if [[ "$OEA" != off && -n "$OEA" ]]; then
    eargs+=" --setenv DSGB10_OEA=$OEA"
  else
    unset DSGB10_OEA || true
  fi
  if [[ "$NON_BOS_GUARD" == 1 ]]; then
    eargs+=" --setenv DSGB10_NON_BOS_GUARD=1"
  else
    unset DSGB10_NON_BOS_GUARD || true
  fi
  if [[ "$END_EARLY" == 1 ]]; then
    eargs+=" --setenv DSGB10_END_EARLY=1"
  else
    unset DSGB10_END_EARLY || true
  fi
  [[ -z "$ENGINE_EXTRA_ARGS" ]] || eargs+=" $ENGINE_EXTRA_ARGS"

  local fargs="--tokenizer $CHECKPOINT_DIR/tokenizer.json --encoding $ENCODING --model-name $MODEL_NAME"
  fargs+=" --max-tokens $MAX_TOKENS --table-sessions $TABLE_SESSIONS --table-tokens $TABLE_TOKENS"
  if [[ "$VISION" == 1 ]]; then
    fargs+=" --vision-addr $(vision_addr) --max-image-rows $VISION_MAX_ROWS --max-image-rows-in-flight $VISION_MAX_ROWS_IN_FLIGHT"
  fi
  [[ "$PREDICTION" != 1 ]] || fargs+=" --prediction"
  [[ "$THINKING" != 1 ]] || fargs+=" --thinking"
  [[ -z "$FRONT_EXTRA_ARGS" ]] || fargs+=" $FRONT_EXTRA_ARGS"

  SERVICE_ROOT=$(fleet_service_dir "$FLEET_FILE" "$HOME/dsgb10-k3/service")
  export FLEET="$FLEET_FILE"
  export DSGB10_BIN="${DSGB10_BIN:-$K3_DIR/engine/build/server/dsgb10_rank}"
  export DSGB10_FRONT_BIN="${DSGB10_FRONT_BIN:-$ENGINE_DIR/frontend/target/release/dsfront}"
  export DSGB10_ADDR="$addrs"
  export DSGB10_PORT="$PORT"
  [[ "$PORT" != 8888 ]] || export DSGB10_PROD=1
  export DSGB10_KEY_FILE="$API_KEY_FILE"
  export DSGB10_ENGINE_ARGS="$eargs"
  export DSGB10_FRONT_ARGS="$fargs"
  export MIN_AVAIL_GIB
}

# Handle stop/status/forget before banner/build/checks.
case "$ACTION" in
  status)
    [[ -f "$FLEET_FILE" ]] || fail E_FLEET "TP=3 fleet file not found: $FLEET_FILE"
    SERVICE_ROOT=$(fleet_service_dir "$FLEET_FILE" "$HOME/dsgb10-k3/service")
    export FLEET="$FLEET_FILE"
    "$K3_SERVICE_SH" status
    exit $?
    ;;
  stop)
    [[ -f "$FLEET_FILE" ]] || fail E_FLEET "TP=3 fleet file not found: $FLEET_FILE"
    SERVICE_ROOT=$(fleet_service_dir "$FLEET_FILE" "$HOME/dsgb10-k3/service")
    export FLEET="$FLEET_FILE"
    stop_vision_encoder || true
    exec "$K3_SERVICE_SH" stop "$@"
    ;;
  forget)
    [[ -f "$FLEET_FILE" ]] || fail E_FLEET "TP=3 fleet file not found: $FLEET_FILE"
    export FLEET="$FLEET_FILE"
    exec "$K3_SERVICE_SH" forget "$@"
    ;;
esac

banner
echo ""

build_k3_service_env

if [[ "$DRY_RUN" == 1 ]]; then
  log "DRY_RUN=1 — no changes made."
  printf '  TP_RANKS          = 3 (K3 direct full-mesh triangle)\n'
  printf '  FLEET_FILE        = %s\n' "$FLEET_FILE"
  printf '  SERVICE_ROOT      = %s\n' "$SERVICE_ROOT"
  printf '  DSGB10_BIN        = %s\n' "$DSGB10_BIN"
  printf '  DSGB10_FRONT_BIN  = %s\n' "$DSGB10_FRONT_BIN"
  for r in 0 1 2; do
    printf '  RANK%s             = %s (%s | next %s, %s)\n' "$r" \
      "$(k3_fleet_get "RANK${r}_NAME")" \
      "$(k3_fleet_get "RANK${r}_SSH")" \
      "$(k3_fleet_get "RANK${r}_NEXT_IP0")" \
      "$(k3_fleet_get "RANK${r}_NEXT_IP1")"
  done
  printf '  DERISKED          = %s (%s)\n' "$DERISKED" "$HF_REPO"
  printf '  MODEL_NAME        = %s\n' "$MODEL_NAME"
  printf '  CHECKPOINT_DIR    = %s\n' "$CHECKPOINT_DIR"
  printf '  DSGB10_ADDR       = %s\n' "$DSGB10_ADDR"
  printf '  DSGB10_PORT       = %s\n' "$DSGB10_PORT"
  printf '  DSGB10_KEY_FILE   = %s\n' "$DSGB10_KEY_FILE"
  printf '  DSGB10_FRONT_ARGS = %s\n' "$DSGB10_FRONT_ARGS"
  printf '  DSGB10_ENGINE_ARGS= %s\n' "$DSGB10_ENGINE_ARGS"
  if [[ "$VISION" == 1 ]]; then
    printf '  VISION            = %s (%s)\n' "$(vision_addr)" "${VISION_HOST:-rank 0}"
  fi
  exit 0
fi

ensure_k3_fleet_file
log "Starting TP=3 K3 $MODEL_NAME (DERISKED=$DERISKED, port=$PORT, auth=$API_KEY_FILE, fleet=$FLEET_FILE)..."
ensure_k3_built
check_k3_nodes
ensure_k3_cfmlp
check_vision_host

# Start and warm the vision side-encoder BEFORE dsgb10_rank claims unified memory, so NVRM's
# contiguous CUDA context allocation succeeds on unfragmented RAM.
if [[ "$ACTION" == restart ]]; then
  stop_vision_encoder || true
  "$K3_SERVICE_SH" stop
  start_vision_encoder
  if ! "$K3_SERVICE_SH" start; then
    stop_vision_encoder || true
    exit 1
  fi
elif ! service_dir_active "$SERVICE_ROOT"; then
  start_vision_encoder
  if ! "$K3_SERVICE_SH" start; then
    stop_vision_encoder || true
    exit 1
  fi
else
  "$K3_SERVICE_SH" start
  vision_is_running || start_vision_encoder
fi
"$K3_SERVICE_SH" status

if [[ "$SKIP_SMOKE" != 1 ]]; then
  run_smoke_test
fi

LAN_IP=$(primary_lan_addr)
log "Ready (TP=3 K3):"
log "  OpenAI    : http://${LAN_IP}:${PORT}/v1/chat/completions"
log "  Anthropic : http://${LAN_IP}:${PORT}/v1/messages"
log "  Metrics   : http://${LAN_IP}:${PORT}/metrics"
