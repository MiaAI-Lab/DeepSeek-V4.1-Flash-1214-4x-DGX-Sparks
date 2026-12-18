#!/bin/bash
# Run the engine on all three boxes: ranks 1-2 detached on the workers, rank 0 here in the foreground
# (docs/engine.md). Every rank gets the same arguments. The boxes and their directories come from the
# fleet file (FLEET=FILE, required), which is installed beside the engine as fleet.conf
# on every box. Logs: LOG_DIR/dsgb10_rank.<rank>.log on each box (~/dsgb10/logs here); the workers' log
# tails are printed at the end.
#   engine/server/run4.sh --mode prefill --inject            # TIMEOUT=seconds (default 3600)
#   engine/server/run4.sh stop                               # stop every rank (rank 0 first)
#   WRAP="nsys profile ..." engine/server/run4.sh ...        # rank 0 under a wrapper (a profiler);
#                                                            # WRAP_RANK=r wraps rank r instead
# Runs take the ring lock (the fleet's RING_LOCK on rank 0, /data/dsgb10/ring.lock here; who holds it:
# ring.owner) and wait for it up to LOCK_WAIT seconds (default 7200): a second run would kill the first
# one's ranks and overwrite its binaries. Set OWNER to say who is running. The service lends the ring to
# a run that waits, once it has had no request for DSGB10_YIELD_IDLE_S (600 s by default; production
# 120 s) (ringlock.sh; docs/engine.md, "Borrowing the ring"), and takes it back as soon as requests
# wait: the run is preempted (its ranks stopped; exit 76) unless PREEMPT=0. Other big GPU jobs take the
# lock with ring.sh.
set -u
NAME=dsgb10_rank
BIN=${BIN:-$(dirname "$0")/../build/server/$NAME}
T=${TIMEOUT:-3600}
. "$(dirname "$0")/ringlock.sh"  # the fleet file (fleet.sh) and the ring lock
WS=("${FLEET_WORKERS[@]}")  # ranks 1..kRanks-1
# the binaries' and the logs' directories as written, for the workers' shells (a leading ~/ is theirs);
# here, expanded
BD=$FLEET_BIN_DIR LD=$FLEET_LOG_DIR
LBD=$(fleet_local "$BD") LLD=$(fleet_local "$LD")
reap() {  # wait up to $1 s for the ranks to exit by themselves, then pkill, 10 s more, then kill -9
  echo "for i in \$(seq $((2 * $1))); do pgrep -x $NAME > /dev/null || exit 0; sleep 0.5; done; pkill -x $NAME; for i in \$(seq 20); do pgrep -x $NAME > /dev/null || exit 0; sleep 0.5; done; pkill -9 -x $NAME"
}
if [ "${1:-}" = stop ]; then
  # the service's ranks are its supervisor's to stop (service.sh stop), not a job's
  if grep -q "^[0-9-]* [0-9:]* pid [0-9]* service: " "$RING_OWNER" 2> /dev/null && ! flock -n "$LOCK" true; then
    echo "run4.sh: the service holds the ring ($(cat "$RING_OWNER")): its ranks are not a job's to stop" >&2
    exit 1
  fi
  # Rank 0 first: a server on SIGTERM ends the request in flight and stops the other ranks (kCmdStop),
  # and all three leave the ring together. A worker killed first fails the others in the middle of that
  # (they leave the ring, exit 3). Then whatever is left.
  pkill -x $NAME
  bash -c "$(reap 30)"
  for w in "${WS[@]}"; do
    ssh "$w" "$(reap 10)" &
  done
  wait
  exit 0
fi
ring_take "run4.sh $*" || exit 75
[ "$RING_NESTED" = 1 ] || echo "$(date '+%F %T') pid $$ ${OWNER:-?}: run4.sh $*" > "$RING_OWNER"
ARGS=$(fleet_args "$@")
WR=${WRAP_RANK:-0}
wrap() { [ "$WR" = "$1" ] && echo "${WRAP:-}"; }
start() {  # host rank; a worker's timeout is a minute longer, so that rank 0's stops it (a server: cleanly)
  ssh "$1" "pkill -x $NAME; mkdir -p $LD; setsid nohup timeout $((T + 60)) $(wrap $2) $BD/$NAME --rank $2 $ARGS > $LD/$NAME.$2.log 2>&1 < /dev/null &"
}
run() {  # the run, under ring_run: stopped (exit 76) if the service takes the ring back
  # Stray ranks of an earlier job go first: workers outlive a failed rank 0 by up to their connect
  # timeout, and a copy onto their running binary fails ("text busy"), which left the workers running
  # the old binary with the new arguments.
  bash -c "$(reap 0)" &
  for w in "${WS[@]}"; do
    ssh "$w" "mkdir -p $BD $LD; $(reap 0)" &
  done
  wait
  # the model files' page cache goes too: CUDA on GB10 allocates only from free pages (tools/evict_cache.py)
  EVICT=$(dirname "$0")/tools/evict_cache.py
  bash -c "python3 '$EVICT' $(fleet_model_files 0)" &
  r=1
  for w in "${WS[@]}"; do
    ssh "$w" "python3 - $(fleet_model_files $r)" < "$EVICT" &
    r=$((r + 1))
  done
  wait
  # copies under a temporary name, then renamed (a rename works even onto a busy file); any failure
  # stops. The fleet file goes beside the binary on every box, where the engine reads it.
  mkdir -p "$LBD" "$LLD"
  cp "$BIN" "$LBD/$NAME.new" && cp "$FLEET" "$LBD/fleet.conf.new" &&
    mv -f "$LBD/$NAME.new" "$LBD/$NAME" && mv -f "$LBD/fleet.conf.new" "$LBD/fleet.conf" ||
    { echo "run4.sh: copying the binary failed here" >&2; exit 1; }
  for w in "${WS[@]}"; do
    scp -q "$BIN" "$w:$(fleet_rel "$BD")/$NAME.new" &&
      ssh "$w" "cat > $BD/fleet.conf.new && mv -f $BD/$NAME.new $BD/$NAME && mv -f $BD/fleet.conf.new $BD/fleet.conf" < "$FLEET" ||
      { echo "run4.sh: copying the binary to $w failed" >&2; exit 1; }
  done
  r=1
  for w in "${WS[@]}"; do
    start "$w" "$r"
    r=$((r + 1))
  done
  timeout "$T" $(wrap 0) "$LBD/$NAME" --rank 0 "$@" 2>&1 | tee "$LLD/$NAME.0.log"
  rc=${PIPESTATUS[0]}
  sleep 2
  r=1
  for w in "${WS[@]}"; do
    rn=$(fleet_get "RANK${r}_NAME")
    echo "--- rank $r (${rn:-$w})"; ssh "$w" "tail -n 3 $LD/$NAME.$r.log"
    r=$((r + 1))
  done
  exit "$rc"
}
ring_run run "$@"
