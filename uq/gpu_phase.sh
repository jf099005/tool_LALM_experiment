# Sourced (not run) by the long local experiment runners that share the 4070 with the desktop
# (experiments/lowp_rounds/run_lowp_rounds.sh, experiments/enhancer_ab/run_ab.sh). Runs resumable commands as
# "phases" with GPU etiquette: a phase starts only when the GPU has no compute process and <1.5 GB
# used (two checks 60 s apart); a GPU process from outside our own units stops the running phase
# until the GPU is free again, then it is restarted (the command must resume where it left off).
#
# Set before calling phase:
#   PHASE_DIR    dir for status.log and each phase's <name>.log
#   PHASE_UNITS  regex of the systemd units whose GPU processes are ours,
#                e.g. 'lowp-run\.service|qwen3-llama\.service'
#   DEADLINE     optional, epoch seconds: no phase starts or keeps running past it
#   PHASE_TRIES  failed attempts (non-zero exit, not a pause) before giving up (default 10)
# Optional hook: define phase_failed <name>, called after each failed attempt.

log() { echo "$(date '+%F %T') $*" | tee -a "$PHASE_DIR/status.log"; }
left() {  # seconds until DEADLINE (effectively infinite without one)
    if [ -n "${DEADLINE:-}" ]; then echo $(( DEADLINE - $(date +%s) )); else echo 999999999; fi
}

foreign_gpu() {  # a GPU compute process not belonging to PHASE_UNITS
    local pid
    for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
        grep -qE "$PHASE_UNITS" "/proc/$pid/cgroup" 2>/dev/null || return 0
    done
    return 1
}
gpu_free() {
    [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)" -eq 0 ] &&
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1500 ]
}
wait_gpu() {  # returns 1 if the deadline passes while waiting
    local ok=0
    while [ $ok -lt 2 ]; do
        [ "$(left)" -le 0 ] && return 1
        if gpu_free; then ok=$((ok + 1)); else ok=0; log "GPU busy, waiting"; fi
        [ $ok -lt 2 ] && sleep 60
    done
    return 0
}

# supervise <name> <cleanup-cmd> -- <cmd...>: run cmd (own session) until it exits; stop it on a
# foreign GPU process (returns 2) or at the deadline (returns 3); else returns cmd's exit code.
supervise() {
    local name=$1 cleanup=$2; shift 3
    setsid nice -n 10 "$@" >> "$PHASE_DIR/$name.log" 2>&1 &
    local pid=$!
    while kill -0 $pid 2>/dev/null; do
        sleep 60
        local why=""
        foreign_gpu && why=foreign
        [ "$(left)" -le 0 ] && why=deadline
        if [ -n "$why" ]; then
            log "$name: stopping ($why)"
            kill -TERM -- -$pid 2>/dev/null; sleep 20; kill -KILL -- -$pid 2>/dev/null
            wait $pid 2>/dev/null; eval "$cleanup"
            [ $why = foreign ] && return 2 || return 3
        fi
    done
    wait $pid; local rc=$?
    eval "$cleanup"
    return $rc
}

# phase <name> <cleanup-cmd> -- <cmd...>: retry through foreign-GPU pauses and crashes.
# 0 = done, 1 = out of time or PHASE_TRIES failures.
phase() {
    local name=$1 cleanup=$2 tries=0; shift 3
    while true; do
        wait_gpu || return 1
        log "$name: start"
        supervise "$name" "$cleanup" -- "$@"; local rc=$?
        case $rc in
            0) log "$name: done"; return 0 ;;
            2) continue ;;
            3) return 1 ;;
            *) tries=$((tries + 1)); log "$name: failed rc=$rc (try $tries)"
               [ $tries -ge "${PHASE_TRIES:-10}" ] && return 1
               declare -F phase_failed >/dev/null && phase_failed "$name"
               sleep 60 ;;
        esac
    done
}

stop_llama() { systemctl --user stop qwen3-llama 2>/dev/null; sleep 3; }
