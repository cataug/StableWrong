#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export SW_PYTHON="${SW_PYTHON:-/home/tahiti/Forensics/.venv/bin/python}"
export PYTHONPATH="$PWD/.compat:$PWD"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
mkdir -p LOGS STATS/V3 FIGURES/V3
PY="$SW_PYTHON"
[[ -x "$PY" ]] || { echo "Invalid SW_PYTHON: $PY"; exit 1; }
cmd="${1:-status}"; shift || true
wait_gpu() {
    export CUDA_VISIBLE_DEVICES=0
    local since=0 now free
    echo "Waiting for >=38000 MiB free for 60 consecutive seconds"
    while true; do
        free="$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
        now="$(date +%s)"
        if [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 38000 )); then
            (( since > 0 )) || since=$now
            echo "$(date) | free=$free MiB | idle=$((now-since))/60"
            (( now-since >= 60 )) && break
        else
            since=0
            echo "$(date) | free=$free MiB | waiting"
        fi
        sleep 5
    done
}
case "$cmd" in
 cpu)
    exec 9>STATS/V3/.setup.lock
    flock -n 9 || { echo "SWV3 setup already running"; exit 1; }
    export CUDA_VISIBLE_DEVICES=""
    "$PY" -u -m sw_final.main cpu "$@" 2>&1 | tee -a LOGS/SWV3_CPU.log
    ;;
 start)
    # CPU immediately, queue only after successful freeze/prepare.
    bash sw_final/run.sh cpu
    bash sw_final/run.sh queue
    ;;
 queue|discover|status|report|plot)
    if [[ "$cmd" == queue ]]; then
        exec 9>STATS/V3/.setup.lock
        flock -n 9 || { echo "SWV3 setup already running"; exit 1; }
    fi
    export CUDA_VISIBLE_DEVICES=""
    if [[ "$cmd" == plot && -n "${SW_PLOT_PYTHON:-}" ]]; then PY="$SW_PLOT_PYTHON"; fi
    "$PY" -u -m sw_final.main "$cmd" "$@"
    ;;
 gpu)
    model="${1:?model required}"
    wait_gpu
    export SW_PROFILE=quick SW_RUN="$PWD/runs/confirmatory_v3" SW_DYNAMIC_BATCH=1 SW_INITIAL_BATCH=4 SW_RESERVE_GIB=3
    [[ -f stablewrong/adaptive.py ]] || { echo "Existing adaptive.py missing"; exit 1; }
    case "$model" in gemma3_12b) export SW_MAX_BATCH=64;; *) export SW_MAX_BATCH=128;; esac
    bash run.sh generate --model "$model" 2>&1 | tee -a "LOGS/SWV3_CONFIRM_${model}.log"
    ;;
 confirm)
    export CUDA_VISIBLE_DEVICES=""
    "$PY" -u -m sw_final.main confirm 2>&1 | tee -a LOGS/SWV3_CONFIRM_CPU.log
    ;;
 judge)
    name="${1:?judge required}"
    wait_gpu
    export SW_INITIAL_BATCH=4 SW_RESERVE_GIB=3
    "$PY" -u -m sw_final.main judge "$name" 2>&1 | tee -a "LOGS/SWV3_AUDIT_${name}.log"
    ;;
 audit)
    export CUDA_VISIBLE_DEVICES=""
    "$PY" -u -m sw_final.main audit 2>&1 | tee -a LOGS/SWV3_AUDIT_CPU.log
    ;;
 *) echo "start | cpu | queue | discover | status | report | plot"; exit 2;;
esac
