#!/usr/bin/env bash
set -euo pipefail

cd /home/tahiti/StableWrong

export SW_PYTHON=/home/tahiti/Forensics/.venv/bin/python
export PYTHONPATH="$PWD/.compat"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SW_PROFILE=full

echo "========== STABLEWRONG FULL =========="
echo "Preparing dataset..."

bash run.sh prepare --dataset-offline

echo "========== WAITING FOR GPU =========="

exec 9>"$HOME/.acl_gpu_queue.lock"

FREE_SINCE=0

while true; do

    FREE=$(nvidia-smi -i 0 \
        --query-gpu=memory.free \
        --format=csv,noheader,nounits)

    PROCS=$(nvidia-smi -i 0 \
        --query-compute-apps=pid \
        --format=csv,noheader,nounits)

    NOW=$(date +%s)

    if [[ "$FREE" =~ ^[0-9]+$ ]] &&
       [ "$FREE" -ge 38000 ] &&
       [ -z "$PROCS" ] &&
       flock -n 9; then

        if [ "$FREE_SINCE" -eq 0 ]; then
            FREE_SINCE=$NOW
        fi

        IDLE=$((NOW - FREE_SINCE))

        echo "$(date '+%F %T') | FREE=${FREE} MiB | IDLE=${IDLE}/60 sec"

        if [ "$IDLE" -ge 60 ]; then
            echo "========== GPU READY =========="
            break
        fi

    else

        flock -u 9
        FREE_SINCE=0

        echo "$(date '+%F %T') | FREE=${FREE} MiB | WAITING | IDLE RESET"

    fi

    sleep 5
done

echo "========== FULL GENERATION =========="
bash run.sh generate

echo "========== VERIFICATION =========="
bash run.sh verify

echo "========== SEMANTIC ANALYSIS =========="
bash run.sh online-semantic

echo "========== FINAL ANALYSIS =========="
bash run.sh analyze

echo "========== FULL COMPLETED =========="
date
