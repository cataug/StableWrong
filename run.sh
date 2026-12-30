#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Respect active env / explicit Python; no automatic creation of another environment.
PY="${SW_PYTHON:-python}"
PROFILE="${SW_PROFILE:-pilot}"
RUN="${SW_RUN:-runs/$PROFILE}"
CONFIG="${SW_CONFIG:-configs/experiment.json}"
CMD="${1:-help}"; shift || true
base=("$PY" -m stablewrong.cli --run "$RUN" --profile "$PROFILE" --config "$CONFIG")
case "$CMD" in
 prepare) "${base[@]}" prepare "$@";;
 generate|verify|semantic|analyze|status|export) "${base[@]}" "$CMD" "$@";;
 online-generate) "${base[@]}" --online generate "$@";;
 online-semantic) "${base[@]}" --online semantic "$@";;
 all)
   if [[ ! -s "$RUN/config_snapshot.json" ]]; then "${base[@]}" prepare "$@"; fi
   "${base[@]}" generate
   "${base[@]}" verify
   "${base[@]}" semantic
   "${base[@]}" analyze
   ;;
 mock)
   export SW_RUN="${SW_MOCK_RUN:-runs/mock}"
   base=("$PY" -m stablewrong.cli --run "$SW_RUN" --profile smoke --config "$CONFIG")
   "${base[@]}" --mock prepare
   "${base[@]}" generate
   "${base[@]}" verify
   "${base[@]}" semantic
   "${base[@]}" analyze
   ;;
 check)
   "$PY" -c 'import torch, transformers, datasets; print("torch:",torch.__version__,"CUDA:",torch.cuda.is_available(),"transformers:",transformers.__version__,"datasets:",datasets.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO CUDA")'
   ;;
 *) echo "prepare | generate | verify | semantic | analyze | status --watch 5 | export | all | mock | check | online-generate | online-semantic";;
esac
