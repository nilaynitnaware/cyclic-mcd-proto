#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROTO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PROTO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/nlp-lab/miniconda3/envs/mcd_v2/bin/python}"
TOTAL_STEPS="${TOTAL_STEPS:-20000000}"
N_EVAL_EPISODES="${N_EVAL_EPISODES:-20}"
EVAL_FREQUENCY="${EVAL_FREQUENCY:-500000}"
EARLY_STOP_PATIENCE_STEPS="${EARLY_STOP_PATIENCE_STEPS:-1500000}"
EARLY_STOP_MIN_STEPS="${EARLY_STOP_MIN_STEPS:-5000000}"
SEED="${SEED:-42}"
RUN_CUDA_VERIFY="${RUN_CUDA_VERIFY:-1}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
PRINT_ONLY="${PRINT_ONLY:-0}"

CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-cyclic_mcd_proto/experiments/internal_ablations_10node}"
VERIFY_SAVE_DIR="${VERIFY_SAVE_DIR:-$CAMPAIGN_ROOT/cuda_verify/SEM1/baseline_k2}"

echo "python: $PYTHON_BIN"
echo "repo:   $REPO_ROOT"
echo "root:   $CAMPAIGN_ROOT"
echo "steps:  $TOTAL_STEPS"
echo "eval:   $N_EVAL_EPISODES"
echo "curve:  $EVAL_FREQUENCY"
echo "patn:   $EARLY_STOP_PATIENCE_STEPS"
echo "min:    $EARLY_STOP_MIN_STEPS"
echo "seed:   $SEED"
echo "print:  $PRINT_ONLY"

run_cmd() {
  if [[ "$PRINT_ONLY" == "1" ]]; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

if [[ "$RUN_CUDA_VERIFY" == "1" ]]; then
  echo
  echo "[1/19] CUDA verification smoke"
  run_cmd "$PYTHON_BIN" -m cyclic_mcd_proto.train_cyclic_mcd \
    --save-dir "$VERIFY_SAVE_DIR" \
    --campaign-name internal_ablations_10node \
    --condition-name baseline_k2 \
    --run-name cuda_verify \
    --sem-type SEM1 \
    --n-nodes 10 \
    --batch-size-per-context 16 \
    --episode-horizon 6 \
    --max-intervention-size 2 \
    --env-device cuda \
    --graph-state-backend batched \
    --vec-env-backend torch_batched \
    --require-cuda \
    --auto-gpu-scale \
    --total-steps 64 \
    --n-steps 16 \
    --batch-size 16 \
    --n-epochs 1 \
    --n-eval-episodes 2 \
    --n-eval-envs 2 \
    --seed "$SEED"
fi

echo
echo "[campaign] Internal ablations"
LAUNCHER_ARGS=(
  -m cyclic_mcd_proto.experiments.run_internal_ablations
  --python-bin "$PYTHON_BIN"
  --campaign-root "$CAMPAIGN_ROOT"
  --total-steps "$TOTAL_STEPS"
  --n-eval-episodes "$N_EVAL_EPISODES"
  --eval-frequency "$EVAL_FREQUENCY"
  --early-stop-patience-steps "$EARLY_STOP_PATIENCE_STEPS"
  --early-stop-min-steps "$EARLY_STOP_MIN_STEPS"
  --seed "$SEED"
)

if [[ "$SKIP_EXISTING" == "1" ]]; then
  LAUNCHER_ARGS+=(--skip-existing)
fi

run_cmd "$PYTHON_BIN" "${LAUNCHER_ARGS[@]}"

echo
echo "Done."
