#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROTO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PROTO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/nlp-lab/miniconda3/envs/mcd_v2/bin/python}"
BENCH_ROOT="${BENCH_ROOT:-cyclic_mcd_proto/experiments/bench_uppertri_n5_gpu_grid}"
TOTAL_STEPS="${TOTAL_STEPS:-1002240}"
EVAL_FREQUENCY="${EVAL_FREQUENCY:-501120}"
EARLY_STOP_MIN_STEPS="${EARLY_STOP_MIN_STEPS:-1002241}"
EARLY_STOP_PATIENCE_STEPS="${EARLY_STOP_PATIENCE_STEPS:-501120}"
SEED="${SEED:-42}"
GPU_SAMPLE_SECS="${GPU_SAMPLE_SECS:-5}"
CPU_SAMPLE_SECS="${CPU_SAMPLE_SECS:-5}"

mkdir -p "$BENCH_ROOT"

for N_ENVS in 8 16 32; do
  for BPC in 64 128; do
    RUN_DIR="$BENCH_ROOT/nenvs_${N_ENVS}_bpc_${BPC}"
    mkdir -p "$RUN_DIR"

    echo "=== benchmark n_envs=$N_ENVS batch_size_per_context=$BPC ==="

    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l "$GPU_SAMPLE_SECS" > "$RUN_DIR/gpu_stats.csv" &
    GPU_MON_PID=$!

    START_TS="$(date +%s)"
    "$PYTHON_BIN" -m cyclic_mcd_proto.train_cyclic_mcd \
      --save-dir "$RUN_DIR/run" \
      --campaign-name bench_uppertri_n5_gpu_grid \
      --condition-name "nenvs_${N_ENVS}_bpc_${BPC}" \
      --run-name "sem1_seed${SEED}" \
      --sem-type SEM1 \
      --n-nodes 5 \
      --batch-size-per-context "$BPC" \
      --episode-horizon 90 \
      --max-intervention-size 2 \
      --support-threshold-tau 0.1 \
      --env-device cuda \
      --graph-state-backend batched \
      --vec-env-backend torch_batched \
      --belief-state-type adjacency_only \
      --initial-belief-mode sem_covariance_support_upper_tri \
      --total-steps "$TOTAL_STEPS" \
      --n-envs "$N_ENVS" \
      --n-steps 360 \
      --batch-size 480 \
      --n-eval-episodes 20 \
      --eval-frequency "$EVAL_FREQUENCY" \
      --early-stop-patience-steps "$EARLY_STOP_PATIENCE_STEPS" \
      --early-stop-min-steps "$EARLY_STOP_MIN_STEPS" \
      --n-eval-envs "$N_ENVS" \
      --lambda-dshd-progress 0.005 \
      --intervention-reward-zero-after-step 60 \
      --seed "$SEED" \
      --require-cuda \
      > "$RUN_DIR/train.log" 2>&1 &
    TRAIN_PID=$!

    (
      while kill -0 "$TRAIN_PID" 2>/dev/null; do
        ps -p "$TRAIN_PID" -o pid=,%cpu=,%mem=,etime= >> "$RUN_DIR/cpu_stats.csv"
        sleep "$CPU_SAMPLE_SECS"
      done
    ) &
    CPU_MON_PID=$!

    wait "$TRAIN_PID"
    END_TS="$(date +%s)"

    kill "$GPU_MON_PID" "$CPU_MON_PID" 2>/dev/null || true
    wait "$GPU_MON_PID" "$CPU_MON_PID" 2>/dev/null || true

    LAST_FPS="$(rg -o 'fps[[:space:]]+\\|[[:space:]]+[0-9]+' "$RUN_DIR/train.log" | tail -n 1 | awk '{print $NF}')"
    AVG_GPU="$(awk -F, 'NF>=2 {sum+=$2; n+=1} END {if (n>0) printf "%.2f", sum/n; else print "nan"}' "$RUN_DIR/gpu_stats.csv")"
    AVG_CPU="$(awk '{sum+=$2; n+=1} END {if (n>0) printf "%.2f", sum/n; else print "nan"}' "$RUN_DIR/cpu_stats.csv")"
    ELAPSED="$((END_TS - START_TS))"

    {
      echo "n_envs=$N_ENVS"
      echo "batch_size_per_context=$BPC"
      echo "total_steps=$TOTAL_STEPS"
      echo "elapsed_seconds=$ELAPSED"
      echo "last_reported_fps=${LAST_FPS:-nan}"
      echo "avg_gpu_util_percent=$AVG_GPU"
      echo "avg_cpu_percent=$AVG_CPU"
    } > "$RUN_DIR/summary.txt"

    cat "$RUN_DIR/summary.txt"
  done
done
