#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/nlp-lab/miniconda3/envs/mcd_v2/bin/python}"
if [ "$#" -gt 0 ]; then
  OUT_DIR="$1"
  shift
else
  OUT_DIR="/tmp/cyclic_mcd_proto_bench_20k"
fi
LOG_FILE="$OUT_DIR/train.log"
EXTRA_ARGS=("$@")

mkdir -p "$OUT_DIR"

echo "Running 20k benchmark..."
echo "python: $PYTHON_BIN"
echo "output: $OUT_DIR"

/usr/bin/time -f 'ELAPSED_SEC=%e' \
  "$PYTHON_BIN" -m cyclic_mcd_proto.train_cyclic_mcd \
  --save-dir "$OUT_DIR" \
  --sem-type SEM1 \
  --n-nodes 5 \
  --batch-size-per-context 256 \
  --episode-horizon 20 \
  --max-intervention-size 2 \
  --env-device cuda \
  --total-steps 20000 \
  --n-steps 128 \
  --batch-size 512 \
  --n-epochs 8 \
  --n-envs 1 \
  --n-eval-episodes 20 \
  --n-eval-envs 8 \
  --seed 42 \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "$LOG_FILE"

echo
echo "Benchmark summary:"
"$PYTHON_BIN" "$SCRIPT_DIR/parse_time.py" --log "$LOG_FILE"
