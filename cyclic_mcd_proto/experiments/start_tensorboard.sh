#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROTO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PROTO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/nlp-lab/miniconda3/envs/mcd_v2/bin/python}"
LOGDIR="${LOGDIR:-cyclic_mcd_proto/experiments/covariance_init_adjacency_upper_tri_h30_n5_b480}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-6006}"
export PYTHONPATH="$SCRIPT_DIR/tensorboard_compat${PYTHONPATH:+:$PYTHONPATH}"

echo "python: $PYTHON_BIN"
echo "logdir: $LOGDIR"
echo "url:    http://$HOST:$PORT"
echo
echo "Starting TensorBoard..."

exec "$PYTHON_BIN" -m tensorboard.main \
  --logdir "$LOGDIR" \
  --host "$HOST" \
  --port "$PORT"
