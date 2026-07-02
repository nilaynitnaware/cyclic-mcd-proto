#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROTO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PROTO_ROOT/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home/nlp-lab/miniconda3/envs/mcd_v2/bin/python}"
SEED="${SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
PRINT_ONLY="${PRINT_ONLY:-0}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-cyclic_mcd_proto/experiments/covariance_init_adjacency_upper_tri_h90}"

echo "python: $PYTHON_BIN"
echo "repo:   $REPO_ROOT"
echo "root:   $CAMPAIGN_ROOT"
echo "seed:   $SEED"
echo "H:      90"
echo "n_envs: 8"
echo "n_steps:360"
echo "batch:  320"
echo "eval:   1002240"
echo "min:    10022400"
echo "patn:   3006720"
echo "max:    30067200"
echo "print:  $PRINT_ONLY"

LAUNCHER_ARGS=(
  -m cyclic_mcd_proto.experiments.run_covariance_init_adjacency_upper_tri
  --python-bin "$PYTHON_BIN"
  --campaign-root "$CAMPAIGN_ROOT"
  --seed "$SEED"
)

if [[ "$SKIP_EXISTING" == "1" ]]; then
  LAUNCHER_ARGS+=(--skip-existing)
fi

if [[ "$PRINT_ONLY" == "1" ]]; then
  LAUNCHER_ARGS+=(--print-only)
fi

"$PYTHON_BIN" "${LAUNCHER_ARGS[@]}"
