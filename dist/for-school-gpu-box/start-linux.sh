#!/usr/bin/env bash
# ────────────────────────────────────────────────────────────────────────
# click_to_rotate · InstantMesh remote — Linux/Mac startup
# ────────────────────────────────────────────────────────────────────────
# Activates the conda env, optionally exports the shared secret, and
# launches the FastAPI server with --warmup so the first user lift
# isn't a 5 GB weights download wait.
#
# Usage:
#   bash start-linux.sh
#   bash start-linux.sh --no-warmup        # skip pre-loading
#
# Env (optional):
#   INSTANTMESH_REMOTE_KEY   shared secret string (must match Mac side)
#   IMESH_PORT               default 8001
#   IMESH_CONDA_ENV          default "imesh"
# ────────────────────────────────────────────────────────────────────────
set -euo pipefail

CONDA_ENV="${IMESH_CONDA_ENV:-imesh}"
PORT="${IMESH_PORT:-8001}"
WARMUP="--warmup"
if [[ "${1:-}" == "--no-warmup" ]]; then
    WARMUP=""
fi

# Activate conda env
if [[ -z "${CONDA_DEFAULT_ENV:-}" || "$CONDA_DEFAULT_ENV" != "$CONDA_ENV" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi

echo "==> conda env:        $CONDA_DEFAULT_ENV"
echo "==> python:           $(which python)"
echo "==> port:             $PORT"
echo "==> warmup:           ${WARMUP:-disabled}"
if [[ -n "${INSTANTMESH_REMOTE_KEY:-}" ]]; then
    echo "==> shared secret:    set (via INSTANTMESH_REMOTE_KEY)"
else
    echo "==> shared secret:    not set (open endpoint — fine on a localhost-only tunnel)"
fi
echo

cd "$(dirname "$0")"
exec python instantmesh_server.py --port "$PORT" $WARMUP
