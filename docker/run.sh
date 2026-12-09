#!/usr/bin/env bash
# Run any UniData command inside the Docker environment:
#
#   docker/run.sh python scripts/convert.py egodex RAW OUT 96 --shards 0-31 ...
#   docker/run.sh python scripts/aggregate_shards.py OUT --dest DIR
#   docker/run.sh bash                       # interactive shell
#
# The repo and the data roots are bind-mounted at their HOST paths, so every
# command/path works identically in and out of the container -- including the
# absolute source paths inside <out_base>/discover_cache pickles.
#
# Env:
#   UNIDATA_IMAGE   image tag             (default unidata:latest; built lazily)
#   UNIDATA_DATA    space-separated data roots to mount (required)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${UNIDATA_IMAGE:-unidata:latest}"
DATA_MOUNTS="${UNIDATA_DATA:?set UNIDATA_DATA to the data root(s) to mount}"

docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -t "$IMAGE" "$REPO/docker"

MOUNTS=(-v "$REPO:$REPO")
for d in $DATA_MOUNTS; do
  [ -e "$d" ] || { echo "run.sh: data root $d does not exist on this host" >&2; exit 1; }
  MOUNTS+=(-v "$d:$d")
done

# Forward the knobs the conversion scripts read from the environment.
ENVS=()
for v in CONVERT_LANE ENC_THREADS SVT_LOG DEBUG AGG_ALLOW_PARTIAL \
         PT_GATE_SAMPLES PT_GATE_MAX_GOP \
         UNIDATA_DISCOVER_CACHE_DIR UNIDATA_DISCOVER_REFRESH \
         OPENCV_FFMPEG_LOGLEVEL \
         HF_TOKEN HF_HUB_OFFLINE; do
  [ -n "${!v:-}" ] && ENVS+=(-e "$v=${!v}")
done

# Hub credentials for downloaders (process_tasks.py): container HOME is /tmp, so
# mount the host's HF cache (token + hub cache) where the hub will look for it.
if [ -d "$HOME/.cache/huggingface" ]; then
  MOUNTS+=(-v "$HOME/.cache/huggingface:/tmp/.cache/huggingface")
fi

TTY=(); [ -t 0 ] && [ -t 1 ] && TTY=(-it)
# --user: files written to NFS belong to you, not root. HOME=/tmp: writable
# cache dir for that uid inside the container. USER/LOGNAME: our uid has no
# passwd entry in the container, so getpass.getuser() (in lerobot's import
# chain) must find the name in the environment. --init: reap the worker tree
# and make Ctrl-C kill it cleanly. --ipc=host: don't cap shared memory.
exec docker run --rm --init --ipc=host \
  --user "$(id -u):$(id -g)" --hostname "$(hostname)" \
  -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e PYTHONPATH="$REPO" \
  ${TTY[@]+"${TTY[@]}"} ${ENVS[@]+"${ENVS[@]}"} \
  "${MOUNTS[@]}" -w "$REPO" "$IMAGE" "$@"
