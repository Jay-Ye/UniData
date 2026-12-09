# Docker environment

A deps-only image: the repo is bind-mounted at runtime, so pulling new code never
requires a rebuild — only bumping `requirements.txt` / the torch pins does.
Useful for spreading a multi-machine conversion (`convert.py ... --shards A-B`)
across hosts without a Python environment.

## Requirements on each machine

- docker
- the raw/output roots mounted at the same paths on every machine; pass them in
  `UNIDATA_DATA` (space-separated)
- this repo cloned anywhere

## Usage

`docker/run.sh` wraps `docker run` and builds the image on first use:

```bash
# exactly the host command, prefixed with docker/run.sh
export UNIDATA_DATA=/data
docker/run.sh python scripts/convert.py egodex /data/raw/egodex /data/out/egodex \
    96 --shards 0-31 --video-files-size-in-mb 1 --downsample-ratio 3

docker/run.sh python scripts/aggregate_shards.py <out_base> --dest <dir>
docker/run.sh bash                # interactive shell in the env
```

The repo and data roots are mounted at their **host paths**, and the container
runs as **your uid** — output files on NFS are owned by you, and the absolute
paths baked into `<out_base>/discover_cache` pickles stay valid in and out of
the container. Script env knobs (`CONVERT_LANE`, `ENC_THREADS`,
`UNIDATA_DISCOVER_CACHE_DIR`, ...) are forwarded automatically:

```bash
CONVERT_LANE=encode docker/run.sh python scripts/convert.py ...
```

Several data roots (space-separated) and a custom image tag:

```bash
UNIDATA_DATA="/data /mnt/other-nfs" docker/run.sh ...
UNIDATA_IMAGE=unidata:v2 docker/run.sh ...
```

## Building / distributing the image

```bash
docker build -t unidata docker/                  # explicit build
docker save unidata | ssh other-host docker load # ship without a registry
```

Versions in `requirements.txt` (+ the torch pins in the `Dockerfile`) mirror the
known-good environment: lerobot 0.4.4 stock from PyPI, pyav 15.1 (its
wheel bundles ffmpeg **with libsvtav1**, which the ENCODE lane needs), CPU-only
torch.
