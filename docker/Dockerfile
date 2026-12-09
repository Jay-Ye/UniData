# syntax=docker/dockerfile:1
# Deps-only image for UniData conversion.
# The repo is bind-mounted at runtime by docker/run.sh (the scripts bootstrap
# sys.path themselves), so code changes never require a rebuild -- only a
# dependency bump does.
#
#   docker build -t unidata docker/          # or let docker/run.sh do it lazily
FROM python:3.11-slim

# ffmpeg: shared libs dlopen'd by torchcodec (lerobot dep; the ENCODE lane itself
#   uses pyav's own bundled ffmpeg+SVT-AV1, not this one)
# libgl1 + libglib2.0-0: opencv runtime
# gcc + libc6-dev: evdev (lerobot -> pynput dep) is an sdist compiling against
#   linux/input.h
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg libgl1 libglib2.0-0 gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

# CPU-only torch stack FIRST so lerobot's torch requirement is already satisfied
# and pip never pulls the multi-GB CUDA wheels (conversion is CPU-only).
RUN pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 \
      --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Same defaults the scripts set; harmless duplication, helps ad-hoc shells too.
ENV HF_HUB_OFFLINE=1 \
    HDF5_USE_FILE_LOCKING=FALSE \
    HF_DATASETS_DISABLE_PROGRESS_BARS=TRUE
