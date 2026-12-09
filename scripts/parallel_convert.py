"""Sharded parallel conversion of a large dataset -> N independent LeRobot v3
shard datasets. Conversion is faithful (raw columns + per-dim names); mapping
features to state / action / vision modalities is left to the training code.

    parallel_convert.py <egodex|egoverse|agibotworld|humanoideveryday> <raw> <out_base> <n_shards>

`discover()` + `dataset_info()` run ONCE in the parent (a 64k/338k/47k-ref scan is
far too slow to repeat per worker). Each worker gets a CONTIGUOUS episode slice
(sizes differ by <=1), so aggregating the shards in order preserves discover()'s
episode order in the merged dataset; plus the shared schema. Every converter has a
STATIC schema (declared, never inferred from episode 0), so each worker's fresh
converter instance is self-sufficient -- nothing is propagated from the parent and
all shards are byte-for-byte schema-identical => concat-compatible."""
from __future__ import annotations
import hashlib
import json
import multiprocessing as mp
import os, sys, threading, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import numpy as np
from unidata.schema import naming

# cv2 parallelizes each resize over ALL cores by default; with one worker per core
# (downsample lane) that oversubscribes the box ~5x and starves the SVT encoder
# threads past lerobot's 120s finish_episode join -- which silently drops the
# episode's video stats and poisons the shard's metadata buffer. One core each.
cv2.setNumThreads(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for _common
from _common import (
    CONV, add_repo_to_path, make_converter, parse_dataset_key,
)
from unidata.discover_cache import cached_discover

add_repo_to_path()
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # h5py file locks stall on NFS
os.environ.setdefault("SVT_LOG", "1")  # silence SVT-AV1 per-encode banner spam
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "TRUE")  # keep lane logs readable

ENC_THREADS = int(os.environ.get("ENC_THREADS", "2"))  # SVT lp threads per camera encoder
FPS_TOL = 0.02  # copy mode: 2% relative fps tolerance for the per-episode guard

# Written by _worker AFTER writer.finalize() succeeds; its presence marks a shard
# COMPLETE (lerobot rewrites meta/info.json on every save_episode, so info.json alone
# cannot distinguish a finished shard from one whose worker died mid-run).
FINALIZED_MARK = "unidata_finalized.json"


def shard_dir(out_base, i, n):
    """out_base/shard-<i>, zero-padded to a width fixed by the GLOBAL shard count so
    aggregate_shards' lexicographic sort stays == numeric order for any n (>=100 too)."""
    return f"{out_base}/shard-{i:0{max(2, len(str(n - 1)))}d}"


def shard_finalized(out_base, i, n):
    return os.path.exists(os.path.join(shard_dir(out_base, i, n), "meta", FINALIZED_MARK))

# Shared episode counter for GLOBAL progress
_PROGRESS = None


def _init_worker(counter):
    global _PROGRESS
    _PROGRESS = counter


# ---- optional video downsampling (encode lane only) -------------------------
# ``downsample_ratio`` r stores each camera's video at original H,W // r and rescales
# the paired intrinsics by the ACTUAL per-axis resize factor. 

def _downsampled_hw(h, w, ratio):
    """Target (even) height/width for a downsample ratio -- yuv420p needs even dims."""
    nh, nw = max(2, round(h / ratio)), max(2, round(w / ratio))
    return nh - nh % 2, nw - nw % 2


def _warn_indivisible_downsample(key, features, ratio):
    """Warn (once, in the parent) for any video feature whose native H or W is not an
    exact multiple of ``ratio`` -- the stored dim is then rounded to the nearest even
    value, so the real resize factor (and rescaled intrinsics) drift slightly from 1/r."""
    import warnings
    for k, f in features.items():
        if f.get("dtype") != "video":
            continue
        h, w = f["shape"][0], f["shape"][1]
        nh, nw = _downsampled_hw(h, w, ratio)
        off = [f"{ax} {s}/{ratio}={s / ratio:g}->{ns}"
               for ax, s, ns in (("H", h, nh), ("W", w, nw)) if abs(s / ratio - ns) > 1e-6]
        if off:
            warnings.warn(
                f"[{key}] {k}: native {h}x{w} not evenly divisible by downsample_ratio {ratio} "
                f"({'; '.join(off)}); stored at {nh}x{nw} and intrinsics rescaled by the ACTUAL "
                f"factor (dims forced even for yuv420p).", RuntimeWarning, stacklevel=2)


def _downsample_video_features(features, ratio):
    """``features`` with every video feature's H,W divided by ``ratio`` (for the writer)."""
    out = dict(features)
    for k, f in features.items():
        if f.get("dtype") == "video":
            nh, nw = _downsampled_hw(f["shape"][0], f["shape"][1], ratio)
            out[k] = {**f, "shape": (nh, nw, 3)}
    return out


def _make_downsampler(native_features, ratio):
    """Per-frame transform: resize each image (INTER_AREA) + scale its paired intrinsics
    by the actual per-axis resize factor. Keys are matched by the ``images.<cam>`` /
    ``intrinsics.<cam>`` naming convention."""


    targets = {k: (f["shape"][0], f["shape"][1], *_downsampled_hw(f["shape"][0], f["shape"][1], ratio))
               for k, f in native_features.items() if f.get("dtype") == "video"}
    pairs = {k: naming.image_key(k.split(".intrinsics.", 1)[1])
             for k in native_features if ".intrinsics." in k}
    pairs = {ik: imk for ik, imk in pairs.items() if imk in targets}

    def transform(fr):
        for k, (_oh, _ow, nh, nw) in targets.items():
            if k in fr:
                fr[k] = cv2.resize(np.ascontiguousarray(fr[k]), (nw, nh), interpolation=cv2.INTER_AREA)
        for ik, imk in pairs.items():
            if ik in fr:
                oh, ow, nh, nw = targets[imk]
                K = np.asarray(fr[ik], np.float32).reshape(3, 3).copy()
                K[0, :] *= nw / ow    # fx, cx  (x-axis scale)
                K[1, :] *= nh / oh    # fy, cy  (y-axis scale)
                fr[ik] = K
        return fr
    return transform


def _encode_episode(conv, writer, ref, transform=None):
    """Re-encode lane: stream every frame (incl. images) through the encoder."""
    c = 0
    for fr in conv.iter_frames(ref):
        if transform is not None:
            fr = transform(fr)
        writer.add_frame(fr); c += 1
    if c < 2:
        # <2 frames: useless as an episode AND lerobot's streaming encoder returns
        # video_stats=None for it, which would poison the shard's metadata buffer
        # (see LeRobotV3Writer save_episode guard).
        raise RuntimeError(f"{c} frames")
    writer.save_episode(source=conv.source_id(ref))
    return c

def _copy_episode(conv, writer, ref, fps, features, probe_video, sampled_video_stats):
    """Copy lane: probe each source mp4 (no decode), emit non-video rows capped to
    the video length, copy the mp4 verbatim with sampled video stats."""
    videos = conv.video_sources(ref)
    n_video = None
    for vkey, path in videos.items():
        pr = probe_video(path)
        if pr is None or pr["frames"] <= 0:
            raise RuntimeError(f"unreadable video: {path}")
        exp_h, exp_w = features[vkey]["shape"][0], features[vkey]["shape"][1]
        if (pr["height"], pr["width"]) != (exp_h, exp_w):
            raise RuntimeError(f"resolution {pr['height']}x{pr['width']} != schema {exp_h}x{exp_w}: {path}")
        if pr["fps"] <= 0 or abs(pr["fps"] - fps) > fps * FPS_TOL:
            raise RuntimeError(f"fps {pr['fps']:.3f} != dataset fps {fps}: {path}")
        n_video = pr["frames"] if n_video is None else min(n_video, pr["frames"])
    c = 0
    for row in conv.iter_rows(ref, n_video):
        writer.add_frame(row); c += 1
    if c == 0:
        raise RuntimeError("0 rows")
    vstats = {}
    for vkey, path in videos.items():
        st = sampled_video_stats(path)
        if st is None:
            raise RuntimeError(f"stats sampling failed: {path}")
        vstats[vkey] = st
    writer.save_episode(videos, vstats, source=conv.source_id(ref))
    return c

def _worker(key, fps, robot_type, features, refs_subset, out, shard_idx, overwrite=True,
            video_files_size_in_mb=None, data_files_size_in_mb=None, mode="encode",
            downsample_ratio=None, raw_root=None):
    from unidata.writers.lerobot_writer import LeRobotV3Writer
    conv = make_converter(key)
    conv.raw_root = raw_root  # lets source_id express path-refs relative to the raw root
    conv.set_expected_schema(features, fps)  # NATIVE schema -> iter_frames verifies native res

    transform = None
    wfeatures = features
    if downsample_ratio and downsample_ratio != 1:
        wfeatures = _downsample_video_features(features, downsample_ratio)
        transform = _make_downsampler(features, downsample_ratio)
    writer = LeRobotV3Writer(f"unidata/{key}_s{shard_idx}", out, fps=fps,
                             features=wfeatures, robot_type=robot_type, overwrite=overwrite,
                             mode=mode, encoder_threads=ENC_THREADS,
                             video_files_size_in_mb=video_files_size_in_mb,
                             data_files_size_in_mb=data_files_size_in_mb,
                             annotation_fields=getattr(conv, "ANNOTATION_FIELDS", ()))
    probe_video = sampled_video_stats = None
    if mode == "copy":
        from unidata.writers.passthrough_writer import probe_video, sampled_video_stats
    nok = nfail = nframe = 0
    t0 = time.time()
    for i, ref in enumerate(refs_subset):
        try:
            if mode == "copy":
                c = _copy_episode(conv, writer, ref, fps, features, probe_video, sampled_video_stats)
            else:
                c = _encode_episode(conv, writer, ref, transform)
            nok += 1; nframe += c
        except Exception as e:
            writer.reset_episode(); nfail += 1
            if nfail <= 15 or nfail % 50 == 0:
                print(f"  [shard {shard_idx:02d}] FAIL #{nfail} {ref}: "
                      f"{type(e).__name__}: {e}", flush=True)
        if _PROGRESS is not None:                 # global episode counter (parent prints it)
            with _PROGRESS.get_lock():
                _PROGRESS.value += 1
        if (i + 1) % 200 == 0:
            print(f"  [shard {shard_idx:02d}] {i+1}/{len(refs_subset)} "
                  f"({nok} ok, {nfail} fail) {(time.time()-t0)/60:.1f}m", flush=True)
    writer.finalize()
    with open(os.path.join(out, "meta", FINALIZED_MARK), "w") as f:
        json.dump({"shard": shard_idx, "episodes": len(refs_subset),
                   "ok": nok, "fail": nfail, "frames": nframe}, f)
    return (shard_idx, len(refs_subset), nok, nfail, nframe)

def run(key, raw, out_base, n, max_eps=None, *, mode="encode", subset=None, refs=None, info=None,
        overwrite=True, shard_sel=None,
        video_files_size_in_mb=None, data_files_size_in_mb=None, downsample_ratio=None):
    """Sharded conversion. ``mode``: "encode" (streaming SVT-AV1) or "copy"
    (verbatim mp4). ``subset`` selects a converter subset (filters discover()).
    ``refs``/``info`` may be supplied precomputed (e.g. by the convert.py dispatcher,
    which has already run the gate) to skip a second discover()/dataset_info() scan;
    otherwise they are computed here.

    Multi-machine: ``n`` is the GLOBAL shard count; ``shard_sel`` (indices into
    0..n-1, default all) picks the shards THIS run converts, so disjoint selections
    on several machines can share one out_base."""
    # Discover cache lives with the output so all machines share one scan (env overrides).
    os.environ.setdefault("UNIDATA_DISCOVER_CACHE_DIR",
                          os.path.join(os.path.abspath(out_base), "discover_cache"))
    conv = make_converter(key)
    conv.set_subset(subset)

    t0 = time.time()
    if refs is None:
        print(f"[{key}:{mode}] discover() in parent ...", flush=True)
        refs = cached_discover(conv, raw)
        print(f"[{key}:{mode}] {len(refs)} episodes in {(time.time()-t0)/60:.1f}m; building schema", flush=True)
        if max_eps:
            refs = refs[:max_eps]
    if info is None:
        info = conv.dataset_info(refs)
    fp = hashlib.md5(f"n={n}|".encode() + "\x00".join(map(repr, refs)).encode()).hexdigest()[:10]
    print(f"[{key}:{mode}] split fingerprint {fp} ({len(refs)} episodes -> {n} global shards) "
          f"-- must match on every machine sharing this out_base", flush=True)
    print(f"[{key}:{mode}] schema={list(info.features)}", flush=True)

    if downsample_ratio and downsample_ratio != 1:
        _warn_indivisible_downsample(key, info.features, downsample_ratio)

    sizes = dict(mode=mode, video_files_size_in_mb=video_files_size_in_mb,
                 data_files_size_in_mb=data_files_size_in_mb, downsample_ratio=downsample_ratio,
                 raw_root=raw)

    if os.environ.get("DEBUG", "0") == "1":
        _worker(key, info.fps, info.robot_type, info.features, refs, f"{out_base}/shard-00_debug", 0, overwrite=overwrite, **sizes)
        exit()

    # split the episode list into N contiguous slices (the GLOBAL split -- identical
    # on every machine because it depends only on refs order and n)
    k, rem = divmod(len(refs), n)
    bounds = [0]
    for i in range(n):
        bounds.append(bounds[-1] + k + (1 if i < rem else 0))
    chunks = [refs[bounds[i]:bounds[i + 1]] for i in range(n)]

    sel = sorted(set(shard_sel)) if shard_sel is not None else list(range(n))
    bad = [i for i in sel if not 0 <= i < n]
    if bad:
        raise SystemExit(f"shard_sel {bad} out of range for n_shards={n}")
    todo = [i for i in sel if not shard_finalized(out_base, i, n)]
    if len(todo) < len(sel):
        print(f"[{key}] {len(sel) - len(todo)} finalized shard(s) skipped: "
              f"{[i for i in sel if i not in todo]}", flush=True)
    if not todo:
        print(f"[{key}] nothing to do -- all {len(sel)} selected shards finalized", flush=True)
        return
    print(f"[{key}:{mode}] launching shards {todo}", flush=True)

    total_eps = sum(len(chunks[i]) for i in todo)
    counter = mp.Value("i", 0)  # global episodes-processed, shared with workers

    stop = threading.Event()
    def _monitor(every=15):
        ts = time.time()  # conversion start (discover/schema time would skew the rate)
        while not stop.wait(every):
            d = counter.value
            eta = f"~{(total_eps - d) * (time.time() - ts) / d / 60:.0f}m" if d else "?"
            print(f"[{key}] progress {d}/{total_eps} episodes ({100 * d // max(total_eps, 1)}%) "
                  f"| {(time.time() - t0) / 60:.1f}m | ETA {eta}", flush=True)
    threading.Thread(target=_monitor, daemon=True).start()

    done = 0
    with ProcessPoolExecutor(max_workers=len(todo), initializer=_init_worker, initargs=(counter,)) as ex:
        futs = [ex.submit(_worker, key, info.fps, info.robot_type, info.features,
                          chunks[i], shard_dir(out_base, i, n), i, overwrite=overwrite, **sizes) for i in todo]
        for f in as_completed(futs):
            sidx, total, nok, nfail, nframe = f.result()
            done += 1
            print(f"[{key}] shard {sidx:02d} DONE: {nok}/{total} ok, {nfail} fail, "
                  f"{nframe} frames | {done}/{len(todo)} shards | {(time.time()-t0)/60:.1f}m", flush=True)
    stop.set()
    print(f"[{key}] ALL DONE ({len(todo)} shards) in {(time.time()-t0)/60:.1f}m -> {out_base}/shard-*", flush=True)

def main():
    if len(sys.argv) < 5:
        raise SystemExit(
            f"usage: parallel_convert.py <{'|'.join(CONV)}[_subset]> <raw> <out_base> <n_shards> [max_episodes]")
    key, subset = parse_dataset_key(sys.argv[1])  # <dataset> or <dataset>_<subset>
    run(key, sys.argv[2], sys.argv[3], int(sys.argv[4]),
        int(sys.argv[5]) if len(sys.argv) > 5 else None, subset=subset)

if __name__ == "__main__":
    main()
