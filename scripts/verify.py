"""Unified verification for a converted LeRobot v3 dataset (the merged output).

    python scripts/verify.py <dataset_root>                      # A. self-consistency
    python scripts/verify.py <dataset_root> --raw <raw_root> --key <dataset_key> \\
           [--sample 3] [--frames 4] [--seed 0]                  # A + B. raw faithfulness

A. SELF-CONSISTENCY (full coverage, container probes only, no frame decode)
   - sum(episode lengths) == info.total_frames == total data-parquet rows;
   - episode count == info.total_episodes; meta/stats.json exists;
   - per episode x camera: referenced video exists + probes cleanly,
     (to - from) timestamps == length / fps (within 1.5 frames),
     and the video file is long enough to cover to_timestamp.

B. RAW FAITHFULNESS (sampled episodes; can the output be mapped back to raw?)
   Episode i of the output corresponds to ``discover(raw)[i]`` (discover is sorted,
   workers take contiguous slices, aggregate preserves order). For each sampled
   episode we re-run the CONVERTER on that raw ref and compare against what is
   stored (read back via the direct LiteEpisode reader):
   - every low-dim feature (action/state/intrinsics/extrinsics/poses/...):
     BYTE-EXACT per frame over the whole episode (cast to the declared dtype);
   - task + annotation strings (subtask/scene/skill/...): exact string equality;
   - images at ``--frames`` sampled indices: byte-exact when the video was copied
     verbatim; for the lossy AV1 re-encode lane, PSNR >= threshold AND frame k must
     match raw frame k strictly better than raw k+-2 (catches off-by-N misalignment
     that codec noise cannot);
   - a downsampled dataset (stored H,W != native) is detected automatically and the
     SAME resize/intrinsics transform is replayed on the raw side before comparing.
   The index mapping itself is validated by content: any drop/reorder during
   conversion makes the per-frame comparison fail loudly.
   NOTE: episodes dropped mid-conversion shift indices; if raw count != stored count
   the identity mapping is only attempted with refs[:total] (--max_episodes runs).

Exit 0 = all checks passed."""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for _common
from _common import add_repo_to_path, make_converter, parse_dataset_key  # noqa: E402

add_repo_to_path()
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

PSNR_MIN = 27.0        # re-encode lane: min acceptable fidelity for a matched frame
ALIGN_MARGIN = 1.05    # frame k must beat raw k+-2 by >=5% mean-abs-diff (alignment)
MOTION_MIN = 3.0       # skip the alignment test when raw k vs k+-2 MAD is below this:
                       # on a static scene the neighbours are near-identical to k, so the
                       # margin test has no discriminative power and false-alarms on codec noise


# ============================================================ A. consistency
def probe(path: str, cache: dict):
    """(frames, duration_s) from container metadata, cached per file."""
    if path in cache:
        return cache[path]
    import av
    try:
        with av.open(path) as c:
            s = c.streams.video[0]
            rate = s.average_rate or s.guessed_rate
            n = s.frames
            dur = float(s.duration * s.time_base) if s.duration else 0.0
            if (not n) and dur and rate:
                n = int(round(dur * float(rate)))
            out = (int(n or 0), dur)
    except Exception:
        out = None
    cache[path] = out
    return out


def check_consistency(root: str) -> list[str]:
    problems: list[str] = []
    p = problems.append
    info = json.load(open(os.path.join(root, "meta", "info.json")))
    fps = info["fps"]
    tol = 1.5 / fps

    eps = pd.concat(
        [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(root, "meta", "episodes", "chunk-*", "*.parquet")))],
        ignore_index=True,
    )
    if len(eps) != info["total_episodes"]:
        p(f"episode count {len(eps)} != info {info['total_episodes']}")
    if int(eps["length"].sum()) != info["total_frames"]:
        p(f"sum(lengths) {int(eps['length'].sum())} != info.total_frames {info['total_frames']}")
    nrows = sum(pq.ParquetFile(f).metadata.num_rows
                for f in glob.glob(os.path.join(root, "data", "chunk-*", "*.parquet")))
    if nrows != info["total_frames"]:
        p(f"data parquet rows {nrows} != info.total_frames {info['total_frames']}")
    if not os.path.exists(os.path.join(root, "meta", "stats.json")):
        p("missing meta/stats.json")

    video_keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    cache: dict = {}
    for _, row in eps.iterrows():
        ei, length = int(row["episode_index"]), int(row["length"])
        for vk in video_keys:
            ci, fi = int(row[f"videos/{vk}/chunk_index"]), int(row[f"videos/{vk}/file_index"])
            ft, tt = float(row[f"videos/{vk}/from_timestamp"]), float(row[f"videos/{vk}/to_timestamp"])
            if abs((tt - ft) - length / fps) > tol:
                p(f"ep{ei} {vk}: span {tt - ft:.3f}s != {length}/{fps}fps")
            path = os.path.join(root, info["video_path"].format(video_key=vk, chunk_index=ci, file_index=fi))
            pr = probe(path, cache)
            if pr is None:
                p(f"ep{ei} {vk}: unreadable video {path}")
                continue
            if pr[1] + tol < tt:
                p(f"ep{ei} {vk}: video {pr[1]:.3f}s shorter than to_timestamp {tt:.3f}s ({path})")
    return problems


# ============================================================ B. faithfulness
def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def check_episode(root, ep_idx, conv, ref, features, frame_picks, transform,
                  lowdim_atol: float = 0.0) -> list[str]:
    """Compare stored episode ``ep_idx`` against the converter re-run on raw ``ref``."""
    from unidata.visualize.reader import LiteEpisode

    fails: list[str] = []
    f = fails.append
    video_keys = [k for k, v in features.items() if v["dtype"] == "video"]
    lowdim = [k for k, v in features.items() if v["dtype"] != "video"
              and k not in ("timestamp", "frame_index", "episode_index", "index", "task_index")]
    ann_fields = ("task", *getattr(conv, "ANNOTATION_FIELDS", ()))

    stored = LiteEpisode(root, ep_idx, cameras=video_keys)
    n = len(stored)
    rows = [stored.frame(i) for i in range(n)]  # materialise once (images referenced, not copied)
    picks = sorted({min(n - 1, max(0, k)) for k in frame_picks(n)})
    keep = set()  # raw frames to keep: picks + alignment neighbours
    for k in picks:
        keep.update(i for i in (k - 2, k, k + 2) if 0 <= i < n)

    # --- re-run the converter on the raw ref, streaming ---
    raw_low: dict[str, list] = {k: [] for k in lowdim}
    raw_ann: dict[str, list] = {k: [] for k in ann_fields}
    raw_imgs: dict[str, dict[int, np.ndarray]] = {vk: {} for vk in video_keys}
    count = 0
    for i, fr in enumerate(itertools.islice(conv.iter_frames(ref), n)):
        if transform is not None:
            fr = transform(fr)
        for k in lowdim:
            raw_low[k].append(np.asarray(fr[k], dtype=np.float32))
        for k in ann_fields:
            raw_ann[k].append(str(fr.get(k, "")))
        if i in keep:
            for vk in video_keys:
                raw_imgs[vk][i] = np.asarray(fr[vk])
        count += 1
    if count < n:
        f(f"converter produced {count} frames < stored length {n} (mapping wrong?)")
        return fails

    # --- low-dim features: byte-exact over the whole episode ---
    for k in lowdim:
        raw_arr = np.stack(raw_low[k])
        st_arr = np.stack([np.asarray(r[k], dtype=np.float32).reshape(raw_arr.shape[1:]) for r in rows])
        if np.array_equal(raw_arr, st_arr):
            print(f"    OK {k}: byte-equal over {n} frames")
        elif lowdim_atol > 0 and np.allclose(raw_arr, st_arr, rtol=0, atol=lowdim_atol, equal_nan=True):
            # e.g. after an in-place equivalent rewrite (egodex pose world->camera):
            # not bit-identical to a fresh conversion, but within float32 noise.
            print(f"    OK {k}: within --lowdim-atol {lowdim_atol:g} over {n} frames "
                  f"(max|diff|={np.abs(raw_arr - st_arr).max():.3g}, not byte-equal)")
        else:
            bad = int(np.sum(~np.all((raw_arr == st_arr).reshape(n, -1), axis=1)))
            f(f"{k}: NOT byte-equal ({bad}/{n} frames differ, "
              f"max|diff|={np.abs(raw_arr.astype(np.float64) - st_arr).max():.3g})")

    # --- task + annotation strings ---
    for k in ann_fields:
        st = [str(r.get(k, "")) for r in rows]
        if st == raw_ann[k]:
            print(f"    OK {k}: strings equal over {n} frames")
        else:
            bad = sum(1 for a, b in zip(st, raw_ann[k]) if a != b)
            f(f"{k}: strings differ ({bad}/{n} frames)")

    # --- images at sampled frames ---
    for vk in video_keys:
        exact, vfails = True, 0
        for k in picks:
            st_img = np.asarray(rows[k][vk])
            raw_img = raw_imgs[vk][k]
            if st_img.shape != raw_img.shape:
                f(f"{vk} frame {k}: shape {st_img.shape} != raw {raw_img.shape}")
                exact = False
                vfails += 1
                continue
            if np.array_equal(st_img, raw_img):
                continue  # copy lane: byte-identical
            exact = False
            ps = _psnr(st_img, raw_img)
            if ps < PSNR_MIN:
                f(f"{vk} frame {k}: PSNR {ps:.1f}dB < {PSNR_MIN} (content mismatch)")
                vfails += 1
                continue
            d0 = _mad(st_img, raw_img)  # alignment: k must beat k+-2 clearly
            for nb in (k - 2, k + 2):
                if nb not in raw_imgs[vk]:
                    continue
                if _mad(raw_img, raw_imgs[vk][nb]) < MOTION_MIN:
                    continue  # static scene: k and nb indistinguishable by content
                if _mad(st_img, raw_imgs[vk][nb]) < d0 * ALIGN_MARGIN:
                    f(f"{vk} frame {k}: raw frame {nb} matches better (misaligned?) "
                      f"mad(k)={d0:.2f} mad({nb})={_mad(st_img, raw_imgs[vk][nb]):.2f}")
                    vfails += 1
        mode = "byte-exact" if exact else f"PSNR>={PSNR_MIN}dB + alignment"
        mark = "OK" if vfails == 0 else "!!"
        print(f"    {mark} {vk}: {len(picks) - vfails}/{len(picks)} sampled frames ({mode})")
    return fails


def check_faithfulness(root, raw, key, sample, n_frames, seed, below=None,
                       lowdim_atol: float = 0.0) -> list[str]:
    from unidata.discover_cache import cached_discover

    info = json.load(open(os.path.join(root, "meta", "info.json")))
    total = info["total_episodes"]
    base, subset = parse_dataset_key(key)
    conv = make_converter(base)
    conv.set_subset(subset)
    refs = cached_discover(conv, raw)
    if len(refs) < total:
        return [f"raw discover found {len(refs)} episodes < stored {total} -- wrong raw root/key?"]
    if len(refs) > total:
        print(f"  WARN raw has {len(refs)} episodes, stored has {total}: assuming refs[:{total}] "
              f"(--max_episodes run); a dropped episode would break the identity mapping "
              f"(the content comparison below will catch it)")
        refs = refs[:total]

    # detect a downsampled dataset and replay the SAME transform on the raw side
    native = conv.dataset_info(refs[:8]).features
    # columns added after conversion (e.g. add_fingertips.py) have no raw counterpart here
    conv_features = {k: v for k, v in info["features"].items() if k in native or v["dtype"] == "video"
                     or k in ("timestamp", "frame_index", "episode_index", "index", "task_index")}
    extra = sorted(set(info["features"]) - set(conv_features))
    if extra:
        print(f"  not compared (not produced by the converter): {extra}")
    transform = None
    for k, v in info["features"].items():
        if v["dtype"] == "video":
            sh, sw = v["shape"][0], v["shape"][1]
            nh, nw = native[k]["shape"][0], native[k]["shape"][1]
            if (sh, sw) != (nh, nw):
                from parallel_convert import _make_downsampler
                ratio = nw / sw
                print(f"  downsampled dataset detected ({nh}x{nw} -> {sh}x{sw}); replaying "
                      f"ratio={ratio:g} transform on the raw side")
                transform = _make_downsampler(native, ratio)
            break

    rng = random.Random(seed)
    hi = min(total, below) if below else total
    picks = sorted(rng.sample(range(hi), min(sample, hi)))
    print(f"  sampling episodes {picks} of {total}")
    frame_picks = lambda n: [int(r * (n - 1)) for r in np.linspace(0, 1, n_frames)]

    fails: list[str] = []
    for ep in picks:
        print(f"  --- episode {ep} <-> raw {refs[ep]}")
        try:
            efails = check_episode(root, ep, conv, refs[ep], conv_features, frame_picks, transform,
                                   lowdim_atol=lowdim_atol)
        except Exception as e:
            efails = [f"episode {ep}: comparison crashed: {type(e).__name__}: {e}"]
        for m in efails:
            print(f"    FAIL ep{ep}: {m}")
        fails += [f"ep{ep}: {m}" for m in efails]
    return fails


# ==================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="converted dataset root (the merged dir)")
    ap.add_argument("--raw", default=None, help="raw dataset root (enables faithfulness check)")
    ap.add_argument("--key", default=None, help="dataset key, e.g. egoverse_scale / humanoideveryday_h1")
    ap.add_argument("--sample", type=int, default=3, help="episodes to sample for faithfulness")
    ap.add_argument("--frames", type=int, default=4, help="image frames compared per episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--below", type=int, default=None,
                    help="only sample episodes with index < N (use when a known mid-stream drop\n"
                         "breaks the identity mapping past that point)")
    ap.add_argument("--lowdim-atol", type=float, default=0.0,
                    help="accept low-dim features within this absolute tolerance when not\n"
                         "byte-equal (default 0 = strict). Use after an equivalent in-place\n"
                         "rewrite, e.g. 2e-6 for the egodex pose world->camera migration.")
    args = ap.parse_args()

    print(f"=== A. self-consistency: {args.root}")
    problems = check_consistency(args.root)
    for m in problems:
        print(f"  PROBLEM: {m}")
    info = json.load(open(os.path.join(args.root, "meta", "info.json")))
    print(f"  {info['total_episodes']} episodes / {info['total_frames']} frames -> "
          f"{len(problems)} problem(s)")

    if bool(args.raw) != bool(args.key):
        raise SystemExit("--raw and --key must be given together")
    if args.raw:
        print(f"=== B. raw faithfulness: {args.key} @ {args.raw}")
        problems += check_faithfulness(args.root, args.raw, args.key, args.sample, args.frames, args.seed,
                                       args.below, lowdim_atol=args.lowdim_atol)

    print("VERIFY", "FAILED" if problems else "PASSED")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
