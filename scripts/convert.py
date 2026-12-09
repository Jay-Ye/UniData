"""Auto-dispatching sharded conversion -> N independent LeRobot v3 shards.

    convert.py <egodex|egoverse|agibotworld|humanoideveryday> <raw> <out_base> <n_shards> [max_episodes]
               [--shards A-B,C]
               [--video-files-size-in-mb N] [--data-files-size-in-mb N]

``n_shards`` is the GLOBAL split of the episode list; ``--shards`` picks which of
those shards THIS invocation converts (default all). Run disjoint --shards on
several machines against the same raw/out_base to convert in parallel -- the split
is deterministic, so no coordination is needed (compare the printed fingerprint).
Finalized shards are always skipped (= shard-level resume); delete a shard dir to
force its redo. The discover() cache lives in <out_base>/discover_cache so all
machines share one scan.

ONE lane (parallel_convert.run), ONE writer, with a per-dataset video ``mode``
decided once here by the gate:

  * "copy"   -- verbatim mp4 copy (no decode/encode) when the converter ships
    source mp4s AND a sampled probe finds them already in the target layout
    (modern codec, GOP<=2, yuv420p);
  * "encode" -- streaming SVT-AV1 re-encode otherwise, or for datasets with no
    source mp4s at all (frames born as arrays/blobs).
"""
from __future__ import annotations
import argparse, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parallel_convert as lane
from _common import CONV, make_converter, parse_dataset_key, supports_passthrough
from unidata.discover_cache import cached_discover

# ---- copy gate: sampled source-video layout probe (codec / GOP / pix_fmt) ----
GATE_SAMPLES = int(os.environ.get("PT_GATE_SAMPLES", "24"))
GATE_MAX_GOP = int(os.environ.get("PT_GATE_MAX_GOP", "2"))  # lerobot encodes g=2
# pyav reports the DECODER name (libdav1d for av1, libvpx-vp9 for vp9, ...)
GATE_CODECS = {"av1", "libdav1d", "libaom-av1", "h264", "hevc", "vp9", "libvpx-vp9"}
GATE_PIX_FMTS = {"yuv420p"}


def gate_violations(conv, refs):
    """Probe sampled source videos; return (n_videos, bad) where ``bad`` is a list
    of (path, reason) for videos that do NOT already match the target layout. An
    empty ``bad`` means copy is valid (the dataset can be passed through verbatim)."""
    from unidata.writers.passthrough_writer import probe_keyframe_interval, probe_video
    take = refs[:: max(1, len(refs) // GATE_SAMPLES)][:GATE_SAMPLES]
    n_videos, bad = 0, []
    for ref in take:
        for _vkey, path in conv.video_sources(ref).items():
            n_videos += 1
            pr, gop = probe_video(path), probe_keyframe_interval(path)
            why = None
            if pr is None or gop is None:
                why = "unreadable"
            elif pr["codec"] not in GATE_CODECS:
                why = f"codec={pr['codec']}"
            elif pr.get("pix_fmt") not in GATE_PIX_FMTS:
                why = f"pix_fmt={pr.get('pix_fmt')}"
            elif gop > GATE_MAX_GOP:
                why = f"GOP={gop}"
            if why:
                bad.append((str(path), why))
    return n_videos, bad


def _decide(key, raw, max_eps, subset=None):
    """Return (mode, refs, info); mode is "copy" or "encode". Only passthrough-
    capable converters (real source mp4s) can copy, and only if the gate passes;
    refs/info are returned on the copy path so the lane reuses this scan (encode-
    path refs differ -- the lane re-discovers there)."""
    conv = make_converter(key)
    conv.set_subset(subset)
    if not supports_passthrough(conv):
        print(f"[convert:{key}] frames are not source mp4s (nothing to copy) "
              f"-> ENCODE (SVT-AV1)", flush=True)
        return "encode", None, None

    t0 = time.time()
    print(f"[convert:{key}] probing source layout (discover for gate) ...", flush=True)
    refs = cached_discover(conv, raw)
    if max_eps:
        refs = refs[:max_eps]
    print(f"[convert:{key}] {len(refs)} source episodes in {(time.time()-t0)/60:.1f}m", flush=True)
    info = conv.dataset_info(refs)

    n_videos, bad = gate_violations(conv, refs)
    if not bad:
        print(f"[convert:{key}] gate OK ({n_videos} sampled videos match target) "
              f"-> COPY (verbatim)", flush=True)
        return "copy", refs, info

    for p, why in bad[:10]:
        print(f"  [convert gate] {why}: {p}", flush=True)
    print(f"[convert:{key}] {len(bad)}/{n_videos} sampled videos lack the target layout "
          f"-> ENCODE (SVT-AV1)", flush=True)
    return "encode", None, None


_FORCE_ENCODE = {"encode", "reencode"}


def _parse_shards(spec, n):
    """'0-7,16,20-23' -> sorted unique indices, validated against the global n."""
    if spec is None:
        return None
    idx = set()
    for part in spec.split(","):
        part = part.strip()
        a, sep, b = part.partition("-")
        try:
            lo, hi = int(a), int(b) if sep else int(a)
        except ValueError:
            raise SystemExit(f"--shards: bad token {part!r} (use A or A-B, comma-separated)")
        if not 0 <= lo <= hi < n:
            raise SystemExit(f"--shards: {part!r} out of range for n_shards={n}")
        idx.update(range(lo, hi + 1))
    return sorted(idx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key", help=f"dataset (one of {sorted(CONV)}) or <dataset>_<subset> "
                                f"(e.g. egoverse_mecka)")
    ap.add_argument("raw")
    ap.add_argument("out_base")
    ap.add_argument("n_shards", type=int)
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--shards", default=None,
                    help="global shard indices THIS run converts, e.g. '0-23' or '0-7,16,20-23' "
                         "(default: all). Give each machine a disjoint selection; finalized "
                         "shards are always skipped.")
    ap.add_argument("--overwrite", type=bool, default=True,
                    help="delete PARTIAL (unfinalized) shard dirs before redoing them; shards "
                         "with meta/unidata_finalized.json are skipped regardless (delete the "
                         "shard dir to force a redo)")
    ap.add_argument("--video-files-size-in-mb", type=int, default=None,
                    help="convert-time video chunk size (encode: lerobot default ~200MB; copy: "
                         "1 = one file per episode). aggregate_shards.py --video-mb does final packing.")
    ap.add_argument("--data-files-size-in-mb", type=int, default=None,
                    help="convert-time data parquet chunk size (default: lerobot default ~100MB).")
    ap.add_argument("--downsample-ratio", type=float, default=None,
                    help="store video at original H,W / RATIO; the paired intrinsics are rescaled to "
                         "match. encode-only: "
                         "resizing implies decode+encode, so it forces the ENCODE lane.")
    args = ap.parse_args()
    key, subset = parse_dataset_key(args.key)  # "egoverse_mecka" -> ("egoverse","mecka")
    make_converter(key).set_subset(subset)     # validate subset early (raises if unknown)
    raw, out_base, n, max_eps, overwrite = args.raw, args.out_base, args.n_shards, args.max_episodes, args.overwrite
    shard_sel = _parse_shards(args.shards, n)
    # shared with lane.run: discover cache colocated with the output (NFS) so every
    # machine sharing out_base reuses one scan; set BEFORE _decide()'s cached_discover.
    os.environ.setdefault("UNIDATA_DISCOVER_CACHE_DIR",
                          os.path.join(os.path.abspath(out_base), "discover_cache"))
    opts = dict(video_files_size_in_mb=args.video_files_size_in_mb,
                data_files_size_in_mb=args.data_files_size_in_mb,
                downsample_ratio=args.downsample_ratio,
                shard_sel=shard_sel)
    tag = args.key  # base or base_subset, for logs

    forced = os.environ.get("CONVERT_LANE", "auto").lower()
    downsampling = bool(args.downsample_ratio and args.downsample_ratio != 1)
    if forced != "auto" or downsampling:
        if forced != "auto" and forced not in _FORCE_ENCODE:
            raise SystemExit(f"CONVERT_LANE={forced} invalid (use auto|encode; copy is auto-only)")
        why = f"downsample_ratio={args.downsample_ratio}" if downsampling else f"CONVERT_LANE={forced}"
        print(f"[convert:{tag}] {why} -> ENCODE (forced)", flush=True)
        lane.run(key, raw, out_base, n, max_eps, mode="encode", subset=subset, overwrite=overwrite, **opts)
        return

    mode, refs, info = _decide(key, raw, max_eps, subset)
    lane.run(key, raw, out_base, n, max_eps, mode=mode, subset=subset,
             refs=refs, info=info, overwrite=overwrite, **opts)


if __name__ == "__main__":
    main()
