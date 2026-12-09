"""Merge N schema-identical LeRobot v3 shard datasets (the output of
convert.py / parallel_convert.py) into ONE dataset, restoring
the few-big-files layout that v3 exists for.

    aggregate_shards.py <out_base> [--dest DIR] [--video-mb 200] [--workers 8]
                        [--overwrite] [--copy] [--verify-groups 2]
                        [--no-verify] [--delete-shards] [--drop-invalid]

--drop-invalid excludes episodes that carry no usable supervision: an episode
is kept iff its video files exist (and length > 0) AND its state OR action is
valid (per-episode stats min/max not all-zero -- the converter emits all-zero
vectors when the raw proprio is missing, e.g. AgiBot's upstream-tar orphan
episodes). Judged from each shard's meta/episodes alone; source shards are
still never mutated. Dropped episodes are listed in merge_report.json.

<out_base> contains shard-00, shard-01, ...; the merged dataset is built at
<out_base>/merged (or --dest). Differences vs lerobot's aggregate_datasets():

  - videos are never read+rewritten per append: destination files are PLANNED
    first (greedy fill of source files, in global episode order, up to
    --video-mb), then each destination file is materialised exactly once --
    a 1-source group becomes a hardlink (zero I/O, falls back to copy), an
    N-source group becomes a single ffconcat stream-copy pass (no decode, no
    re-encode, GOP preserved). Groups may span shard boundaries, so per-shard
    tail fragments are packed too.
  - data parquet cannot be moved (per-row index / episode_index / task_index
    change), so each source file is rewritten 1:1 under new numbering.
  - meta/episodes is rewritten with remapped data/video file pointers and
    concat timestamp offsets; stats/* columns are copied untouched (mirrors
    upstream: stats/episode_index|index go stale but nothing consumes them).

Source shards are never mutated (hardlink/copy + read, no rename), so a
failed merge just needs --overwrite to restart; delete shards only after
verify passes (--delete-shards, or by hand)."""
from __future__ import annotations
import argparse, json, os, re, shutil, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "TRUE")

from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.utils import (
    DEFAULT_DATA_PATH, DEFAULT_EPISODES_PATH, DEFAULT_VIDEO_PATH,
    load_info, load_stats, load_tasks, update_chunk_file_indices,
    write_info, write_stats, write_tasks,
)
from lerobot.datasets.video_utils import concatenate_video_files

T0 = time.time()
_CF = re.compile(r"chunk-(\d+)/file-(\d+)\.")


def log(msg: str) -> None:
    print(f"[aggregate +{(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


class Counter:
    """Sequential (chunk, file) allocator with lerobot's chunk rollover."""

    def __init__(self, chunks_size: int):
        self.chunks_size, self.chunk, self.file = chunks_size, 0, -1

    def next(self) -> tuple[int, int]:
        if self.file < 0:
            self.file = 0
        else:
            self.chunk, self.file = update_chunk_file_indices(self.chunk, self.file, self.chunks_size)
        return self.chunk, self.file


def list_cf(root: Path, pattern_dir: str, suffix: str) -> list[tuple[int, int, Path]]:
    """All chunk-*/file-* paths under root/pattern_dir, sorted by (chunk, file)."""
    out = []
    for p in (root / pattern_dir).glob(f"chunk-*/file-*{suffix}"):
        m = _CF.search(str(p))
        out.append((int(m.group(1)), int(m.group(2)), p))
    return sorted(out)


def probe_duration_frames(path: str) -> tuple[float, int]:
    import av

    with av.open(path) as c:
        s = c.streams.video[0]
        dur = (
            float(s.duration * s.time_base)
            if s.duration is not None
            else float(c.duration / av.time_base)
        )
        return dur, int(s.frames or 0)


# ---------------------------------------------------------------- planning

def discover_shards(out_base: Path) -> list[Path]:
    shards = sorted(p for p in out_base.glob("shard-*") if (p / "meta/info.json").exists())
    if len(shards) < 2:
        sys.exit(f"need >=2 shards with meta/info.json under {out_base}, found {len(shards)}")
    # info.json is rewritten on every save_episode, so it also exists in shards whose
    # worker died mid-run; parallel_convert marks a COMPLETE shard with this sentinel.
    # (Shards converted before the sentinel existed trip this too -- rerun or override.)
    partial = [p.name for p in shards if not (p / "meta/unidata_finalized.json").exists()]
    if partial and os.environ.get("AGG_ALLOW_PARTIAL", "0") != "1":
        sys.exit(f"{len(partial)} shard(s) not finalized (partial conversion?): {partial}\n"
                 f"finish/redo them first, or set AGG_ALLOW_PARTIAL=1 to merge anyway")
    return shards


def validate_shards(infos: list[dict]) -> list[str]:
    ref = infos[0]
    for k in ("fps", "robot_type", "features", "chunks_size", "codebase_version"):
        for i, info in enumerate(infos[1:], 1):
            if info[k] != ref[k]:
                sys.exit(f"shard {i} differs from shard 0 on info['{k}'] -- not mergeable")
    if any(ft["dtype"] == "image" for ft in ref["features"].values()):
        sys.exit("image (non-video) features are not supported by this script")
    return [k for k, ft in ref["features"].items() if ft["dtype"] == "video"]


PROPRIO_KEYS = ("observation.state", "action")  # either one valid => supervision exists

def plan_drops(shards: list[Path], video_keys: list[str]) -> dict | None:
    """Decide, per shard, which episodes to KEEP (video ok AND state-or-action ok),

    Returns None when nothing is dropped, else a dict with per-shard arrays:
      keep[si]      : bool mask over episode_index 0..N-1
      ep_new[si]    : old ep -> new GLOBAL episode index (-1 = dropped)
      row_start[si] : old ep -> new GLOBAL first-frame index (valid where kept)
      video_keep[(si, key)] : {(chunk, file)} referenced by kept episodes
      kept_eps / kept_frames / dropped : totals + [(shard, old_ep, source)]
    """
    def _zero(df, col_min, col_max):
        if col_min not in df.columns:
            return None  # feature absent in this dataset
        zmin = np.array([not np.any(np.asarray(v)) for v in df[col_min]])
        zmax = np.array([not np.any(np.asarray(v)) for v in df[col_max]])
        return zmin & zmax

    def one(si_shard):
        si, shard = si_shard
        cols = None  # all: needs stats/video pointers/length/tasks/maybe source
        df = pd.concat([pd.read_parquet(p, columns=cols)
                        for _, _, p in list_cf(shard, "meta/episodes", ".parquet")],
                       ignore_index=True).sort_values("episode_index")
        n = len(df)
        assert (df["episode_index"].to_numpy() == np.arange(n)).all(), \
            f"{shard}: episode_index not 0..{n - 1}"

        proprio_zero = None  # all proprio features zero => invalid
        for key in PROPRIO_KEYS:
            z = _zero(df, f"stats/{key}/min", f"stats/{key}/max")
            if z is not None:
                proprio_zero = z if proprio_zero is None else (proprio_zero & z)
        keep = np.ones(n, bool) if proprio_zero is None else ~proprio_zero
        keep &= df["length"].to_numpy() > 0
        for k in video_keys:  # every pointed-to video file must exist
            have = {(c, f) for c, f, _ in list_cf(shard, f"videos/{k}", ".mp4")}
            ptr = list(zip(df[f"videos/{k}/chunk_index"], df[f"videos/{k}/file_index"]))
            keep &= np.array([p in have for p in ptr])
        src = df["source"] if "source" in df.columns else pd.Series([""] * n)
        return si, keep, df["length"].to_numpy(), \
            {k: list(zip(df[f"videos/{k}/chunk_index"], df[f"videos/{k}/file_index"]))
             for k in video_keys}, src.tolist(), df["tasks"].tolist()

    with ThreadPoolExecutor(16) as ex:
        results = sorted(ex.map(one, enumerate(shards)))

    if all(r[1].all() for r in results):
        log("drop-invalid: nothing to drop (all episodes valid)")
        return None

    keeps, ep_news, row_starts, video_keep, dropped = [], [], [], {}, []
    used_tasks: set = set()
    ep_ctr = frame_ctr = 0
    for si, keep, lengths, ptrs, src, task_lists in results:
        ep_new = np.full(len(keep), -1, np.int64)
        row_start = np.zeros(len(keep), np.int64)
        for old in range(len(keep)):
            if keep[old]:
                ep_new[old] = ep_ctr
                row_start[old] = frame_ctr
                ep_ctr += 1
                frame_ctr += int(lengths[old])
                used_tasks.update(task_lists[old])
            else:
                dropped.append((shards[si].name, old, src[old]))
        keeps.append(keep)
        ep_news.append(ep_new)
        row_starts.append(row_start)
        for k in video_keys:
            video_keep[(si, k)] = {p for p, kp in zip(ptrs[k], keep) if kp}
    log(f"drop-invalid: dropping {len(dropped)} episodes across "
        f"{len({d[0] for d in dropped})} shards; keeping {ep_ctr} eps / {frame_ctr} frames")
    return {"keep": keeps, "ep_new": ep_news, "row_start": row_starts,
            "video_keep": video_keep, "kept_eps": ep_ctr, "kept_frames": frame_ctr,
            "dropped": dropped, "used_tasks": used_tasks}


def harvest_video_durations(shards: list[Path], video_keys: list[str]) -> dict:
    """get video duration from meta/episodes instead of probing each file with av.open.
    {(si, key, chunk, file): duration_s} read from each shard's meta/episodes:
    a video file ends where its LAST episode ends, so max(videos/<k>/to_timestamp)
    per (chunk, file) IS the file duration (single-episode files trivially so).
    """
    def one(si_shard):
        si, shard = si_shard
        cols = [c for k in video_keys
                for c in (f"videos/{k}/chunk_index", f"videos/{k}/file_index",
                          f"videos/{k}/to_timestamp")]
        df = pd.concat([pd.read_parquet(p, columns=cols)
                        for _, _, p in list_cf(shard, "meta/episodes", ".parquet")],
                       ignore_index=True)
        out = {}
        for k in video_keys:
            g = df.groupby([f"videos/{k}/chunk_index", f"videos/{k}/file_index"])[
                f"videos/{k}/to_timestamp"].max()
            for (c, f), to in g.items():
                out[(si, k, int(c), int(f))] = float(to)
        return out

    durs: dict = {}
    with ThreadPoolExecutor(16) as ex:
        for d in ex.map(one, enumerate(shards)):
            durs.update(d)
    return durs


def plan_videos(
    shards: list[Path], video_keys: list[str], video_mb: int, chunks_size: int, workers: int,
    video_keep: dict | None = None,
) -> tuple[list[dict], dict]:
    """Greedy-pack source video files (global shard order) into destination files.

    Returns (groups, vmap): groups = [{key, dst:(C,F), srcs:[path,...]}];
    vmap[(shard_idx, key, src_chunk, src_file)] = (C, F, ts_offset).
    ``video_keep`` (from plan_drops): only files referenced by a kept episode
    are packed; a file shared with dropped episodes is still kept whole."""
    srcs = {k: [] for k in video_keys}  # key -> [(si, c, f, path)]
    n_skip = 0
    for si, shard in enumerate(shards):
        for k in video_keys:
            for c, f, p in list_cf(shard, f"videos/{k}", ".mp4"):
                if video_keep is not None and (c, f) not in video_keep[(si, k)]:
                    n_skip += 1
                    continue
                srcs[k].append((si, c, f, p))
    if n_skip:
        log(f"drop-invalid: {n_skip} video files excluded (no kept episode references them)")

    all_paths = [p for files in srcs.values() for (_, _, _, p) in files]
    with ThreadPoolExecutor(32) as ex:
        sizes = dict(zip(all_paths, ex.map(lambda p: p.stat().st_size / 2**20, all_paths)))
    log(f"planned input: {len(all_paths)} video files, {sum(sizes.values()) / 1024:.1f} GB")

    groups, vmap = [], {}
    # (si, key, chunk, file, path) of EVERY concat source: the non-last ones feed
    # the ts offsets, and the per-group TOTAL feeds --resume's dst validation.
    need_dur = []
    for k in video_keys:
        counter, cur, cum = Counter(chunks_size), [], 0.0
        def flush():
            nonlocal cur, cum
            if cur:
                groups.append({"key": k, "dst": counter.next(), "srcs": [x for x in cur]})
                if len(cur) > 1:
                    need_dur.extend((si, k, c, f, p) for si, c, f, p in cur)
                cur, cum = [], 0.0
        for si, c, f, p in srcs[k]:
            if cur and cum + sizes[p] >= video_mb:
                flush()
            cur.append((si, c, f, p))
            cum += sizes[p]
        flush()

    # concat ts offsets: durations come free from the shards' meta/episodes;
    # av.open probing is only the fallback for files no episode accounts for
    meta_durs = harvest_video_durations(shards, video_keys) if need_dur else {}
    durs = {p: meta_durs[(si, k, c, f)] for si, k, c, f, p in need_dur
            if (si, k, c, f) in meta_durs}
    to_probe = [p for si, k, c, f, p in need_dur if (si, k, c, f) not in meta_durs]
    if need_dur:
        log(f"concat durations: {len(durs)} from episodes meta, {len(to_probe)} probed")
    with ThreadPoolExecutor(32) as ex:
        durs.update(
            zip(to_probe, (d for d, _ in ex.map(lambda p: probe_duration_frames(str(p)), to_probe)))
        )
    for g in groups:
        off = 0.0
        for si, c, f, p in g["srcs"]:
            vmap[(si, g["key"], c, f)] = (*g["dst"], off)
            if len(g["srcs"]) > 1 and p in durs:
                off += durs[p]
        # expected dst duration for --resume validation (None when any part unknown)
        g["dur"] = (off if len(g["srcs"]) > 1 and all(p in durs for *_, p in g["srcs"])
                    else None)
    n_concat = sum(1 for g in groups if len(g["srcs"]) > 1)
    log(f"planned output: {len(groups)} video files ({n_concat} concat, {len(groups) - n_concat} link)")
    return groups, vmap


# ------------------------------------------------------------ pool workers

def _link_or_copy(src: str, dst: str, copy: bool) -> str:
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    if not copy:
        try:
            os.link(src, dst)          # atomic by nature
            return "link"
        except OSError:
            pass
    tmp = dst + ".tmp.mp4"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return "copy"


def _tail_decodable(path: str, dur: float) -> bool:
    """Can the LAST half-second of video actually be decoded? The concat outputs
    are faststart (moov FIRST), so a killed run's partially-copied file still
    carries a header claiming the full duration -- header probing alone would
    wrongly pass it. Decoding at the tail requires the bytes to exist."""
    import av

    try:
        with av.open(path) as c:
            s = c.streams.video[0]
            target = dur - 0.6
            c.seek(max(0, int((dur - 0.5) / s.time_base)), stream=s)
            # seek lands on the nearest EARLIER keyframe -- decode forward until a
            # frame at/after the target actually comes out (a truncated file runs
            # out of bytes first)
            for frame in c.decode(s):
                if frame.time is not None and frame.time >= target:
                    return True
        return False
    except Exception:
        return False


def do_video_group(srcs: list[str], dst: str, copy: bool,
                   expected_dur: float | None = None, resume: bool = False) -> str:
    """One output video. With ``resume``, an existing dst is validated and kept:
    single-src outputs by exact size match; concat outputs by container duration
    vs the planned total PLUS a tail-decode (see _tail_decodable -- duration alone
    cannot reject a truncated faststart file). All writes go through a temp name +
    os.replace, so post-patch kills leave no ambiguous outputs."""
    if resume and os.path.exists(dst):
        try:
            if len(srcs) == 1:
                if os.path.getsize(dst) == os.path.getsize(srcs[0]):
                    return "skip"
            elif expected_dur is not None:
                dur, _ = probe_duration_frames(dst)
                if (abs(dur - expected_dur) <= max(2.0, 0.04 * len(srcs), 0.002 * expected_dur)
                        and _tail_decodable(dst, dur)):
                    return "skip"
        except Exception:
            pass  # unreadable/partial -> rebuild
        os.unlink(dst)
    if len(srcs) == 1:
        return _link_or_copy(srcs[0], dst, copy)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = dst + ".tmp.mp4"
    concatenate_video_files([Path(s) for s in srcs], Path(tmp))
    os.replace(tmp, dst)
    return f"concat:{len(srcs)}"


def _set_col(table, name: str, values: np.ndarray):
    """Replace one column, keeping the field's exact arrow type."""
    import pyarrow as pa

    i = table.schema.get_field_index(name)
    return table.set_column(i, table.schema.field(i), pa.array(values, type=table.schema.field(i).type))


def do_data_file(src: str, dst: str, ep_off: int, idx_off: int, remaps: dict,
                 ep_new=None, row_start=None, resume: bool = False) -> int:
    # pyarrow-level rewrite: a pandas round-trip would mangle extension-typed
    # feature columns (fixed-size lists) and is not needed -- only the plain int64
    # bookkeeping/index columns change. ``remaps`` maps an int64 column name to its
    # per-shard old->new index map (task_index + any annotation <field>_index).
    # With --drop-invalid, ``ep_new``/``row_start`` (per-shard old-ep -> new global
    # ep / first-frame index, -1 = dropped) replace the flat ep_off/idx_off shift:
    # dropped episodes' rows are filtered out, and ``index`` is rebuilt as
    # row_start[ep] + frame_index (kept episodes stay internally contiguous).
    import pyarrow as pa
    import pyarrow.parquet as pq

    if resume and os.path.exists(dst):
        # dst is complete iff its row count equals what this job would produce:
        # src's rows (no drops), or the kept-row count from ep_new (footer /
        # single-column reads only -- no full rewrite).
        try:
            n_dst = pq.ParquetFile(dst).metadata.num_rows
            if ep_new is None:
                n_want = pq.ParquetFile(src).metadata.num_rows
            else:
                ep = pq.read_table(src, columns=["episode_index"])["episode_index"].to_numpy()
                n_want = int((np.asarray(ep_new, np.int64)[ep] >= 0).sum())
            if n_dst == n_want:
                return n_dst          # still counted toward the total-rows check
        except Exception:
            pass
        os.unlink(dst)

    t = pq.read_table(src)
    if ep_new is None:
        t = _set_col(t, "episode_index", t["episode_index"].to_numpy() + ep_off)
        t = _set_col(t, "index", t["index"].to_numpy() + idx_off)
    else:
        ep = t["episode_index"].to_numpy()
        mask = np.asarray(ep_new, np.int64)[ep] >= 0
        if not mask.all():
            t = t.filter(pa.array(mask))
            ep = t["episode_index"].to_numpy()
        t = _set_col(t, "episode_index", np.asarray(ep_new, np.int64)[ep])
        t = _set_col(t, "index",
                     np.asarray(row_start, np.int64)[ep] + t["frame_index"].to_numpy())
    for col, remap in remaps.items():
        if remap is not None and col in t.column_names:
            t = _set_col(t, col, np.asarray(remap, np.int64)[t[col].to_numpy()])
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = dst + ".tmp.parquet"
    pq.write_table(t, tmp)
    os.replace(tmp, dst)
    return len(t)


# ------------------------------------------------------------------ merge

def _build_table(shards: list[Path], table_file: str, index_col: str, index_name: str,
                 used: set | None = None):
    """Global string->index table (first-appearance order) + per-shard old->new
    maps, mirroring lerobot's tasks.parquet. Returns (df|None, [remap|None,...]).
    ``used`` (from plan_drops): strings referenced by no kept episode are left
    out of the global table; their remap slot is -1 -- safe because dropped
    episodes' rows are filtered before the remap gather ever reads it."""
    paths = [s / "meta" / table_file for s in shards]
    if not any(p.exists() for p in paths):
        return None, [None] * len(shards)
    names, index_of, remaps = [], {}, []
    for p in paths:
        if not p.exists():
            remaps.append(None)
            continue
        tab = pd.read_parquet(p) if table_file != "tasks.parquet" else load_tasks(p.parent.parent)
        remap = []
        for name in tab.sort_values(index_col).index.to_list():
            if used is not None and name not in used:
                remap.append(-1)
                continue
            if name not in index_of:
                index_of[name] = len(names)
                names.append(name)
            remap.append(index_of[name])
        remaps.append(remap)
    df = pd.DataFrame({index_col: range(len(names))}, index=pd.Index(names, name=index_name))
    return df, remaps


def build_tasks(shards: list[Path], used: set | None = None) -> tuple[pd.DataFrame, list[list[int]]]:
    """Global task table (order of first appearance) + per-shard old->new maps."""
    return _build_table(shards, "tasks.parquet", "task_index", "task", used)


def stats_from_kept_episodes(shard: Path, keep: np.ndarray) -> dict:
    """Shard-level stats re-aggregated from the KEPT episodes' stats/* columns
    (same aggregate_stats lerobot's finalize used) -- replaces the shard's
    stats.json, which still includes the dropped episodes."""
    df = pd.concat([pd.read_parquet(p) for _, _, p in list_cf(shard, "meta/episodes", ".parquet")],
                   ignore_index=True).sort_values("episode_index")
    df = df[keep[df["episode_index"].to_numpy()]]
    feats: dict[str, list[str]] = {}
    for c in df.columns:
        if c.startswith("stats/"):
            feat, stat = c[len("stats/"):].rsplit("/", 1)
            feats.setdefault(feat, []).append(stat)
    def arr(v):
        # image/video stats round-trip through parquet as nested object arrays
        # ((3,)obj -> (1,)obj -> (1,)float); rebuild the original (3,1,1)
        if not isinstance(v, (list, np.ndarray)):
            return np.asarray([v])
        v = np.asarray(v)
        return np.stack([arr(x) for x in v]) if v.dtype == object else v

    ep_dicts = [{feat: {st: arr(row[f"stats/{feat}/{st}"]) for st in stats}
                 for feat, stats in feats.items()}
                for _, row in df.iterrows()]
    return aggregate_stats(ep_dicts)


def build_annotation_tables(shards: list[Path]) -> dict:
    """Each meta/<field>.parquet (besides tasks) -> (global df, per-shard remaps)."""
    fields = sorted({p.stem for s in shards for p in (s / "meta").glob("*.parquet")
                     if p.name != "tasks.parquet"})
    return {f: _build_table(shards, f"{f}.parquet", f"{f}_index", f) for f in fields}


def merge_episodes_meta(
    shards: list[Path],
    dest: Path,
    video_keys: list[str],
    dmap: dict,
    vmap: dict,
    ep_offs: list[int],
    idx_offs: list[int],
    chunks_size: int,
    flush_mb: float = 95.0,
    drops: dict | None = None,
) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    counter, buf, buf_mb, n_eps = Counter(chunks_size), [], 0.0, 0

    def flush():
        nonlocal buf, buf_mb
        if not buf:
            return
        t = pa.concat_tables(buf)
        C, F = counter.next()
        t = _set_col(t, "meta/episodes/chunk_index", np.full(len(t), C, dtype=np.int64))
        t = _set_col(t, "meta/episodes/file_index", np.full(len(t), F, dtype=np.int64))
        out = dest / DEFAULT_EPISODES_PATH.format(chunk_index=C, file_index=F)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, out)
        buf, buf_mb = [], 0.0

    for si, shard in enumerate(shards):
        for c, f, p in list_cf(shard, "meta/episodes", ".parquet"):
            t = pq.read_table(p)
            if drops is None:
                t = _set_col(t, "episode_index", t["episode_index"].to_numpy() + ep_offs[si])
                t = _set_col(t, "dataset_from_index", t["dataset_from_index"].to_numpy() + idx_offs[si])
                t = _set_col(t, "dataset_to_index", t["dataset_to_index"].to_numpy() + idx_offs[si])
            else:
                ep_new, row_start = drops["ep_new"][si], drops["row_start"][si]
                old = t["episode_index"].to_numpy()
                mask = ep_new[old] >= 0
                if not mask.all():
                    t = t.filter(pa.array(mask))
                    old = t["episode_index"].to_numpy()
                start = row_start[old]
                t = _set_col(t, "episode_index", ep_new[old])
                t = _set_col(t, "dataset_from_index", start)
                t = _set_col(t, "dataset_to_index", start + t["length"].to_numpy())
            pairs = zip(t["data/chunk_index"].to_numpy(), t["data/file_index"].to_numpy())
            mapped = [dmap[(si, dc, dfi)] for dc, dfi in pairs]
            t = _set_col(t, "data/chunk_index", np.array([m[0] for m in mapped], dtype=np.int64))
            t = _set_col(t, "data/file_index", np.array([m[1] for m in mapped], dtype=np.int64))
            for k in video_keys:
                pairs = zip(t[f"videos/{k}/chunk_index"].to_numpy(), t[f"videos/{k}/file_index"].to_numpy())
                mapped = [vmap[(si, k, vc, vf)] for vc, vf in pairs]
                off = np.array([m[2] for m in mapped])
                t = _set_col(t, f"videos/{k}/chunk_index", np.array([m[0] for m in mapped], dtype=np.int64))
                t = _set_col(t, f"videos/{k}/file_index", np.array([m[1] for m in mapped], dtype=np.int64))
                t = _set_col(t, f"videos/{k}/from_timestamp", t[f"videos/{k}/from_timestamp"].to_numpy() + off)
                t = _set_col(t, f"videos/{k}/to_timestamp", t[f"videos/{k}/to_timestamp"].to_numpy() + off)
            n_eps += len(t)
            buf.append(t)
            buf_mb += p.stat().st_size / 2**20
            if buf_mb >= flush_mb:
                flush()
    flush()
    return n_eps


def run_merge(args) -> int:
    out_base = Path(args.out_base)
    dest = Path(args.dest) if args.dest else out_base / "merged"
    shards = discover_shards(out_base)
    if dest.exists():
        if args.resume:
            stray = [*dest.glob("videos/*/chunk-*/*.tmp.mp4"),
                     *dest.glob("data/chunk-*/*.tmp.parquet")]
            for p in stray:
                p.unlink()
            log(f"RESUME: keeping validated existing outputs in {dest}"
                + (f" ({len(stray)} stray temp files removed)" if stray else ""))
        elif not args.overwrite:
            sys.exit(f"{dest} exists; pass --resume to continue it or --overwrite to rebuild")
        else:
            shutil.rmtree(dest)

    infos = [load_info(s) for s in shards]
    video_keys = validate_shards(infos)
    chunks_size = infos[0]["chunks_size"]
    ep_offs = np.cumsum([0] + [i["total_episodes"] for i in infos[:-1]]).tolist()
    idx_offs = np.cumsum([0] + [i["total_frames"] for i in infos[:-1]]).tolist()
    log(f"{len(shards)} shards, {sum(i['total_episodes'] for i in infos)} episodes, "
        f"{sum(i['total_frames'] for i in infos)} frames, video_keys={video_keys}")

    drops = plan_drops(shards, video_keys) if args.drop_invalid else None
    expected_eps = drops["kept_eps"] if drops else sum(i["total_episodes"] for i in infos)
    expected_frames = drops["kept_frames"] if drops else sum(i["total_frames"] for i in infos)

    tasks_df, task_remaps = build_tasks(shards, drops["used_tasks"] if drops else None)
    ann_tables = build_annotation_tables(shards)  # {field: (global_df, per-shard remaps)}
    if ann_tables:
        log("annotation tables: " + ", ".join(f"{f}={len(df)}" for f, (df, _) in ann_tables.items()))
    groups, vmap = plan_videos(shards, video_keys, args.video_mb, chunks_size, args.workers,
                               drops["video_keep"] if drops else None)

    # data: 1:1 source file -> destination file, new numbering, rewritten rows.
    # ``remaps`` per shard: task_index + every annotation <field>_index column.
    data_counter, data_jobs, dmap = Counter(chunks_size), [], {}
    for si, shard in enumerate(shards):
        remaps = {"task_index": task_remaps[si]}
        for field, (_df, rms) in ann_tables.items():
            remaps[f"{field}_index"] = rms[si]
        for c, f, p in list_cf(shard, "data", ".parquet"):
            C, F = data_counter.next()
            dmap[(si, c, f)] = (C, F)
            data_jobs.append((str(p), str(dest / DEFAULT_DATA_PATH.format(chunk_index=C, file_index=F)),
                              ep_offs[si], idx_offs[si], remaps,
                              drops["ep_new"][si] if drops else None,
                              drops["row_start"][si] if drops else None))

    # one pool drives the heavy I/O: every video group + every data rewrite
    n_rows = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {}
        for g in groups:
            dst = dest / DEFAULT_VIDEO_PATH.format(
                video_key=g["key"], chunk_index=g["dst"][0], file_index=g["dst"][1])
            futs[ex.submit(do_video_group, [str(p) for *_, p in g["srcs"]], str(dst),
                           args.copy, expected_dur=g.get("dur"), resume=args.resume)] = "v"
        for job in data_jobs:
            futs[ex.submit(do_data_file, *job, resume=args.resume)] = "d"
        done = n_skip = 0
        for fut in as_completed(futs):
            r = fut.result()  # raises on any worker failure
            if futs[fut] == "d":
                n_rows += r
            elif r == "skip":
                n_skip += 1
            done += 1
            if done % 200 == 0 or done == len(futs):
                log(f"  {done}/{len(futs)} jobs done"
                    + (f" ({n_skip} resumed/skipped)" if n_skip else ""))
    if n_rows != expected_frames:
        sys.exit(f"data rows {n_rows} != expected total_frames {expected_frames}")

    n_eps = merge_episodes_meta(shards, dest, video_keys, dmap, vmap, ep_offs, idx_offs,
                                chunks_size, drops=drops)
    if n_eps != expected_eps:
        sys.exit(f"episode rows {n_eps} != expected total_episodes {expected_eps}")

    write_tasks(tasks_df, dest)
    for field, (df, _rms) in ann_tables.items():
        if df is not None:
            df.to_parquet(dest / "meta" / f"{field}.parquet")
    # global stats: shard stats.json still counts dropped episodes, so shards
    # with drops get their stats re-aggregated from the kept episodes only
    shard_stats = [stats_from_kept_episodes(s, drops["keep"][si])
                   if drops is not None and not drops["keep"][si].all() else load_stats(s)
                   for si, s in enumerate(shards)]
    write_stats(aggregate_stats(shard_stats), dest)
    info = dict(infos[0])
    info.update(total_episodes=expected_eps, total_frames=expected_frames, total_tasks=len(tasks_df),
                splits={"train": f"0:{expected_eps}"}, video_files_size_in_mb=args.video_mb)
    write_info(info, dest)

    report = {
        "dest": str(dest), "shards": [str(s) for s in shards],
        "total_episodes": expected_eps, "total_frames": expected_frames, "total_tasks": len(tasks_df),
        "video_files": {"in": sum(len(g["srcs"]) for g in groups), "out": len(groups)},
        "data_files": len(data_jobs),
        "dropped_episodes": {"count": len(drops["dropped"]) if drops else 0,
                             "list": [{"shard": s, "episode_index": int(e), "source": src}
                                      for s, e, src in (drops["dropped"] if drops else [])]},
    }
    (out_base / "merge_report.json").write_text(json.dumps(report, indent=2))
    log(f"merge done -> {dest}  (videos {report['video_files']['in']} -> "
        f"{report['video_files']['out']} files)")

    if not args.no_verify and not verify(dest, groups, args.verify_groups,
                                         dropped_invalid=drops is not None):
        sys.exit("VERIFY FAILED -- shards kept, merged output is suspect")
    if args.delete_shards:
        if args.no_verify:
            sys.exit("refusing --delete-shards together with --no-verify")
        for s in shards:
            shutil.rmtree(s)
        log(f"deleted {len(shards)} shards")
    return 0


# ------------------------------------------------------------------ verify

def _decode_at(path: str, ts: float):
    import av

    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(round(ts / float(s.time_base))), stream=s, backward=True, any_frame=False)
        for fr in c.decode(video=0):
            if fr.time is not None and fr.time >= ts - 1e-6:
                return fr.to_ndarray(format="rgb24")
    return None


def _count_packets(path: str) -> int:
    import av

    n = 0
    with av.open(path) as c:
        for pkt in c.demux(c.streams.video[0]):
            n += pkt.dts is not None
    return n


def verify(dest: Path, groups: list[dict], k_groups: int, dropped_invalid: bool = False) -> bool:
    import pyarrow.parquet as pq

    ok = True
    info = load_info(dest)

    ep_files = list_cf(dest, "meta/episodes", ".parquet")
    if dropped_invalid:  # no invalid episode may survive the merge
        full = pd.concat([pd.read_parquet(p) for _, _, p in ep_files], ignore_index=True)
        bad, found = np.ones(len(full), bool), False
        for key in PROPRIO_KEYS:
            if f"stats/{key}/min" in full.columns:
                found = True
                bad &= np.array([not (np.any(np.asarray(mn)) or np.any(np.asarray(mx)))
                                 for mn, mx in zip(full[f"stats/{key}/min"], full[f"stats/{key}/max"])])
        if found and bad.any():
            log(f"VERIFY: {int(bad.sum())} invalid (all-zero proprio) episodes survived"); ok = False

    cols = ["episode_index", "length", "dataset_from_index", "dataset_to_index"]
    eps = pd.concat([pd.read_parquet(p, columns=cols) for _, _, p in ep_files], ignore_index=True)
    if not (eps["episode_index"].to_numpy() == np.arange(len(eps))).all():
        log("VERIFY: episode_index is not contiguous 0..N-1"); ok = False
    if len(eps) != info["total_episodes"]:
        log(f"VERIFY: {len(eps)} episode rows != info {info['total_episodes']}"); ok = False
    frm, to = eps["dataset_from_index"].to_numpy(), eps["dataset_to_index"].to_numpy()
    if frm[0] != 0 or not (to - frm == eps["length"].to_numpy()).all() or not (frm[1:] == to[:-1]).all():
        log("VERIFY: dataset_from/to_index not contiguous with lengths"); ok = False

    n_rows = sum(pq.ParquetFile(p).metadata.num_rows for _, _, p in list_cf(dest, "data", ".parquet"))
    if n_rows != info["total_frames"]:
        log(f"VERIFY: data rows {n_rows} != info total_frames {info['total_frames']}"); ok = False

    # concat integrity: sampled groups, packet-count + bit-exact frame at the
    # seam of the LAST source (worst accumulated timestamp offset)
    concat_groups = [g for g in groups if len(g["srcs"]) > 1]
    step = max(1, len(concat_groups) // max(k_groups, 1))
    for g in concat_groups[::step][:k_groups]:
        dst = dest / DEFAULT_VIDEO_PATH.format(
            video_key=g["key"], chunk_index=g["dst"][0], file_index=g["dst"][1])
        srcs = [str(p) for *_, p in g["srcs"]]
        n_dst, n_src = _count_packets(str(dst)), sum(_count_packets(s) for s in srcs)
        if n_dst != n_src:
            log(f"VERIFY: {dst} has {n_dst} packets, sources have {n_src}"); ok = False
            continue
        # the seam offset is recomputed from source durations: if ffconcat had
        # placed the last source anywhere else, the pixel compare below fails
        p_last = g["srcs"][-1][3]
        off = sum(probe_duration_frames(str(p))[0] for *_, p in g["srcs"][:-1])
        a, b = _decode_at(str(p_last), 0.0), _decode_at(str(dst), off)
        if a is None or b is None or not np.array_equal(a, b):
            log(f"VERIFY: seam frame mismatch in {dst} at t={off:.3f}s"); ok = False
    log("verify " + ("PASSED" if ok else "FAILED") +
        f" ({len(concat_groups[::step][:k_groups])} concat groups sampled)")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_base", help="directory containing shard-00, shard-01, ...")
    ap.add_argument("--dest", default=None, help="merged output dir (default <out_base>/merged)")
    ap.add_argument("--video-mb", type=int, default=500, help="target video file size (MB)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="continue into an existing --dest: completed outputs are validated "
                         "(videos: exact size for copied/linked files, container duration vs "
                         "the planned concat total; data: parquet row count) and skipped; "
                         "anything partial/invalid is rebuilt. Requires identical inputs/args "
                         "to the interrupted run (the plan is deterministic).")
    ap.add_argument("--copy", action="store_true", help="copy instead of hardlink for 1-file groups")
    ap.add_argument("--verify-groups", type=int, default=2, help="concat groups to deep-check per run")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--delete-shards", action="store_true", help="rm shards after verify passes")
    ap.add_argument("--drop-invalid", action="store_true",
                    help="exclude episodes with missing video or all-zero state AND action")
    return run_merge(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
