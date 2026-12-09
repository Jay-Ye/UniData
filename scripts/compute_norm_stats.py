"""Offline per-feature normalization stats for converted LeRobot v3 datasets.

Exact over the full columns, so it is slow and memory-hungry on the largest datasets.
"""
from __future__ import annotations
import argparse, json, os, tempfile, time
from pathlib import Path

import numpy as np
from tqdm import tqdm
import pyarrow as pa
import pyarrow.parquet as pq

IGNORE = -1000.0          # per-hand missing/out-of-view sentinel (see converters/egoverse.py)
_IGNORE_TOL = 0.5         # band around the sentinel; real normalized features never land here


def _flat_column(table: pa.Table, key: str) -> np.ndarray:
    """LeRobot low-dim column -> (rows, width) ndarray; nested/fixed lists flattened row-major."""
    arr = table.column(key).combine_chunks()
    while pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type) or pa.types.is_fixed_size_list(arr.type):
        arr = arr.flatten()
    flat = arr.to_numpy(zero_copy_only=False)
    nrows = table.num_rows
    if nrows == 0 or flat.size % nrows:
        raise ValueError(f"{key!r}: ragged column ({flat.size} values / {nrows} rows)")
    return flat.reshape(nrows, flat.size // nrows)


_QUANTILES = (("q01", 0.01), ("q10", 0.10), ("q50", 0.50), ("q90", 0.90), ("q99", 0.99))
# Full vanilla per-feature stat key set (count is handled at merge time).
_STAT_KEYS = ("mean", "std", "min", "max", "q01", "q10", "q50", "q90", "q99")


class _Moments:
    """Streaming per-dim count/mean/M2/min/max over (N, width) chunks, EXCLUDING
    the IGNORE (-1000) sentinel per element. Chunks merge via Chan et al.'s
    parallel variance update, so mean/std are exact regardless of chunking."""
    __slots__ = ("n", "mean", "M2", "mn", "mx", "rows", "masked_any")

    def __init__(self, width: int):
        self.n = np.zeros(width)
        self.mean = np.zeros(width)
        self.M2 = np.zeros(width)
        self.mn = np.full(width, np.inf)
        self.mx = np.full(width, -np.inf)
        self.rows = 0
        self.masked_any = False

    def update(self, chunk: np.ndarray) -> None:
        chunk = chunk.astype(np.float64, copy=False)
        keep = np.abs(chunk - IGNORE) > _IGNORE_TOL
        if not keep.all():
            self.masked_any = True
        n_c = keep.sum(axis=0).astype(np.float64)
        sum_c = np.where(keep, chunk, 0.0).sum(axis=0)
        mean_c = np.divide(sum_c, n_c, out=np.zeros_like(sum_c), where=n_c > 0)
        M2_c = (np.where(keep, chunk - mean_c, 0.0) ** 2).sum(axis=0)
        tot = self.n + n_c
        w = np.divide(n_c, tot, out=np.zeros_like(tot), where=tot > 0)
        delta = mean_c - self.mean
        self.mean += delta * w
        self.M2 += M2_c + delta * delta * self.n * w
        self.n = tot
        self.mn = np.minimum(self.mn, np.where(keep, chunk, np.inf).min(axis=0, initial=np.inf))
        self.mx = np.maximum(self.mx, np.where(keep, chunk, -np.inf).max(axis=0, initial=-np.inf))
        self.rows += chunk.shape[0]


class _Hist:
    """Pass-2 per-dim histogram over the pass-1 [min, max] range. Quantiles are
    read off the CDF with numpy-style rank interpolation, accurate to one bin
    width, i.e. (max - min) / bins per dim."""
    __slots__ = ("lo", "binw", "bins", "counts")

    def __init__(self, moments: _Moments, bins: int):
        width = len(moments.mn)
        self.lo = np.where(np.isfinite(moments.mn), moments.mn, 0.0)
        hi = np.where(np.isfinite(moments.mx), moments.mx, 0.0)
        self.binw = (hi - self.lo) / bins
        self.bins = bins
        self.counts = np.zeros((width, bins), dtype=np.int64)

    def update(self, chunk: np.ndarray) -> None:
        chunk = chunk.astype(np.float64, copy=False)
        keep = np.abs(chunk - IGNORE) > _IGNORE_TOL
        with np.errstate(divide="ignore", invalid="ignore"):
            idx = (chunk - self.lo) / self.binw
        idx = np.nan_to_num(idx, nan=0.0, posinf=0.0, neginf=0.0)  # constant dims (binw 0) -> bin 0
        idx = np.clip(idx.astype(np.int64), 0, self.bins - 1)
        gidx = (idx + np.arange(chunk.shape[1]) * self.bins)[keep]
        if gidx.size:
            self.counts += np.bincount(gidx, minlength=self.counts.size).reshape(self.counts.shape)

    def _value_at_rank(self, d: int, cum: np.ndarray, i: float) -> float:
        """Estimated value of the (0-indexed) rank-``i`` kept sample of dim ``d``,
        spread uniformly within its bin."""
        b = min(int(np.searchsorted(cum, i, side="right")), self.bins - 1)
        inbin = (i - (cum[b] - self.counts[d][b]) + 0.5) / self.counts[d][b]
        return float(self.lo[d] + (b + inbin) * self.binw[d])

    def quantile(self, q: float) -> np.ndarray:
        """Per-dim quantile matching numpy's linear interpolation: estimate the
        values at ranks floor(r) and floor(r)+1 separately and interpolate
        between them. Interpolating within a single bin instead would be off by
        the gap between adjacent order statistics wherever samples are sparse
        (tails), which can span many bins. No-data dims return 0."""
        out = np.zeros(len(self.lo))
        for d in range(len(self.lo)):
            c = self.counts[d]
            t = int(c.sum())
            if t == 0:
                continue
            if self.binw[d] == 0:
                out[d] = self.lo[d]
                continue
            cum = np.cumsum(c)
            r = q * (t - 1)
            lo_v = self._value_at_rank(d, cum, np.floor(r))
            frac = r - np.floor(r)
            out[d] = lo_v if frac <= 0 else lo_v + frac * (self._value_at_rank(d, cum, np.floor(r) + 1) - lo_v)
        return out


def _finalize(moments: _Moments, hist: _Hist) -> dict:
    """Assemble the full vanilla stat key set. Dims that are entirely sentinel
    fall back to identity (mean 0 / std 1) so normalization is a no-op there."""
    ok = moments.n > 0
    var = np.divide(moments.M2, moments.n, out=np.zeros_like(moments.M2), where=ok)
    out = dict(
        mean=np.where(ok, moments.mean, 0.0).tolist(),
        std=np.where(ok, np.sqrt(np.maximum(var, 0.0)), 1.0).tolist(),
        min=np.where(ok, moments.mn, 0.0).tolist(),
        max=np.where(ok, moments.mx, 0.0).tolist(),
    )
    for key, qq in _QUANTILES:
        out[key] = np.where(ok, hist.quantile(qq), 0.0).tolist()
    if moments.masked_any:
        out["ignore_value"] = IGNORE
    return out


def _reshape_stat(flat: list, shape: tuple) -> list:
    """Lay a flat per-dim stat out in the feature's declared shape (matrices nest
    NxM, matching vanilla). 1-D features and any column whose stat width doesn't
    match prod(shape) stay FLAT."""
    arr = np.asarray(flat, dtype=np.float64)
    if len(shape) > 1 and arr.size == int(np.prod(shape)):
        return arr.reshape(shape).tolist()
    return arr.tolist()


def _merge_into_stats_json(path: Path, stats: dict, shapes: dict, nrows: int) -> None:
    """Merge sentinel/pose-aware per-feature stats INTO the official vanilla
    ``meta/stats.json``: overwrite mean/std/min/max/q01..q99 for the float features
    (laid out in their declared shape) while preserving every other entry (video /
    index features, the ``count`` field, vanilla's nested layout). One stats file,
    vanilla-faithful."""
    try:
        existing = json.loads(path.read_text()) if path.exists() else {}
    except (json.JSONDecodeError, OSError):
        existing = {}
    for k, full in stats.items():
        shape = tuple(shapes.get(k) or (len(full["mean"]),))
        entry = existing.get(k) or {}
        for sk in _STAT_KEYS:
            entry[sk] = _reshape_stat(full[sk], shape)
        if "ignore_value" in full:
            entry["ignore_value"] = float(full["ignore_value"])
        entry.setdefault("count", [int(nrows)])
        existing[k] = entry
    _write_atomic(path, json.dumps(existing))


def _write_atomic(path: Path, payload: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_columns(f: Path, lowdim: list[str]) -> dict[str, np.ndarray]:
    table = pq.read_table(f, columns=lowdim)
    return {k: _flat_column(table, k) for k in lowdim}


def process_root(root: Path, bins: int) -> bool:
    t0 = time.monotonic()
    if not (root / "meta" / "info.json").exists():
        print(f"SKIP {root} (no meta/info.json; conversion not finalized)")
        return True

    # Float low-dim columns to stat: info.json features whose dtype contains 'float'.
    info = json.loads((root / "meta" / "info.json").read_text())
    lowdim = [k for k, v in info["features"].items() if "float" in v["dtype"]]
    if not lowdim:
        print(f"FAIL {root}: no float low-dim features in info.json")
        return False

    files = sorted(root.glob("data/chunk-*/*.parquet"))

    # Pass 1: exact streaming moments + min/max, one file in memory at a time.
    moments: dict[str, _Moments] = {}
    bad: set[Path] = set()
    skipped = 0
    for f in tqdm(files, desc=f"{root.name} 1/2 moments", total=len(files)):
        try:
            cols = _read_columns(f, lowdim)
        except Exception as e:  # partially written newest parquet etc. — skip, never abort the root
            skipped += 1
            bad.add(f)
            print(f"  WARN {root.name}: skipping {f.relative_to(root)}: {e}", flush=True)
            continue
        for k, c in cols.items():
            if k not in moments:
                moments[k] = _Moments(c.shape[1])
            moments[k].update(c)

    for k in lowdim:
        if k not in moments or moments[k].rows == 0:
            print(f"FAIL {root}: no rows accumulated for {k!r} ({skipped} files skipped)")
            return False

    # Pass 2: histograms over the pass-1 [min, max] ranges -> quantiles
    # (per-dim error <= (max-min)/bins).
    hists = {k: _Hist(m, bins) for k, m in moments.items()}
    for f in tqdm(files, desc=f"{root.name} 2/2 quantiles", total=len(files)):
        if f in bad:
            continue
        try:
            cols = _read_columns(f, lowdim)
        except Exception as e:
            skipped += 1
            print(f"  WARN {root.name}: skipping {f.relative_to(root)} in pass 2: {e}", flush=True)
            continue
        for k, c in cols.items():
            hists[k].update(c)

    stats = {k: _finalize(moments[k], hists[k]) for k in lowdim}
    nrows = max(moments[k].rows for k in lowdim)

    # Sanity flag for the human eyeball: a q01..q99 body squeezed into <1% of
    # [min, max] almost always means an unmasked invalid/filler value (e.g. the
    # 1e9 spikes in egoverse eye_gaze) stretching the range -- which also caps
    # quantile resolution at (max-min)/bins there. Fix the converter, re-run.
    for k in lowdim:
        s = stats[k]
        sus = [d for d in range(len(s["min"]))
               if s["max"][d] - s["min"][d] > 0
               and s["q99"][d] - s["q01"][d] < 0.01 * (s["max"][d] - s["min"][d])]
        if sus:
            print(f"  WARN {root.name}: {k} dims {sus}: q01..q99 spans <1% of [min, max]"
                  f" -- check for unmasked invalid values", flush=True)

    # Merge the sentinel/pose-aware stats INTO the dataset's official vanilla
    # meta/stats.json (laid out in each feature's declared shape).
    shapes = {k: tuple(info["features"][k].get("shape") or ()) for k in lowdim}
    _merge_into_stats_json(root / "meta" / "stats.json", stats, shapes, nrows)
    print(f"PASS {root} rows={nrows} cols={len(stats)} skipped_files={skipped} "
          f"bins={bins} ({time.monotonic() - t0:.0f}s)")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", help="merged dataset roots (meta/info.json + data/chunk-*/)")
    ap.add_argument("--bins", type=int, default=8192,
                    help="histogram bins per dim for streaming quantiles; per-dim "
                         "quantile error <= (max-min)/bins (default: %(default)s)")
    # Deprecated/ignored: kept so old invocations don't break.
    ap.add_argument("--max-quantile-rows", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.max_quantile_rows is not None or args.seed is not None:
        print("note: --max-quantile-rows/--seed are ignored (streaming histogram quantiles now).")

    results = [process_root(Path(r), args.bins) for r in args.roots]
    print(f"--- {sum(results)}/{len(results)} roots OK ({len(results) - sum(results)} FAIL)")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
