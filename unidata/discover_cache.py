"""Cache the (slow) converter ``discover()`` episode list per dataset.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import time
from pathlib import Path


def _fingerprint(raw_abs: str) -> tuple:
    try:
        st = os.stat(raw_abs)
    except OSError:
        return (-1, 0.0)
    return (st.st_nlink, round(st.st_mtime, 3))


def cached_discover(conv, raw_root: str) -> list:
    """Return ``conv.discover(raw_root)``, cached per (converter, subset, raw_root).

    Honours ``conv.subset`` (set before this call), so subset-filtered lists cache
    separately. Stores the FULL discover() result -- ``max_episodes`` slicing is the
    caller's job, so different limits share one cache.
    """
    raw_abs = os.path.abspath(raw_root)
    sub = getattr(conv, "subset", None) or "all"
    cache_dir = Path(os.environ.get(
        "UNIDATA_DISCOVER_CACHE_DIR", os.path.expanduser("~/.cache/unidata/discover")))
    h = hashlib.sha1(raw_abs.encode()).hexdigest()[:12]
    cache_file = cache_dir / f"{type(conv).__name__}__{sub}__{h}.pkl"
    fp = _fingerprint(raw_abs)
    refresh = os.environ.get("UNIDATA_DISCOVER_REFRESH", "0") == "1"

    if not refresh and cache_file.exists():
        try:
            obj = pickle.loads(cache_file.read_bytes())
            if obj.get("raw") == raw_abs and tuple(obj.get("fingerprint", ())) == fp:
                refs = obj["refs"]
                print(f"[discover] cache hit: {len(refs)} episodes ({cache_file})", flush=True)
                return refs
            print("[discover] cache stale (raw_root changed) -> rescanning", flush=True)
        except Exception:
            print("[discover] cache unreadable -> rescanning", flush=True)

    t0 = time.time()
    refs = conv.discover(raw_root)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")  # unique tmp -> atomic os.replace
        tmp.write_bytes(pickle.dumps({"raw": raw_abs, "fingerprint": fp, "refs": refs}))
        os.replace(tmp, cache_file)
        print(f"[discover] scanned {len(refs)} episodes in {(time.time()-t0)/60:.1f}m; cached -> {cache_file}", flush=True)
    except Exception as e:  # cache is an optimization, never fatal
        print(f"[discover] WARN: could not write cache ({e}); continuing", flush=True)
    return refs
