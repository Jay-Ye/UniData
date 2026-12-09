"""Stage HumanoidEveryday raw ``data.json`` to local disk (parallel).

The raw dataset lives on a latency-bound NFS mount; single-stream reads are
~4 MB/s but ~48 parallel reads sustain 70+ MB/s. The FK post step only needs
``data.json`` (not the ``color/*.jpg`` frames), so this mirrors just the JSON
(~30 GB) plus an EMPTY ``color/`` dir beside each (``discover()`` requires a
``color`` sibling to accept an episode) and ``task_description_dict.json``.

    python tools/HumanoidEveryday/stage_raw_json.py \
        --raw <raw>/HumanoidEveryday --dst <local>/he_raw [--workers 48]

Then run add_fingertips.py with --raw pointing at --dst.
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()

    # Do NOT glob "**" or wildcard past episode_* — either descends into each
    # episode's color/ dir and stat()s millions of jpg frames over NFS (hangs ~1h).
    # Controlled scandir walk instead: episodes are at <Category>/<task>/episode_N
    # or one level deeper (<Category>/<task>/<sub>/episode_N); we treat episode_*
    # dirs as LEAVES and never scandir inside them. Parallel over task dirs.
    print(f"[scan] listing {a.raw} for episode data.json (bounded, no color/) ...", flush=True)
    t0 = time.time()

    def _episode_jsons_under(taskdir: str) -> list[str]:
        res, deeper = [], []
        with os.scandir(taskdir) as it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    if e.name.startswith("episode_"):
                        res.append(os.path.join(e.path, "data.json"))
                    else:
                        deeper.append(e.path)
        for sd in deeper:  # one level deeper (the <task>/<sub>/episode_N layout)
            with os.scandir(sd) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False) and e.name.startswith("episode_"):
                        res.append(os.path.join(e.path, "data.json"))
        return res

    task_dirs: list[str] = []
    with os.scandir(a.raw) as it:
        for cat in it:
            if cat.is_dir(follow_symlinks=False):
                with os.scandir(cat.path) as it2:
                    task_dirs += [t.path for t in it2 if t.is_dir(follow_symlinks=False)]
    srcs = []
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(_episode_jsons_under, task_dirs):
            srcs.extend(r)
    srcs = sorted(srcs)
    print(f"[scan] {len(srcs)} data.json under {len(task_dirs)} task dirs "
          f"in {time.time()-t0:.0f}s", flush=True)

    def one(src: str) -> int:
        if not os.path.exists(src):  # episode dir without a data.json — skip
            return 0
        rel = os.path.relpath(src, a.raw)
        dst = os.path.join(a.dst, rel)
        d = os.path.dirname(dst)
        os.makedirs(os.path.join(d, "color"), exist_ok=True)  # discover() needs a color/ sibling
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
            return 0  # resumable: skip already-copied
        shutil.copyfile(src, dst)
        return 1

    t0 = time.time()
    done = copied = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(one, s) for s in srcs]):
            copied += fut.result()
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(srcs)} ({copied} copied) {time.time()-t0:.0f}s", flush=True)

    # top-level task descriptions (discover/iter_frames read this for instructions)
    tdd = os.path.join(a.raw, "task_description_dict.json")
    if os.path.exists(tdd):
        shutil.copyfile(tdd, os.path.join(a.dst, "task_description_dict.json"))
        print("[stage] copied task_description_dict.json", flush=True)

    print(f"[done] staged {done} episodes ({copied} newly copied) to {a.dst} "
          f"in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
