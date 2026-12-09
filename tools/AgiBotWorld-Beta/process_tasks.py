#!/usr/bin/env python
"""Space-bounded per-task processing of AgiBotWorld-Beta.

The full ``observations/`` folder is ~50 TB -- too big to hold at once. This driver
processes ONE task at a time and frees its raw observations before moving on:

  for each task of a subset:
    1. build an isolated raw-root (symlink the already-local proprio_stats /
       parameters / task_info; the task's observations go under it)
    2. download + extract just that task's observations (or reuse if already local):
       --dl-workers tars at a time (a single hf stream is far from line rate and
       stalls for minutes), each tar extracted the moment it lands
    3. convert.py -> per-task shards; meanwhile the tar queue keeps downloading the
       next --prefetch tasks -- in task order, so workers concentrate on the tars
       of the NEXT task before touching later ones
    4. move the shards into a shared COLLECT dir (renamed shard-<task>_NN)
    5. delete the task's raw observations  ->  peak disk = 1 + --prefetch tasks
  then once, over all collected shards:
    6. aggregate_shards.py -> merged        7. compute_norm_stats.py

Pure orchestration around the existing convert.py / aggregate_shards.py /
compute_norm_stats.py -- it does NOT touch conversion code. Resumable at two levels:
a task whose shards are already in COLLECT is skipped, and within a task every
downloaded+extracted tar leaves a <tar>.done marker in staging/raw_<task>, so an
interrupted (or failed) download resumes at the first unfinished tar instead of
refetching the whole task. Re-run with --only-aggregate to (re)merge.

Usage:
  python tools/AgiBotWorld-Beta/process_tasks.py --subset gripper \
      --raw-store <raw>/AgiBotWorld-Beta \
      --work     <out>/AgiBotWorld-Beta-gripper \
      --n-shards 8 --workers 12
      # --tasks 327 351 ...   limit to specific tasks
      # --reverse             process last-to-first: run a second machine with this
      #                       against the same --work; both skip tasks the other has
      #                       collected and meet in the middle. Give BOTH machines
      #                       --skip-aggregate and aggregate once at the end.
      # --prefetch 3          stage this many upcoming tasks in the tar queue (0 = off)
      # --dl-workers 4        parallel tar downloads (task-ordered queue)
      # --skip-aggregate      only convert (aggregate later)
      # --only-aggregate      skip conversion, just aggregate + stats what's collected
      # --keep-raw            don't delete downloaded observations after convert

  python tools/AgiBotWorld-Beta/process_tasks.py --subset dexhand \
      --raw-store <raw>/AgiBotWorld-Beta \
      --work     <out>/AgiBotWorld-Beta-dexhand \
      --n-shards 8 --workers 12
"""
from __future__ import annotations

import argparse
import glob
import json
import os

# This driver NEEDS the Hub (list_repo_tree + hf download); the docker image and
# the conversion lane default HF_HUB_OFFLINE=1, and huggingface_hub freezes the
# flag into its constants at import time -- so force it OFF before any hub import.
# The convert.py subprocess gets its offline default back explicitly (convert_task).
os.environ["HF_HUB_OFFLINE"] = "0"

import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from unidata.converters.agibotworld import _subset_for_task  # noqa: E402

HF_REPO = "agibot-world/AgiBotWorld-Beta"
AUX_DIRS = ("proprio_stats", "parameters", "task_info")  # already local; symlinked per task


# ANSI color codes per kind of event; off when stdout is not a tty (e.g. piped to a
# log file) unless FORCE_COLOR=1. NO_COLOR=1 disables unconditionally.
_COLOR = (sys.stdout.isatty() or os.environ.get("FORCE_COLOR")) and not os.environ.get("NO_COLOR")
HDR, FETCH, PREFETCH, OK, FAIL, DIM = "1;36", "33", "35", "1;32", "1;31", "2"


def log(msg, c=None):
    line = f"[process +{time.strftime('%H:%M:%S')}] {msg}"
    print(f"\033[{c}m{line}\033[0m" if c and _COLOR else line, flush=True)


def run(cmd, **kw):
    log("$ " + " ".join(cmd), DIM)
    return subprocess.run(cmd, check=True, **kw)


def local_tasks(raw_store, subset):
    """Tasks of ``subset`` listed in task_info/ (task_<id>.json). proprio_stats has
    extra tasks with no task_info/observations, so it is NOT the source of truth."""
    names = sorted(os.listdir(os.path.join(raw_store, "task_info")))
    tasks = [n[len("task_"):-len(".json")] for n in names
             if n.startswith("task_") and n.endswith(".json")]
    return [t for t in tasks if _subset_for_task(t) == subset]


# ------------------------------------------------------------------ per task
def build_raw_root(raw_store, staging, task):
    """Isolated raw-root for one task: real observations/ dir + symlinked aux dirs, so
    the converter's ``discover`` (glob observations/*/*) only ever sees this task.
    Idempotent: an existing dir (from an interrupted run) is KEPT -- its <tar>.done
    markers are what lets fetch_tar resume; the one tar that died mid-extract has no
    marker and is simply re-extracted over its partial files."""
    raw = os.path.join(staging, f"raw_{task}")
    os.makedirs(os.path.join(raw, "observations"), exist_ok=True)
    for aux in AUX_DIRS:
        p = os.path.join(raw, aux)
        if not os.path.lexists(p):
            os.symlink(os.path.join(raw_store, aux), p)
    return raw


def reuse_local(raw_store, raw, task):
    """Symlink the shared store's already-extracted observations if present."""
    shared = os.path.join(raw_store, "observations", task)
    if os.path.isdir(shared) and any(
        os.path.isdir(os.path.join(shared, e, "videos")) for e in os.listdir(shared)
    ):
        log(f"task {task}: reusing already-local observations", FETCH)
        link = os.path.join(raw, "observations", task)
        if not os.path.lexists(link):
            os.symlink(shared, link)
        return True
    return False


def list_task_tars(task):
    """This task's observation tars on the Hub, in name order."""
    from huggingface_hub import HfApi
    entries = HfApi().list_repo_tree(HF_REPO, f"observations/{task}", repo_type="dataset")
    tars = sorted(e.path for e in entries if e.path.endswith(".tar"))
    if not tars:
        raise RuntimeError(f"task {task}: no observation tars on the Hub")
    return tars


def fetch_tar(raw, path):
    """Download ONE tar into the raw-root, extract it, delete it. One tar per pool
    worker => a task's tars download in parallel, and extraction of tar k overlaps
    the download of tar k+1. A ``<tar>.done`` marker written AFTER the extract makes
    this resumable at tar granularity: an interrupted run redoes only the unmarked
    tars (the marker is a plain file, so the converter's discover -- which requires
    an episode dir with videos/ -- never sees it)."""
    done = os.path.join(raw, path + ".done")
    if os.path.exists(done):
        log(f"resume: {path} already extracted, skip", DIM)
        return
    tar = os.path.join(raw, path)
    # Attempt 1 -- hf_transfer/xet: SHORT cap (default 20m) so a choked xet download
    # (xet-read-token 502s / dead connections) fails FAST to the fallback. Attempt 2 --
    # standard HTTPS: resumes the same partial, reliable but SLOW, so it gets a LONG cap
    # (default 2h). The largest tars (~48GB) genuinely need >20m over plain HTTPS -- a
    # short cap here was killing legit-but-slow downloads and failing whole giant tasks.
    attempts = [("1", os.environ.get("TAR_FETCH_TIMEOUT", "1200")),
                ("0", os.environ.get("TAR_FETCH_TIMEOUT_XETOFF", "7200"))]
    for attempt, (xet, tmo) in enumerate(attempts):
        env = {**os.environ, "HF_HUB_OFFLINE": "0", "HF_HUB_ENABLE_HF_TRANSFER": xet}
        try:
            run(["timeout", tmo, "hf", "download", HF_REPO, path,
                 "--repo-type", "dataset", "--local-dir", raw], env=env)
            break
        except subprocess.CalledProcessError:
            if attempt == len(attempts) - 1:  # both backends failed -> real failure
                raise
            log(f"retry {path} with hf_transfer OFF ({attempts[1][1]}s cap; "
                f"xet choked or too slow)", FAIL)
    run(["tar", "xf", tar, "-C", os.path.dirname(tar)])
    os.remove(tar)  # free the tar right after extraction
    open(done, "w").close()


class Prefetcher:
    """Global pool of tar-level download workers. Tars are enqueued strictly in task
    order (FIFO), so parallelism concentrates on the earliest task's tars; a later
    task's tars only start once the earlier task occupies fewer workers than exist."""

    def __init__(self, raw_store, staging, workers):
        self.raw_store, self.staging = raw_store, staging
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.futs = {}  # task -> (raw_root, [one future per tar])

    def submit(self, task):
        """Enqueue all of ``task``'s tars. Raises if the Hub listing fails."""
        if task in self.futs:
            return
        raw = build_raw_root(self.raw_store, self.staging, task)
        if reuse_local(self.raw_store, raw, task):
            self.futs[task] = (raw, [])
            return
        tars = list_task_tars(task)
        log(f"prefetch: task {task} queued ({len(tars)} tars)", PREFETCH)
        self.futs[task] = (raw, [self.pool.submit(fetch_tar, raw, p) for p in tars])

    def has(self, task):
        return task in self.futs

    def get(self, task):
        """Block until ``task`` is fully fetched; returns its raw-root or re-raises
        the first tar failure. Waits for ALL its tars either way, so nothing is
        still writing into the raw dir when the caller deletes/rebuilds it."""
        raw, futs = self.futs.pop(task)
        wait(futs)
        for f in futs:
            f.result()
        return raw

    def shutdown(self):
        """Stop the pool (queued tars are cancelled, in-flight ones finish and leave
        their .done marker). Raw dirs of still-staged tasks are KEPT -- they are the
        tar-level resume state for the next run."""
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.futs:
            log(f"prefetch: kept {len(self.futs)} staged raw dir(s) for resume", PREFETCH)


def fetch_task_inline(raw_store, staging, task, workers):
    """Blocking fetch of one task with its own tar pool -- used for the first task
    (nothing prefetched yet) and as the retry when a prefetch failed."""
    raw = build_raw_root(raw_store, staging, task)
    if reuse_local(raw_store, raw, task):
        return raw
    tars = list_task_tars(task)
    log(f"task {task}: fetching {len(tars)} tars in-line", FETCH)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in [ex.submit(fetch_tar, raw, p) for p in tars]:
            f.result()
    return raw


def convert_task(subset, raw, out, n_shards, extra):
    subprocess.run(["rm", "-rf", out])
    cmd = [sys.executable, os.path.join(REPO, "scripts", "convert.py"),
           f"agibotworld_{subset}", raw, out, str(n_shards),
           "--video-files-size-in-mb", "1", *extra]
    # conversion works on local files only -> restore its offline default (the
    # driver itself runs with HF_HUB_OFFLINE=0, see module top)
    env = {**os.environ, "PYTHONBREAKPOINT": "0", "HF_HUB_OFFLINE": "1"}
    run(cmd, env=env)


def collect_shards(out, collect, task):
    """Move this task's non-empty shards into the shared collect dir, renamed
    shard-<task>_NN (unique + sorts deterministically for aggregate). Two-phase:
    the slow moves go to dot-prefixed temp names (invisible to task_done's and
    aggregate's shard-* globs), then all are committed with near-instant renames --
    so a crash mid-collect can no longer leave a half-moved task that task_done
    would count as complete. Returns ``(n_shards, n_episodes)`` moved."""
    os.makedirs(collect, exist_ok=True)
    for stale in glob.glob(os.path.join(collect, f".incoming-{task}_*")):
        shutil.rmtree(stale)  # leftover of a crash mid-collect; the task reconverted
    staged = []  # (tmp path, final path, episodes)
    for sh in sorted(glob.glob(os.path.join(out, "shard-*"))):
        info = os.path.join(sh, "meta", "info.json")
        if not os.path.exists(info):
            continue
        ne = json.load(open(info)).get("total_episodes", 0)
        if ne == 0:
            continue  # skip empty shards (fewer episodes than n_shards)
        nn = os.path.basename(sh).split("-", 1)[1]
        tmp = os.path.join(collect, f".incoming-{task}_{nn}")
        shutil.move(sh, tmp)
        staged.append((tmp, os.path.join(collect, f"shard-{task}_{nn}"), ne))
    for tmp, final, _ in staged:
        os.rename(tmp, final)
    return len(staged), sum(ne for _, _, ne in staged)


def task_done(collect, task):
    return bool(glob.glob(os.path.join(collect, f"shard-{task}_*")))


# Deleting a big task's raw observations over NFS is an unlink storm that can block
# the driver for HOURS (observed 2-4h on 3k-8k-episode tasks) while fully-staged
# work waits. Run deletions in background threads; join them at the end of the
# conversion phase so an exiting driver never abandons a half-deleted dir.
_rm_threads: list = []


def rm_async(path):
    import threading
    t = threading.Thread(target=shutil.rmtree, args=(path,),
                         kwargs={"ignore_errors": True}, daemon=False)
    t.start()
    _rm_threads.append(t)


def sweep_stale_raw(staging, collect):
    """Startup cleanup: raw_<task> dirs whose task is already collected are leftovers
    (killed driver / previously-backgrounded delete) -- remove them in background."""
    for raw in glob.glob(os.path.join(staging, "raw_*")):
        if task_done(collect, os.path.basename(raw)[4:]):
            log(f"sweeping stale {os.path.basename(raw)} (task already collected)", DIM)
            rm_async(raw)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", choices=("gripper", "dexhand"), required=True)
    ap.add_argument("--raw-store", required=True, help="AgiBotWorld-Beta dir (has proprio_stats/parameters/task_info)")
    ap.add_argument("--work", required=True, help="working dir: holds COLLECT shards + staging + merged")
    ap.add_argument("--tasks", nargs="*", default=None, help="specific task ids (default: all local of subset)")
    ap.add_argument("--reverse", action="store_true",
                    help="process tasks last-to-first. Run one machine normally and another "
                         "with --reverse against the same --work: they skip each other's "
                         "collected tasks and meet in the middle, no coordination needed.")
    ap.add_argument("--n-shards", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12, help="aggregate workers")
    ap.add_argument("--video-mb", type=int, default=500, help="aggregate --video-mb")
    ap.add_argument("--convert-extra", nargs="*", default=[], help="extra flags forwarded to convert.py")
    ap.add_argument("--prefetch", type=int, default=3,
                    help="stage this many upcoming tasks' tars in the download queue "
                         "(0 disables; peak disk = 1 + N tasks)")
    ap.add_argument("--dl-workers", type=int, default=4,
                    help="parallel tar downloads; tars are queued in task order, so "
                         "these concentrate on the next task's tars first")
    ap.add_argument("--keep-raw", action="store_true", help="don't delete downloaded observations")
    ap.add_argument("--skip-aggregate", action="store_true")
    ap.add_argument("--only-aggregate", action="store_true")
    args = ap.parse_args()

    collect = os.path.join(args.work, "collect")
    # staging is per-machine: two runs sharing --work (e.g. one --reverse) must not
    # race on the same raw_<task>/out_<task> when they meet in the middle. collect
    # stays shared -- that is the coordination point.
    staging = os.path.join(args.work, "staging", socket.gethostname())
    dest = os.path.join(args.work, "merged")
    os.makedirs(staging, exist_ok=True)

    tasks = args.tasks or local_tasks(args.raw_store, args.subset)
    tasks = [t for t in tasks if _subset_for_task(t) == args.subset]  # guard explicit list
    if args.reverse:
        tasks = tasks[::-1]
    log(f"subset={args.subset}: {len(tasks)} tasks{' (REVERSE order)' if args.reverse else ''} "
        f"-> {collect}", HDR)

    if not args.only_aggregate:
        sweep_stale_raw(staging, collect)
        pending = []  # (index in full list, task) of tasks to convert THIS run
        for i, task in enumerate(tasks, 1):
            if task_done(collect, task):
                log(f"[{i}/{len(tasks)}] task {task}: already collected, skip", DIM)
            else:
                pending.append((i, task))
        todo = len(pending)
        t_start = time.time()
        processed = c_eps = c_shards = n_fail = 0
        pf = Prefetcher(args.raw_store, staging, args.dl_workers)

        def top_up(j):
            """Keep the next --prefetch pending tasks' tars in the download queue."""
            for _, t in pending[j + 1 : j + 1 + args.prefetch]:
                try:
                    pf.submit(t)
                except Exception as e:  # e.g. Hub listing failed; retried in-line later
                    log(f"prefetch: task {t} submit failed ({type(e).__name__}: {e})", FAIL)

        try:
            for j, (i, task) in enumerate(pending):
                if task_done(collect, task):  # collected by the opposite-direction run meanwhile
                    log(f"[{i}/{len(tasks)}] task {task}: collected by another run, skip", DIM)
                    todo -= 1
                    top_up(j)
                    continue
                el = (time.time() - t_start) / 60
                eta = (el / processed * (todo - processed)) if processed else 0
                log(f"===== [{i}/{len(tasks)}] task {task} | run {processed}/{todo} done, "
                    f"{el:.0f}m elapsed, ETA ~{eta:.0f}m =====", HDR)
                raw = None
                out = os.path.join(staging, f"out_{task}")
                if pf.has(task):  # this task's tars sit at the head of the queue
                    try:
                        raw = pf.get(task)
                        log(f"task {task}: prefetched observations ready", PREFETCH)
                    except Exception as e:
                        # keep the raw dir: the in-line retry resumes at the failed
                        # tar via the .done markers instead of refetching everything
                        log(f"task {task}: prefetch FAILED ({type(e).__name__}: {e}) -- refetching in-line", FAIL)
                ok = False
                try:
                    if raw is None:
                        raw = fetch_task_inline(args.raw_store, staging, task, args.dl_workers)
                    top_up(j)  # queue upcoming tasks' tars while this one converts
                    convert_task(args.subset, raw, out, args.n_shards, args.convert_extra)
                    n, eps = collect_shards(out, collect, task)
                    ok = True
                    processed += 1; c_eps += eps; c_shards += n
                    log(f"[OVERALL] task {task}: +{n} shards ({eps} eps) | run {processed}/{todo} tasks, "
                        f"{c_eps} eps, {c_shards} shards collected | {(time.time()-t_start)/60:.0f}m", OK)
                except Exception as e:
                    n_fail += 1
                    log(f"task {task}: FAILED ({type(e).__name__}: {e}) -- skipping ({n_fail} failed so far)", FAIL)
                    top_up(j)  # even on failure, keep the queue rolling
                finally:
                    # success: raw observations served their purpose -> free the disk
                    # (in background: an NFS unlink storm must not block the pipeline).
                    # failure: KEEP the raw dir; its <tar>.done markers let the next
                    # run resume this task's download instead of restarting it.
                    if ok and not args.keep_raw:
                        rm_async(os.path.join(staging, f"raw_{task}"))
                    elif not ok:
                        log(f"task {task}: keeping staging/raw_{task} for tar-level resume", DIM)
                    shutil.rmtree(out, ignore_errors=True)
        finally:
            pf.shutdown()  # drops any prefetches still in flight
            for t in _rm_threads:  # never exit with a half-deleted raw dir
                t.join()
        log(f"[OVERALL] conversion phase done: {processed}/{todo} tasks converted, {n_fail} failed, "
            f"{c_eps} episodes, {(time.time()-t_start)/60:.0f}m", OK)

    n_shards_total = len(glob.glob(os.path.join(collect, "shard-*")))
    log(f"collected {n_shards_total} shards total in {collect}", HDR)
    if args.skip_aggregate or n_shards_total < 2:
        log("skipping aggregate" + ("" if not args.skip_aggregate else " (--skip-aggregate)"))
        return
    log("===== aggregate =====", HDR)
    run([sys.executable, os.path.join(REPO, "scripts", "aggregate_shards.py"),
         collect, "--dest", dest, "--workers", str(args.workers), "--video-mb", str(args.video_mb),
         "--overwrite"])
    log("===== compute_norm_stats =====", HDR)
    run([sys.executable, os.path.join(REPO, "scripts", "compute_norm_stats.py"), dest],
        env={**os.environ, "PYTHONBREAKPOINT": "0"})
    log(f"DONE -> {dest}", OK)


if __name__ == "__main__":
    main()
