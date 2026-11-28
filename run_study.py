"""One-command runner for the final study (written for Debian 13; also runs on other Linux, macOS or Windows).

    python run_study.py quick            # about 15-30 min: checks that everything works (exploratory numbers)
    python run_study.py full             # the final study: about 6-7 h on 4 workers, 3.5-4 h on 8

Run the same command again to resume after an interruption: finished runs are kept and skipped.
It runs every stage (training, pilots, Part 1, Part 2, report), shows overall progress, writes a log, runs
check_results.py at the end, and packs the files to send back into results_to_send_<mode>.zip.
"""
import argparse
import os
import re
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = {"quick": ROOT / "results" / "quick_check", "full": ROOT / "results" / "final_study"}


def _ensure_utf8():
    """Reports contain characters such as ≥ and →; force UTF-8 so Windows code pages cannot break them."""
    if os.environ.get("PYTHONUTF8") != "1":
        env = dict(os.environ, PYTHONUTF8="1")
        try:
            sys.exit(subprocess.call([sys.executable, *sys.argv], env=env))
        except KeyboardInterrupt:
            sys.exit(130)


def _keep_awake(on):
    """Ask Windows not to sleep while the study runs. On Linux the .sh launchers use systemd-inhibit instead."""
    if os.name == "nt":
        import ctypes
        flags = 0x80000000 | (0x00000001 if on else 0)          # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def _pid_alive(pid):
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259                                         # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _clear_stale_lock(out):
    """A forced stop (closed window, power loss) can leave the lock folder behind. Remove it only if the
    process that created it is no longer running."""
    lock, pid_file = out / ".study-active", out / ".runner.pid"
    if not lock.exists():
        return
    pid = int(pid_file.read_text().strip()) if pid_file.exists() and pid_file.read_text().strip().isdigit() else -1
    if _pid_alive(pid):
        sys.exit(f"Another run is still active in {out} (process {pid}). Wait for it or close it first.")
    print(f"Removing a lock left by an interrupted run in {out}.", flush=True)
    try:
        lock.rmdir()
    except OSError as error:
        sys.exit(f"Could not remove {lock}: {error}. Delete that folder by hand and run again.")


def _expected_counts(mode):
    sys.path.insert(0, str(ROOT))
    from lvtwin.runner import LEVEL_CASES
    from lvtwin.scenarios import load_config
    from lvtwin.study_run import planned_manifest, settings_for, test_jobs
    _, _, study = load_config(ROOT)
    settings = settings_for(study, mode)
    test = len(test_jobs(planned_manifest(study, settings), "all"))
    pilot = 0
    if mode == "full":
        k = study["pilot"]["seeds_per_case"]
        pilot = 2 * 11 * k + sum(k for lv in ("L1P2", "L2") for c in range(1, 15) if c in LEVEL_CASES[lv])
    return test, pilot


def _rows_saved(out):
    """Episode rows already saved in this output folder (test and pilot), read once before the run starts."""
    total = 0
    for name in ("runs.csv", "pilot/runs.csv", "pilot/runs_p2.csv"):
        f = out / name
        if f.is_file():
            with open(f, encoding="utf-8") as fh:
                total += max(0, sum(1 for _ in fh) - 1)
    return total


class Progress:
    """Overall progress, parsed from the runner's own output lines. The result CSVs are never opened while the
    study runs: on Windows an open file would block the runner from replacing it."""
    TODO = re.compile(r"^\[(?P<label>[^\]]+)\] (?P<todo>\d+) runs to do \((?P<done>\d+) already done\)")
    STEP = re.compile(r"^\[(?P<label>[^\]]+)\] (?P<i>\d+)/(?P<n>\d+) done")

    def __init__(self, total, already_done=0):
        self.total, self.base, self.now, self.lock = total, {}, {}, threading.Lock()
        self.already_done = already_done      # rows saved before this start (resume), counted once
        self.first_seen = None

    def feed(self, line):
        m = self.TODO.match(line)
        if m:
            with self.lock:
                self.base[m["label"]] = int(m["done"])
                self.now[m["label"]] = 0
            return
        m = self.STEP.match(line)
        if m:
            with self.lock:
                self.now[m["label"]] = int(m["i"])

    def done(self):
        with self.lock:
            return self.already_done + sum(self.now.values()), sum(self.now.values())


def _monitor(progress, stop, log, interval=60):
    t0 = time.time()
    while not stop.wait(interval):
        done, new = progress.done()
        total = progress.total
        elapsed = time.time() - t0
        rate = new / elapsed if elapsed > 0 else 0
        eta = f"~{(total - done) / rate / 60:.0f} min left" if rate > 0 and done < total else "estimating..."
        bar = "#" * int(30 * done / max(total, 1))
        line = (f"[progress] {done}/{total} episode runs ({100 * done / max(total, 1):.0f} %) "
                f"[{bar:<30}] elapsed {elapsed / 60:.0f} min, {eta}  (model training is not counted)")
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()


def _pack(out, mode):
    """Two zips: the results to send (reports, tables, figures, manifests) and, separately, the per-decision logs.
    The 1-minute traces and the model binary are left out (they can be regenerated)."""
    targets = {"results": ROOT / f"results_to_send_{mode}.zip", "logs": ROOT / f"results_logs_{mode}.zip"}
    with zipfile.ZipFile(targets["results"], "w", zipfile.ZIP_DEFLATED) as main_zip, \
            zipfile.ZipFile(targets["logs"], "w", zipfile.ZIP_DEFLATED) as log_zip:
        for f in sorted(out.rglob("*")):
            rel = f.relative_to(out)
            if f.is_dir() or "timeseries" in rel.parts or f.name.startswith(".") or f.suffix == ".pkl":
                continue
            (log_zip if "logs" in rel.parts else main_zip).write(f, Path(out.name) / rel)
    return targets


def main():
    _ensure_utf8()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["quick", "full", "smoke"], help="quick first, then full")
    parser.add_argument("--workers", type=int, default=None,
                        help="parallel simulations (default: number of CPU threads minus 2, at most 8)")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default results/quick_check or results/final_study)")
    parser.add_argument("--engine", default="opendss", choices=["opendss", "numpy", "auto"],
                        help="power-flow solver; keep opendss for the final study")
    args = parser.parse_args()
    workers = args.workers or max(1, min(8, (os.cpu_count() or 4) - 2))
    out = (args.out or DEFAULT_OUT.get(args.mode, ROOT / "results" / args.mode)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    _clear_stale_lock(out)
    total_test, total_pilot = _expected_counts(args.mode)
    print(f"LV AI Twin final study | mode {args.mode} | {workers} workers | output {out}", flush=True)
    print(f"Planned: {total_test} test runs + {total_pilot} pilot runs, plus model training.", flush=True)
    print("You can close this window to stop; run the same command again to continue.\n", flush=True)

    log = open(out / "run_log.txt", "a", encoding="utf-8")
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} run_study.py {args.mode} workers={workers}\n")
    (out / ".runner.pid").write_text(str(os.getpid()))
    stop = threading.Event()
    progress = Progress(total_test + total_pilot, _rows_saved(out))
    monitor = threading.Thread(target=_monitor, args=(progress, stop, log), daemon=True)
    cmd = [sys.executable, str(ROOT / "run_all.py"), "--mode", args.mode, "--stage", "all",
           "--engine", args.engine, "--workers", str(workers), "--out", str(out)]
    _keep_awake(True)
    t0 = time.time()
    try:
        monitor.start()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in proc.stdout:
            progress.feed(line)
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        code = proc.wait()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue where it stopped.", flush=True)
        code = 130
    finally:
        stop.set()
        _keep_awake(False)
    minutes = (time.time() - t0) / 60
    log.write(f"===== finished with code {code} after {minutes:.1f} min\n")
    log.close()
    if code != 0:
        print(f"\nThe study stopped with an error (code {code}) after {minutes:.0f} min. "
              f"See {out / 'run_log.txt'}. Running the same command again resumes it.", flush=True)
        sys.exit(code)
    print(f"\nAll stages finished in {minutes:.0f} min. Running the final check...\n", flush=True)
    check = subprocess.call([sys.executable, str(ROOT / "check_results.py"), args.mode, "--out", str(out)], cwd=ROOT)
    package = _pack(out, args.mode)
    print(f"\nReport:          {out / 'REPORT.md'}")
    print(f"Part 1 report:   {out / 'PART1_REPORT.md'}")
    print(f"Files to send:   {package['results']}")
    print(f"Decision logs:   {package['logs']} (send too if the upload allows it)")
    sys.exit(check)


if __name__ == "__main__":
    main()
