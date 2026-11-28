"""Progress lines with an estimated time left, for the long Python-first stages.

    [act] 37/120 done (31 ok, 4 rejected, 2 retry later) | 9 running | 1h05m so far | about 2h40m left

Printed after every finished item and every ``every_s`` seconds while things run, and also written to
<reports_dir>/progress_<stage>.txt so you can check it from a file.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

log = logging.getLogger("progress")


def _fmt(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


class Progress:
    def __init__(self, stage: str, total: int, report_dir: Path | None = None, every_s: float = 60.0):
        self.stage, self.total = stage, total
        self.t0 = time.monotonic()
        self.done = self.skipped = 0
        self.counts: dict[str, int] = {}
        self.running: dict[str, float] = {}
        self.lock = threading.Lock()
        self.file = (report_dir / f"progress_{stage}.txt") if report_dir else None
        self._stop = threading.Event()
        if total:
            log.info("[%s] %d item(s) to do", stage, total)
            threading.Thread(target=self._heartbeat, args=(every_s,), daemon=True).start()

    def start(self, item: str) -> None:
        with self.lock:
            self.running[item] = time.monotonic()
        log.info("[%s] started %s", self.stage, item)

    def finish(self, item: str, status: str, detail: str = "") -> None:
        with self.lock:
            self.running.pop(item, None)
            self.done += 1
            if status == "skipped":
                self.skipped += 1
            self.counts[status] = self.counts.get(status, 0) + 1
        if status != "skipped":
            log.info("[%s] %s: %s%s", self.stage, item, status, f" ({detail})" if detail else "")
        self._report()

    def line(self) -> str:
        with self.lock:
            done, skipped, running = self.done, self.skipped, len(self.running)
            counts = dict(self.counts)
            oldest = min(self.running.values(), default=None)
        elapsed = time.monotonic() - self.t0
        worked = done - skipped
        left = self.total - done
        if worked and left:
            eta = f"about {_fmt(elapsed / worked * left)} left"
        elif not left:
            eta = "finished"
        else:
            eta = "time left: known after the first item finishes"
        parts = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
        slow = f" | longest running {_fmt(time.monotonic() - oldest)}" if oldest else ""
        return (f"[{self.stage}] {done}/{self.total} done ({parts or 'none yet'}) | {running} running"
                f"{slow} | {_fmt(elapsed)} so far | {eta}")

    def _report(self) -> None:
        text = self.line()
        log.info("%s", text)
        if self.file:
            try:
                self.file.parent.mkdir(parents=True, exist_ok=True)
                self.file.write_text(time.strftime("%Y-%m-%d %H:%M:%S  ") + text + "\n", encoding="utf-8")
            except OSError:
                pass

    def _heartbeat(self, every_s: float) -> None:
        while not self._stop.wait(every_s):
            if self.done >= self.total:
                return
            self._report()

    def close(self) -> None:
        self._stop.set()
        if self.total:
            self._report()
