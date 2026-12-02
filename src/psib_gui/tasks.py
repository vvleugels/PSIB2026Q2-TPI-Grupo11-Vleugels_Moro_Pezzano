"""One background worker for every CLI task of the GUI (selection, runs, 3D, tools).

Only one script runs at a time. The worker thread streams the script's output into a queue;
the GUI calls :meth:`TaskRunner.poll` from Tk's event loop and gets plain events back:

    ("line", task, text)   one output line
    ("done", task, code)   the script finished with exit code ``code``
    ("error", task, text)  the script could not be started
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]


def console_python() -> str:
    """python.exe instead of pythonw.exe, so scripts can print (the GUI may run windowless)."""
    interpreter = Path(sys.executable)
    if interpreter.name.lower() == "pythonw.exe" and interpreter.with_name("python.exe").is_file():
        return str(interpreter.with_name("python.exe"))
    return str(interpreter)


@dataclass
class Task:
    name: str                      # short id, e.g. "run2d"
    label: str                     # shown in the status bar
    command: list[str]
    owner: str = "final"           # which mode's log receives the output
    on_done: Callable[[int], Any] | None = None
    result_dir: Path | None = None
    extra: dict = field(default_factory=dict)


class TaskRunner:
    def __init__(self, cwd: Path = ROOT) -> None:
        self.cwd = Path(cwd)
        self.events: "queue.Queue[tuple[str, Task, Any]]" = queue.Queue()
        self.current: Task | None = None
        self.process: subprocess.Popen | None = None
        self._cancel = False

    @property
    def busy(self) -> bool:
        return self.current is not None

    def start(self, task: Task) -> bool:
        if self.busy:
            return False
        self.current, self._cancel = task, False
        threading.Thread(target=self._work, args=(task,), daemon=True).start()
        return True

    def _work(self, task: Task) -> None:
        try:
            environment = os.environ.copy()
            environment["PYTHONIOENCODING"] = "utf-8"
            environment["MPLBACKEND"] = "Agg"
            self.process = subprocess.Popen(
                task.command, cwd=self.cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", bufsize=1, env=environment,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if self._cancel:
                self.process.terminate()
            assert self.process.stdout is not None
            with self.process.stdout:
                for line in self.process.stdout:
                    self.events.put(("line", task, line.rstrip()))
            self.events.put(("done", task, self.process.wait()))
        except Exception as exc:  # noqa: BLE001 - reported to the GUI log
            self.events.put(("error", task, str(exc)))

    def poll(self) -> list[tuple[str, Task, Any]]:
        """Drain pending events; the runner becomes free after a done/error event."""
        drained = []
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            drained.append(event)
            if event[0] in ("done", "error"):
                self.current, self.process = None, None
        return drained

    def cancel(self) -> None:
        self._cancel = True
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()

    def wait(self, timeout: float = 60.0) -> list[tuple[str, Task, Any]]:
        """Block until the current task ends (tests and shutdown only)."""
        import time
        events, deadline = [], time.monotonic() + timeout
        while self.busy and time.monotonic() < deadline:
            events += self.poll()
            time.sleep(0.02)
        return events + self.poll()
