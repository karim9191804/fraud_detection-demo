"""Exclusive research-run lock and private outer-process resource trace."""

import json
import os
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _snapshot(output_dir: Path) -> dict[str, int]:
    import psutil

    parent = psutil.Process(os.getpid())
    descendants = parent.children(recursive=True)
    child_rss = 0
    for child in descendants:
        try:
            child_rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    scratch = 0
    for item in output_dir.rglob("*"):
        try:
            if item.is_file():
                scratch += item.stat().st_size
        except FileNotFoundError:
            pass
    parent_rss = parent.memory_info().rss
    return {"available_physical_ram_bytes": psutil.virtual_memory().available,
            "parent_rss_bytes": parent_rss, "worker_rss_bytes": child_rss,
            "aggregate_rss_bytes": parent_rss + child_rss,
            "scratch_bytes": scratch}


class ResearchRunSupervisor:
    """Reject concurrent source runs and retain bounded periodic observations."""

    def __init__(self, lock_root: Path, output_dir: Path, dataset_id: str,
                 source_sha256: str, *, interval_seconds: float = 1.0,
                 snapshot: Callable[[Path], dict[str, int]] = _snapshot) -> None:
        if (not dataset_id or len(source_sha256) != 64
            or not 0 < interval_seconds <= 60):
            raise ValueError("Invalid research supervision identity")
        self.execution_id = uuid.uuid4().hex
        self.output_dir = output_dir
        self.lock_path = lock_root / f"{dataset_id}-{source_sha256}.lock"
        self.interval_seconds = interval_seconds
        self.snapshot = snapshot
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._acquired = False
        self.started_at_utc: str | None = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            raise RuntimeError(
                "A research run for this source is already active or needs lock review"
            ) from error
        self._acquired = True
        self.started_at_utc = _utc_now()
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"execution_id": self.execution_id, "pid": os.getpid(),
                           "started_at_utc": self.started_at_utc,
                           "output_dir": str(self.output_dir)}, stream)
        except BaseException:
            self.lock_path.unlink(missing_ok=True)
            self._acquired = False
            raise

    def _append(self, item: dict) -> None:
        with (self.output_dir / "resource-trace.jsonl").open(
            "a", encoding="utf-8", newline="\n"
        ) as stream:
            stream.write(json.dumps(item, sort_keys=True) + "\n")

    def _sample(self) -> None:
        try:
            while not self._stop.is_set():
                self._append({"execution_id": self.execution_id,
                              "timestamp_utc": _utc_now(), "event": "SAMPLE",
                              **self.snapshot(self.output_dir)})
                if self._stop.wait(self.interval_seconds):
                    break
        except BaseException as error:
            self._error = error

    def start(self) -> None:
        if not self._acquired or not self.output_dir.is_dir() or self._thread is not None:
            raise RuntimeError("Research supervisor cannot start")
        self._append({"execution_id": self.execution_id,
                      "timestamp_utc": self.started_at_utc, "event": "STARTED"})
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def finish(self, error: BaseException | None = None) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                self._error = RuntimeError("Research resource monitor did not stop")
        try:
            if self.output_dir.is_dir():
                self._append({"execution_id": self.execution_id,
                              "timestamp_utc": _utc_now(),
                              "event": "FAILED" if error or self._error else "COMPLETED",
                              "exit_status": 1 if error or self._error else 0,
                              "failure_type": type(error or self._error).__name__
                              if error or self._error else None,
                              "failure_detail": str(error or self._error)[:500]
                              if error or self._error else None})
        finally:
            self._release()
        if error is None and self._error is not None:
            raise RuntimeError("Research resource trace failed") from self._error

    def _release(self) -> None:
        if self._acquired:
            try:
                content = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if content.get("execution_id") == self.execution_id:
                    self.lock_path.unlink()
            finally:
                self._acquired = False
