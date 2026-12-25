"""Bound a native estimator worker by elapsed time, RSS and scratch storage."""

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WorkerLimits:
    max_seconds: int
    max_rss_mb: int
    max_scratch_mb: int

    def __post_init__(self) -> None:
        if (type(self.max_seconds) is not int or not 1 <= self.max_seconds <= 14400
            or type(self.max_rss_mb) is not int or not 1 <= self.max_rss_mb <= 131072
            or type(self.max_scratch_mb) is not int or not 1 <= self.max_scratch_mb <= 1048576):
            raise ValueError("Invalid native worker limits")


@dataclass(frozen=True)
class WorkerResult:
    elapsed_seconds: float
    peak_rss_bytes: int
    peak_scratch_bytes: int
    return_code: int


def _rss_bytes(pid: int) -> int:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters),
                                             wintypes.DWORD)
        handle = kernel.OpenProcess(0x1000 | 0x0010, False, pid)
        if not handle:
            raise RuntimeError("Cannot monitor worker RSS")
        try:
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                raise RuntimeError("Cannot monitor worker RSS")
            return int(counters.WorkingSetSize)
        finally:
            kernel.CloseHandle(handle)
    status = Path(f"/proc/{pid}/status")
    if not status.is_file():
        raise RuntimeError("Cannot monitor worker RSS")
    for line in status.read_text(encoding="ascii").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot monitor worker RSS")


def _scratch_bytes(path: Path) -> int:
    """Count existing scratch files while workers rotate temporary directories."""
    def on_error(error: OSError) -> None:
        if not isinstance(error, FileNotFoundError):
            raise error

    total = 0
    for directory, _subdirs, filenames in os.walk(path, onerror=on_error):
        for name in filenames:
            try:
                total += (Path(directory) / name).stat().st_size
            except FileNotFoundError:
                # The worker may have removed its completed temporary file.
                pass
    return total


def run_bounded_worker(command: tuple[str, ...], *, scratch: Path,
                       limits: WorkerLimits,
                       environment: dict[str, str] | None = None,
                       log_path: Path | None = None,
                       require_process_tree: bool = False) -> WorkerResult:
    """Kill a worker on timeout or measured resource violation; no shell fallback."""
    if not command or not scratch.is_dir():
        raise ValueError("Worker command and scratch directory required")
    psutil = None
    if require_process_tree:
        try:
            import psutil as process_library
        except ImportError as error:
            raise RuntimeError("Native process-tree supervision requires psutil") from error
        psutil = process_library
    free_bytes = shutil.disk_usage(scratch).free
    if free_bytes < limits.max_scratch_mb * 1024 * 1024:
        raise RuntimeError("Insufficient scratch capacity for approved budget")
    started = time.monotonic()
    peak_rss = peak_scratch = 0
    log_file = log_path.open("wb") if log_path is not None else None
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                   stdout=log_file or subprocess.DEVNULL,
                                   stderr=subprocess.STDOUT if log_file else subprocess.DEVNULL,
                                   env=environment)
    except BaseException:
        if log_file is not None:
            log_file.close()
        raise
    known_children = {}
    try:
        while process.poll() is None:
            elapsed = time.monotonic() - started
            if elapsed > limits.max_seconds:
                raise TimeoutError("Native training deadline exceeded")
            if psutil is None:
                try:
                    peak_rss = max(peak_rss, _rss_bytes(process.pid))
                except RuntimeError:
                    if process.poll() is None:
                        raise
            else:
                try:
                    root = psutil.Process(process.pid)
                    descendants = root.children(recursive=True)
                    known_children.update((item.pid, item) for item in descendants)
                    rss = 0
                    for item in (root, *descendants):
                        try:
                            rss += item.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                    peak_rss = max(peak_rss, rss)
                except psutil.NoSuchProcess:
                    if process.poll() is None:
                        raise RuntimeError("Native worker escaped process supervision") from None
            peak_scratch = max(peak_scratch, _scratch_bytes(scratch))
            if peak_rss > limits.max_rss_mb * 1024 * 1024:
                raise MemoryError("Native training RSS budget exceeded")
            if peak_scratch > limits.max_scratch_mb * 1024 * 1024:
                raise RuntimeError("Native training scratch budget exceeded")
            time.sleep(0.1)
        if psutil is not None:
            for item in known_children.values():
                try:
                    if item.is_running() and item.status() != psutil.STATUS_ZOMBIE:
                        raise RuntimeError("Native worker left a running descendant")
                except psutil.NoSuchProcess:
                    pass
        if process.returncode != 0:
            raise RuntimeError(f"Native worker failed with exit code {process.returncode}")
        return WorkerResult(time.monotonic() - started, peak_rss, peak_scratch,
                            process.returncode)
    except BaseException:
        if psutil is not None:
            for child in known_children.values():
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
        if process.poll() is None:
            process.kill()
        process.wait()
        if psutil is not None:
            psutil.wait_procs(list(known_children.values()), timeout=5)
        raise
    finally:
        if log_file is not None:
            log_file.close()
