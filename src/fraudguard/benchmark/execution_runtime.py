"""Bound supervised processes by elapsed time, RSS and scratch storage."""

import json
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
    min_initial_available_ram_mb: int = 0
    min_available_ram_mb: int = 0
    max_supervision_gap_seconds: int = 0

    def __post_init__(self) -> None:
        if (type(self.max_seconds) is not int or not 1 <= self.max_seconds <= 28800
            or type(self.max_rss_mb) is not int or not 1 <= self.max_rss_mb <= 131072
            or type(self.max_scratch_mb) is not int or not 1 <= self.max_scratch_mb <= 1048576
            or type(self.min_initial_available_ram_mb) is not int
            or not 0 <= self.min_initial_available_ram_mb <= 1048576
            or type(self.min_available_ram_mb) is not int
            or not 0 <= self.min_available_ram_mb <= self.min_initial_available_ram_mb
            or type(self.max_supervision_gap_seconds) is not int
            or not 0 <= self.max_supervision_gap_seconds <= 3600):
            raise ValueError("Invalid supervised worker limits")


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


def _available_ram_bytes() -> int:
    """Fail closed when physical-memory monitoring is unavailable."""
    import psutil

    return int(psutil.virtual_memory().available)


def _check_supervision_timing(elapsed: float, sample_gap: float,
                              limits: WorkerLimits) -> None:
    if elapsed > limits.max_seconds:
        raise TimeoutError("Supervised process deadline exceeded"
                           f"; last sampling gap {sample_gap:.3f}s")
    if (limits.max_supervision_gap_seconds
        and sample_gap > limits.max_supervision_gap_seconds):
        raise RuntimeError("Supervision sampling gap exceeded: "
                           f"{sample_gap:.3f}s")


def run_bounded_worker(command: tuple[str, ...], *, scratch: Path,
                       limits: WorkerLimits,
                       external_scratch_bytes: int = 0,
                       environment: dict[str, str] | None = None,
                       log_path: Path | None = None,
                       trace_path: Path | None = None,
                       require_process_tree: bool = False) -> WorkerResult:
    """Kill a worker on timeout or measured resource violation; no shell fallback."""
    if (not command or not scratch.is_dir()
        or type(external_scratch_bytes) is not int or external_scratch_bytes < 0):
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
    if (limits.min_initial_available_ram_mb
        and _available_ram_bytes()
        < limits.min_initial_available_ram_mb * 1024 * 1024):
        raise MemoryError("Insufficient initial available physical RAM")
    if trace_path is not None and (
        not trace_path.resolve().is_relative_to(scratch.resolve()) or trace_path.exists()
    ):
        raise ValueError("Resource trace needs a new private scratch path")
    started = time.monotonic()
    peak_rss = peak_scratch = 0
    log_file = log_path.open("wb") if log_path is not None else None
    try:
        trace_file = (trace_path.open("x", encoding="utf-8")
                      if trace_path is not None else None)
    except BaseException:
        if log_file is not None:
            log_file.close()
        raise
    last_trace = -1.0
    last_sample_at = started
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                   stdout=log_file or subprocess.DEVNULL,
                                   stderr=subprocess.STDOUT if log_file else subprocess.DEVNULL,
                                   env=environment)
    except BaseException:
        if log_file is not None:
            log_file.close()
        if trace_file is not None:
            trace_file.close()
        raise
    known_children = {}
    try:
        while process.poll() is None:
            if not scratch.is_dir():
                raise RuntimeError("Supervised scratch directory disappeared")
            sampled_at = time.monotonic()
            elapsed = sampled_at - started
            sample_gap = sampled_at - last_sample_at
            last_sample_at = sampled_at
            current_rss = 0
            _check_supervision_timing(elapsed, sample_gap, limits)
            if psutil is None:
                try:
                    current_rss = _rss_bytes(process.pid)
                    peak_rss = max(peak_rss, current_rss)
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
                    current_rss = rss
                    peak_rss = max(peak_rss, current_rss)
                except psutil.NoSuchProcess:
                    if process.poll() is None:
                        raise RuntimeError("Native worker escaped process supervision") from None
            current_scratch = _scratch_bytes(scratch) + external_scratch_bytes
            peak_scratch = max(peak_scratch, current_scratch)
            available_ram = (_available_ram_bytes() if limits.min_available_ram_mb
                             else None)
            if trace_file is not None and (last_trace < 0 or elapsed - last_trace >= 1):
                trace_file.write(json.dumps({"elapsed_seconds": elapsed,
                                             "sample_gap_seconds": sample_gap,
                                             "process_tree_rss_bytes": current_rss,
                                             "scratch_bytes": current_scratch,
                                             "available_physical_ram_bytes": available_ram},
                                            sort_keys=True) + "\n")
                trace_file.flush()
                last_trace = elapsed
            if peak_rss > limits.max_rss_mb * 1024 * 1024:
                raise MemoryError("Supervised process RSS budget exceeded")
            if peak_scratch > limits.max_scratch_mb * 1024 * 1024:
                raise RuntimeError("Supervised process scratch budget exceeded")
            if (available_ram is not None
                and available_ram < limits.min_available_ram_mb * 1024 * 1024):
                raise MemoryError("Available physical RAM safety floor breached")
            time.sleep(0.1)
        elapsed = time.monotonic() - started
        _check_supervision_timing(elapsed, time.monotonic() - last_sample_at,
                                  limits)
        if not scratch.is_dir():
            raise RuntimeError("Supervised scratch directory disappeared")
        final_scratch = _scratch_bytes(scratch) + external_scratch_bytes
        peak_scratch = max(peak_scratch, final_scratch)
        final_available_ram = (_available_ram_bytes()
                               if limits.min_available_ram_mb else None)
        if trace_file is not None:
            trace_file.write(json.dumps({
                "event": "FINAL", "elapsed_seconds": elapsed,
                "peak_process_tree_rss_bytes": peak_rss,
                "scratch_bytes": final_scratch,
                "available_physical_ram_bytes": final_available_ram,
            }, sort_keys=True) + "\n")
            trace_file.flush()
            peak_scratch = max(peak_scratch, _scratch_bytes(scratch)
                               + external_scratch_bytes)
        if peak_scratch > limits.max_scratch_mb * 1024 * 1024:
            raise RuntimeError("Supervised process scratch budget exceeded")
        if (final_available_ram is not None
            and final_available_ram < limits.min_available_ram_mb * 1024 * 1024):
            raise MemoryError("Available physical RAM safety floor breached")
        if psutil is not None:
            for item in known_children.values():
                try:
                    if item.is_running() and item.status() != psutil.STATUS_ZOMBIE:
                        raise RuntimeError("Native worker left a running descendant")
                except psutil.NoSuchProcess:
                    pass
        if process.returncode != 0:
            raise RuntimeError(f"Native worker failed with exit code {process.returncode}")
        elapsed = time.monotonic() - started
        if elapsed > limits.max_seconds:
            raise TimeoutError("Supervised process deadline exceeded")
        return WorkerResult(elapsed, peak_rss, peak_scratch,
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
        if trace_file is not None:
            trace_file.close()
