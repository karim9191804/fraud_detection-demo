"""Execution-scoped Windows AC and system-awake guard for private recovery."""

import ctypes
import os
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import wintypes


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    ]


@contextmanager
def execution_scoped_awake(*, platform: str = os.name,
                           kernel=None) -> Iterator[None]:
    """Require AC and prevent automatic system sleep without changing power plans."""
    if platform != "nt":
        raise RuntimeError("PaySim recovery keep-awake requires reviewed Windows runtime")
    if kernel is None:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetSystemPowerStatus.argtypes = (ctypes.POINTER(_SystemPowerStatus),)
    kernel.GetSystemPowerStatus.restype = wintypes.BOOL
    kernel.SetThreadExecutionState.argtypes = (wintypes.DWORD,)
    kernel.SetThreadExecutionState.restype = wintypes.DWORD
    status = _SystemPowerStatus()
    if not kernel.GetSystemPowerStatus(ctypes.byref(status)) or status.ACLineStatus != 1:
        raise RuntimeError("AC power could not be verified for PaySim recovery")
    continuous = 0x80000000
    system_required = 0x00000001
    if not kernel.SetThreadExecutionState(continuous | system_required):
        raise RuntimeError("Windows refused execution-scoped system-awake request")
    try:
        yield
    finally:
        if not kernel.SetThreadExecutionState(continuous):
            raise RuntimeError("Windows system-awake request could not be restored")
