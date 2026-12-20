"""Resolve IANA zone bytes and load exactly the bytes whose provenance is recorded."""

import hashlib
import zoneinfo
from dataclasses import dataclass
from importlib import resources
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


@dataclass(frozen=True)
class TimezoneProvenance:
    source: str
    sha256: str | None
    tzdata_package_version: str | None
    verified: bool


def load_zone_with_provenance(key: str) -> tuple[ZoneInfo, TimezoneProvenance]:
    """Follow zoneinfo's system-before-package search order, then pin source bytes."""
    if (type(key) is not str or not key or key.startswith("/")
        or "\\" in key or ":" in key
        or any(part in ("", ".", "..") for part in key.split("/"))):
        raise ValueError("Invalid IANA timezone key")
    parts = key.split("/")
    for directory in zoneinfo.TZPATH:
        path = Path(directory).joinpath(*parts)
        try:
            payload = path.read_bytes()
            zone = ZoneInfo.from_file(BytesIO(payload), key=key)
            return zone, TimezoneProvenance(
                source=f"system:{path}", sha256=hashlib.sha256(payload).hexdigest(),
                tzdata_package_version=None, verified=True,
            )
        except (OSError, ValueError, ZoneInfoNotFoundError):
            continue
    try:
        payload = resources.files("tzdata.zoneinfo").joinpath(*parts).read_bytes()
        zone = ZoneInfo.from_file(BytesIO(payload), key=key)
        try:
            package_version = version("tzdata")
        except PackageNotFoundError:
            package_version = None
        return zone, TimezoneProvenance(
            source="tzdata-package", sha256=hashlib.sha256(payload).hexdigest(),
            tzdata_package_version=package_version, verified=True,
        )
    except (ModuleNotFoundError, OSError, ZoneInfoNotFoundError, ValueError):
        try:
            zone = ZoneInfo(key)
        except ZoneInfoNotFoundError:
            raise ValueError("Unknown IANA timezone") from None
        return zone, TimezoneProvenance(
            source="UNVERIFIED", sha256=None, tzdata_package_version=None,
            verified=False,
        )
