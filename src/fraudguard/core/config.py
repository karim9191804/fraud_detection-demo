"""Versioned, environment-driven foundation settings."""

from dataclasses import dataclass
from os import environ

CONFIG_VERSION = "1"


@dataclass(frozen=True)
class Settings:
    version: str
    environment: str
    service_name: str

    @classmethod
    def from_environment(cls, values: dict[str, str] | None = None) -> "Settings":
        source = environ if values is None else values
        version = source.get("FRAUDGUARD_CONFIG_VERSION", CONFIG_VERSION)
        environment = source.get("FRAUDGUARD_ENVIRONMENT", "development")
        if version != CONFIG_VERSION:
            raise ValueError(f"Unsupported configuration version: {version}")
        if environment not in {"development", "test", "staging", "production"}:
            raise ValueError(f"Unsupported environment: {environment}")
        return cls(version, environment, "fraudguard-v2")
