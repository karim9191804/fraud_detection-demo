"""Versioned, environment-driven foundation settings."""

from dataclasses import dataclass
from os import environ

CONFIG_VERSION = "1"


@dataclass(frozen=True)
class Settings:
    version: str
    environment: str
    service_name: str

    def __post_init__(self) -> None:
        if type(self.version) is not str or self.version != CONFIG_VERSION:
            raise ValueError(f"Unsupported configuration version: {self.version}")
        if type(self.environment) is not str or self.environment not in {
            "development", "test", "staging", "production"
        }:
            raise ValueError(f"Unsupported environment: {self.environment}")
        if type(self.service_name) is not str or not self.service_name.strip():
            raise ValueError("Service name must be a non-empty string")

    @classmethod
    def from_environment(cls, values: dict[str, str] | None = None) -> "Settings":
        source = environ if values is None else values
        version = source.get("FRAUDGUARD_CONFIG_VERSION", CONFIG_VERSION)
        environment = source.get("FRAUDGUARD_ENVIRONMENT", "development")
        service_name = source.get("FRAUDGUARD_SERVICE_NAME", "fraudguard-v2")
        return cls(version, environment, service_name)
