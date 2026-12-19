"""Minimal adapter protocol shared by bank and future dataset adapters."""

from collections.abc import Mapping
from typing import Protocol

from fraudguard.contracts.data_quality import AdaptationResult


class TransactionAdapter(Protocol):
    @property
    def schema_id(self) -> str: ...

    @property
    def adapter_version(self) -> str: ...

    def adapt(self, payload: Mapping[str, object], *, schema_id: str) -> AdaptationResult: ...
