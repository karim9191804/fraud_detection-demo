"""Explicit adapter registration; no implicit fallback for unknown schemas."""

from fraudguard.adapters.base import TransactionAdapter


class AdapterRegistry:
    def __init__(self) -> None:
        self._adapters: dict[str, TransactionAdapter] = {}

    def register(self, adapter: TransactionAdapter) -> None:
        if adapter.schema_id in self._adapters:
            raise ValueError("Duplicate adapter schema")
        self._adapters[adapter.schema_id] = adapter

    def get(self, schema_id: str) -> TransactionAdapter:
        try:
            return self._adapters[schema_id]
        except KeyError:
            raise KeyError("Unsupported source schema") from None
