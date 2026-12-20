"""Validated, deterministically ordered feature registry and feature set."""

import re
from dataclasses import dataclass

from fraudguard.contracts.transaction import CanonicalTransaction
from fraudguard.features.definitions import (
    FeatureCategory,
    FeatureDefinition,
    ImplementationStatus,
    reference_definitions,
)

FEATURE_SET_ID = "banking-reference"
FEATURE_SET_VERSION = "1"


@dataclass(frozen=True)
class FeatureSet:
    identifier: str
    version: str
    definitions: tuple[FeatureDefinition, ...]

    @property
    def feature_ids(self) -> tuple[str, ...]:
        return tuple(definition.identifier for definition in self.definitions)


class FeatureRegistry:
    def __init__(self, definitions: tuple[FeatureDefinition, ...]) -> None:
        ids = [item.identifier for item in definitions]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate or ambiguous feature identifier")
        for item in definitions:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", item.identifier):
                raise ValueError("Invalid feature identifier")
            if not re.fullmatch(r"[1-9][0-9]*", item.version):
                raise ValueError("Invalid feature version")
            if not isinstance(item.category, FeatureCategory) or not isinstance(
                item.implementation_status, ImplementationStatus
            ):
                raise ValueError("Invalid feature category or implementation status")
            if item.data_type not in {"decimal", "integer", "boolean", "categorical"}:
                raise ValueError("Invalid feature data type")
            if not all((item.business_definition, item.formula, item.currency_semantics,
                        item.entity_scope, item.availability_conditions, item.missing_policy,
                        item.cold_start, item.leakage_considerations, item.swiss_confirmation)):
                raise ValueError("Incomplete feature definition")
            if item.implementation_status is ImplementationStatus.IMPLEMENTED and not set(
                item.source_fields
            ).issubset(CanonicalTransaction.model_fields):
                raise ValueError("Unknown canonical source field")
            if item.window is not None and item.window.total_seconds() <= 0:
                raise ValueError("Invalid historical window")
            if not item.source_fields or len(item.source_fields) != len(set(item.source_fields)):
                raise ValueError("Missing or duplicate source dependencies")
        self._definitions = tuple(sorted(definitions, key=lambda item: item.identifier))

    @property
    def definitions(self) -> tuple[FeatureDefinition, ...]:
        return self._definitions

    def feature_set(self) -> FeatureSet:
        implemented = tuple(
            item for item in self._definitions
            if item.implementation_status is ImplementationStatus.IMPLEMENTED
        )
        return FeatureSet(FEATURE_SET_ID, FEATURE_SET_VERSION, implemented)


REFERENCE_REGISTRY = FeatureRegistry(reference_definitions())
