"""PaySim quality features use source-time history and preserve v1 artifacts."""

from decimal import Decimal, localcontext
from pathlib import Path
from random import Random

import pytest

from fraudguard.benchmark.contracts import HEADERS, adapt_row
from fraudguard.benchmark.indexed_store import IndexedFeatureStore
from fraudguard.benchmark.paysim_quality import (
    BEHAVIORAL,
    FAMILIES,
    INTERACTION,
    TRANSACTIONAL,
)
from fraudguard.benchmark.preprocessing import PreprocessConfig, fit_for_rows_indexed
from fraudguard.benchmark.real_estimators import NativeFitRequest, native_parameters
from fraudguard.benchmark.scalable import ScalableFeatureConfig, iter_feature_rows

HASH = "a" * 64


def record(row: int, step: int, amount: str, origin: str = "A",
           destination: str = "B", category: str = "TRANSFER"):
    values = (str(step), category, amount, origin, "0", "0", destination,
              "0", "0", "0", "0")
    return adapt_row("paysim-v2", HEADERS["paysim-v2"], values, HASH, row)


ROWS = (
    record(2, 1, "10.001"),
    record(3, 1, "20.002"),
    record(4, 2, "5.003"),
    record(5, 2, "7", "C", "D", "PAYMENT"),
    record(6, 26, "3.004"),
    record(7, 27, "1.005"),
)


def emit(rows=ROWS, *, ordered=False):
    config = ScalableFeatureConfig(
        "paysim-v2", HASH, sort_chunk_rows=2, source_is_ordered=ordered,
        feature_set_id="paysim-quality-v2",
    )
    return {item.record.source_row: dict(item.values)
            for item in iter_feature_rows(rows, config)}


def test_source_time_window_pair_and_equal_bin_isolation():
    result = emit()
    assert result[2]["prior_origin_count_24_steps"] == 0
    assert result[3]["prior_origin_amount_24_steps"] == 0
    assert result[2]["origin_amount_pattern_24_steps"] == "NO_OBSERVED_PRIOR"
    assert result[4]["prior_origin_count_24_steps"] == 2
    assert result[4]["prior_origin_amount_24_steps"] == Decimal("30.003")
    assert result[4]["prior_pair_count"] == 2
    assert result[4]["origin_amount_pattern_24_steps"] == "AT_OR_BELOW_PRIOR_MEAN"
    assert result[5]["prior_pair_count"] == 0
    assert result[5]["origin_amount_pattern_24_steps"] == "NO_OBSERVED_PRIOR"
    assert result[6]["prior_origin_count"] == 3
    assert result[6]["prior_origin_count_24_steps"] == 1
    assert result[6]["prior_origin_amount_24_steps"] == Decimal("5.003")
    assert result[6]["origin_amount_pattern_24_steps"] == "AT_OR_BELOW_PRIOR_MEAN"
    assert result[7]["prior_origin_count_24_steps"] == 1
    assert result[7]["prior_origin_amount_24_steps"] == Decimal("3.004")
    assert result[7]["prior_pair_count"] == 4


def test_external_sort_ordered_parity_and_future_invariance():
    shuffled = (ROWS[4], ROWS[2], ROWS[0], ROWS[5], ROWS[3], ROWS[1])
    expected = emit(ROWS, ordered=True)
    assert emit(shuffled) == expected
    assert emit(ROWS[:-1], ordered=True) == {
        row: values for row, values in expected.items() if row != 7
    }


def test_synthetic_reference_parity_across_accounts_and_steps():
    rng = Random(1704)
    rows = tuple(record(
        number, rng.randint(1, 40), str(rng.randint(1, 1000) / 100),
        rng.choice(("A", "B", "C")), rng.choice(("X", "Y")),
    ) for number in range(2, 202))
    emitted = emit(rows)
    for target in rows:
        earlier = tuple(item for item in rows if item.time_bin < target.time_bin)
        window = tuple(item for item in earlier
                       if item.time_bin >= target.time_bin - 24)
        origin, destination = target.grouping_ids
        origin_rows = tuple(item for item in window
                            if item.grouping_ids[0] == origin)
        destination_rows = tuple(item for item in window
                                 if item.grouping_ids[1] == destination)
        source = emitted[target.source_row]
        assert source["prior_origin_count"] == sum(
            item.grouping_ids[0] == origin for item in earlier
        )
        assert source["prior_destination_count"] == sum(
            item.grouping_ids[1] == destination for item in earlier
        )
        assert source["prior_origin_count_24_steps"] == len(origin_rows)
        assert source["prior_destination_count_24_steps"] == len(destination_rows)
        assert source["prior_origin_amount_24_steps"] == sum(
            (dict(item.predictors)["amount"] for item in origin_rows), Decimal(0)
        )
        assert source["prior_destination_amount_24_steps"] == sum(
            (dict(item.predictors)["amount"] for item in destination_rows), Decimal(0)
        )
        assert source["prior_pair_count"] == sum(
            item.grouping_ids == target.grouping_ids for item in earlier
        )
        for role, history in (("origin", origin_rows),
                              ("destination", destination_rows)):
            label = "NO_OBSERVED_PRIOR"
            if history:
                total = sum((dict(item.predictors)["amount"] for item in history),
                            Decimal(0))
                target_amount = dict(target.predictors)["amount"]
                label = ("ABOVE_PRIOR_MEAN" if target_amount * len(history) > total
                         else "AT_OR_BELOW_PRIOR_MEAN")
            assert source[f"{role}_amount_pattern_24_steps"] == label


def test_exact_aggregates_ignore_ambient_decimal_precision():
    expected = emit()
    with localcontext() as context:
        context.prec = 4
        assert emit() == expected
    large = (
        record(2, 1, "123456789012345678901234567890.123456"),
        record(3, 1, "987654321098765432109876543210.654321"),
        record(4, 2, "1"),
    )
    with localcontext() as context:
        context.prec = 3
        assert emit(large)[4]["prior_origin_amount_24_steps"] == Decimal(
            "1111111110111111111011111111100.777777"
        )


def test_family_selection_and_fit_only_schema(tmp_path):
    with IndexedFeatureStore(tmp_path / "features.sqlite3", "paysim-v2", HASH) as store:
        store.ingest(
            ROWS, ScalableFeatureConfig(
                "paysim-v2", HASH, source_is_ordered=True,
                feature_set_id="paysim-quality-v2",
            ), expected_source_rows=len(ROWS),
        )
        assert store.receipt.feature_set_id == "paysim-quality-v2"
        assert FAMILIES[0].selected_features == TRANSACTIONAL
        assert FAMILIES[1].selected_features == BEHAVIORAL
        assert FAMILIES[2].selected_features == (
            TRANSACTIONAL + BEHAVIORAL + INTERACTION
        )
        for family in FAMILIES:
            fitted = fit_for_rows_indexed(
                (2, 3, 4, 5), store,
                PreprocessConfig(selected_features=family.selected_features),
                temp_directory=tmp_path,
            )
            names = fitted.feature_names
            assert len(names) == len(fitted.transform(store.get(6)))
            assert names[0].startswith(family.selected_features[0])
            if family.name == "transactional":
                assert "prior_pair_count" not in names
            else:
                assert "prior_pair_count" in names
            if family.name != "combined":
                assert not any(name.startswith("origin_amount_pattern")
                               for name in names)


def test_v1_and_other_datasets_cannot_acquire_quality_schema():
    baseline = tuple(iter_feature_rows(ROWS, ScalableFeatureConfig(
        "paysim-v2", HASH, source_is_ordered=True,
    )))
    assert len(baseline[0].values) == 4
    with pytest.raises(ValueError, match="Invalid scalable"):
        ScalableFeatureConfig("ulb-creditcard-v3", HASH,
                              feature_set_id="paysim-quality-v2")
    with pytest.raises(ValueError, match="Invalid scalable"):
        ScalableFeatureConfig("paysim-v2", HASH, feature_set_id="unknown")


@pytest.mark.parametrize("family,expected", [
    ("xgboost", "aucpr"), ("lightgbm", "average_precision"),
])
def test_experimental_early_stop_metric_is_explicit(family, expected):
    paths = (Path(name) for name in (
        "train-x", "train-y", "stop-x", "stop-y", "validation-x",
        "validation-y", "model", "result",
    ))
    request = NativeFitRequest(
        family, "cpu", 17, 2, 100, 20, 9.0, ("amount",), *paths,
        early_stop_metric="average_precision",
    )
    assert native_parameters(request)[
        "eval_metric" if family == "xgboost" else "metric"
    ] == expected
    assert native_parameters(request)["scale_pos_weight"] == 9.0
    with pytest.raises(ValueError, match="Invalid native fit"):
        NativeFitRequest(
            family, "cpu", 17, 2, 100, 20, 9.0, ("amount",),
            *(Path(name) for name in (
                "train-x", "train-y", "stop-x", "stop-y", "validation-x",
                "validation-y", "model", "result",
            )), early_stop_metric="not-a-metric",
        )
