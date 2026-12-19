"""Foundation contract regression tests using synthetic values only."""

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from fraudguard.api.app import create_app
from fraudguard.contracts.scoring import CONTRACT_VERSION, ScoreResult, ScoringStatus
from fraudguard.core.config import CONFIG_VERSION, Settings


def test_versioned_configuration_accepts_known_environment():
    settings = Settings.from_environment(
        {"FRAUDGUARD_CONFIG_VERSION": "1", "FRAUDGUARD_ENVIRONMENT": "test"}
    )
    assert settings.version == CONFIG_VERSION
    assert settings.environment == "test"
    assert Settings("1", "production", "bank-adapter").service_name == "bank-adapter"


@pytest.mark.parametrize("version", ["", "2", 1, None, True])
def test_direct_configuration_rejects_invalid_version(version):
    with pytest.raises(ValueError, match="configuration version"):
        Settings(version, "test", "fraudguard-v2")


@pytest.mark.parametrize("environment", ["", "unknown", "TEST", 1, None, True])
def test_direct_configuration_rejects_invalid_environment(environment):
    with pytest.raises(ValueError, match="environment"):
        Settings("1", environment, "fraudguard-v2")


@pytest.mark.parametrize("service_name", ["", "  ", None, 42, True])
def test_direct_configuration_rejects_invalid_service_name(service_name):
    with pytest.raises(ValueError, match="Service name"):
        Settings("1", "test", service_name)


@pytest.mark.parametrize(
    "key,value",
    [
        ("FRAUDGUARD_CONFIG_VERSION", "2"),
        ("FRAUDGUARD_ENVIRONMENT", "unrecognized"),
        ("FRAUDGUARD_SERVICE_NAME", "  "),
        ("FRAUDGUARD_SERVICE_NAME", 0),
    ],
)
def test_environment_loading_uses_same_validation(key, value):
    with pytest.raises(ValueError):
        Settings.from_environment({key: value})


def test_environment_loading_accepts_valid_service_name():
    settings = Settings.from_environment({"FRAUDGUARD_SERVICE_NAME": "fraudguard-test"})
    assert settings.service_name == "fraudguard-test"


@pytest.mark.parametrize("status", ["SCORED", "SCORING_UNAVAILABLE", "UNKNOWN", None, 1])
def test_raw_or_unknown_status_is_rejected(status):
    with pytest.raises(TypeError, match="ScoringStatus"):
        ScoreResult(status, "model-1", 0.5)


def test_unavailable_score_cannot_disguise_prediction():
    assert CONTRACT_VERSION == "1"
    assert ScoreResult(ScoringStatus.UNAVAILABLE).probability is None
    for probability in (0, 0.0, 0.5, "0.5", False):
        with pytest.raises(ValueError, match="Unavailable scoring"):
            ScoreResult(ScoringStatus.UNAVAILABLE, probability=probability)


@pytest.mark.parametrize("model_version", [None, "", "   ", 1, True])
def test_scored_result_requires_valid_model_version(model_version):
    with pytest.raises((TypeError, ValueError)):
        ScoreResult(ScoringStatus.SCORED, model_version, 0.5)


@pytest.mark.parametrize("model_version", ["", "  ", 1, True])
def test_unavailable_result_rejects_invalid_model_version_type(model_version):
    with pytest.raises((TypeError, ValueError)):
        ScoreResult(ScoringStatus.UNAVAILABLE, model_version)


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), float("inf"), -float("inf")])
def test_scored_result_rejects_out_of_range_or_nonfinite_probability(probability):
    with pytest.raises(ValueError, match="Probability"):
        ScoreResult(ScoringStatus.SCORED, "model-1", probability)


@pytest.mark.parametrize("probability", [None, True, False, "0.5", [], {}, object(), 1 + 0j])
def test_scored_result_rejects_non_numeric_probability(probability):
    with pytest.raises(TypeError, match="numeric probability"):
        ScoreResult(ScoringStatus.SCORED, "model-1", probability)


@pytest.mark.parametrize("probability", [Decimal("NaN"), Decimal("Infinity")])
def test_scored_result_rejects_nonfinite_decimal(probability):
    with pytest.raises(ValueError, match="Probability"):
        ScoreResult(ScoringStatus.SCORED, "model-1", probability)


@pytest.mark.parametrize("probability", [0, 1, 0.5, Decimal("0.25")])
def test_scored_result_accepts_finite_probability(probability):
    assert ScoreResult(ScoringStatus.SCORED, "model-1", probability).probability == probability


def test_app_health_and_readiness():
    client = TestClient(create_app(Settings.from_environment({"FRAUDGUARD_ENVIRONMENT": "test"})))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "alive"
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
