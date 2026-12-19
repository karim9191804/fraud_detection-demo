"""Foundation contracts and configuration tests using synthetic values only."""

import pytest

from fraudguard.contracts.scoring import CONTRACT_VERSION, ScoreResult, ScoringStatus
from fraudguard.core.config import CONFIG_VERSION, Settings


def test_versioned_configuration_accepts_known_environment():
    settings = Settings.from_environment(
        {"FRAUDGUARD_CONFIG_VERSION": "1", "FRAUDGUARD_ENVIRONMENT": "test"}
    )
    assert settings.version == CONFIG_VERSION
    assert settings.environment == "test"


@pytest.mark.parametrize(
    "values",
    [
        {"FRAUDGUARD_CONFIG_VERSION": "2"},
        {"FRAUDGUARD_ENVIRONMENT": "unrecognized"},
    ],
)
def test_configuration_rejects_unknown_values(values):
    with pytest.raises(ValueError):
        Settings.from_environment(values)


def test_unavailable_score_cannot_disguise_prediction():
    assert CONTRACT_VERSION == "1"
    assert ScoreResult(ScoringStatus.UNAVAILABLE).probability is None
    with pytest.raises(ValueError):
        ScoreResult(ScoringStatus.UNAVAILABLE, probability=0.0)


@pytest.mark.parametrize("probability", [-0.1, 1.1, None])
def test_scored_result_requires_valid_probability(probability):
    with pytest.raises(ValueError):
        ScoreResult(ScoringStatus.SCORED, "model-1", probability)


def test_app_health_and_readiness():
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from fraudguard.api.app import create_app

    client = TestClient(create_app(Settings.from_environment({"FRAUDGUARD_ENVIRONMENT": "test"})))
    assert client.get("/health").json()["status"] == "alive"
    response = client.get("/ready")
    assert response.status_code == fastapi.status.HTTP_503_SERVICE_UNAVAILABLE
    assert response.json()["status"] == "not_ready"
