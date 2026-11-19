"""Service authentication scenarios protecting decision #34 and work order #41."""

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from content_gen.config import Settings
from content_gen.main import create_app

CURRENT_SECRET = "fake-test-current-secret-not-for-production"
PREVIOUS_SECRET = "fake-test-previous-secret-not-for-production"
WRONG_SECRET = "fake-wrong-secret-must-not-appear-in-responses"


@pytest.mark.parametrize(
    ("path", "authorization", "expected_status"),
    [
        pytest.param("/v1/operations/unknown", None, 401, id="no-header"),
        pytest.param("/v1/operations/unknown", f"Basic {CURRENT_SECRET}", 401, id="wrong-scheme"),
        pytest.param("/v1/operations/unknown", f"Bearer {WRONG_SECRET}", 401, id="wrong-secret"),
        pytest.param(
            "/v1/operations/unknown", f"bEaReR {CURRENT_SECRET}", 404, id="current-secret"
        ),
        pytest.param(
            "/v1/operations/unknown", f"Bearer {PREVIOUS_SECRET}", 404, id="rotation-window"
        ),
        pytest.param("/healthz", None, 200, id="public-health"),
    ],
)
def test_service_auth_request(path: str, authorization: str | None, expected_status: int) -> None:
    """Protects #34: Bearer auth, rotation, public health and no credential disclosure."""
    settings = Settings(
        environment="pilot",
        service_secret=SecretStr(CURRENT_SECRET),
        service_secret_previous=SecretStr(PREVIOUS_SECRET),
        auth_disabled=False,
    )
    headers = {} if authorization is None else {"Authorization": authorization}
    with TestClient(create_app(settings=settings)) as client:
        response = client.get(path, headers=headers)
    assert response.status_code == expected_status
    if expected_status == 401:
        assert response.json()["error"]["code"] == "unauthorized"
        assert response.headers["WWW-Authenticate"] == "Bearer"
    if authorization == f"Bearer {WRONG_SECRET}":
        assert WRONG_SECRET not in response.text


@pytest.mark.parametrize(
    ("environment", "auth_disabled", "secret", "error_match"),
    [
        pytest.param("pilot", False, None, "service_secret", id="missing-secret"),
        pytest.param("pilot", True, None, "auth_disabled", id="pilot-cannot-disable"),
        pytest.param("local", True, None, None, id="local-explicit-disable"),
        pytest.param("pilot", False, "short", "32", id="short-secret"),
    ],
)
def test_service_auth_startup(
    environment: str, auth_disabled: bool, secret: str | None, error_match: str | None
) -> None:
    """Protects #41 startup guards for #34: fail closed except explicit local opt-out."""
    settings = Settings(
        environment=environment,
        service_secret=SecretStr(secret) if secret is not None else None,
        service_secret_previous=None,
        auth_disabled=auth_disabled,
    )
    if error_match is not None:
        with pytest.raises(RuntimeError, match=error_match):
            create_app(settings=settings)
    else:
        with TestClient(create_app(settings=settings)) as client:
            assert client.get("/v1/operations/unknown").status_code == 404
