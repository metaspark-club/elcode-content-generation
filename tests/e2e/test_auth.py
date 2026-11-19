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
    ("method", "path", "body", "authorization", "expected_status"),
    [
        pytest.param("GET", "/v1/operations/unknown", None, None, 401, id="no-header"),
        pytest.param(
            "GET", "/v1/operations/unknown", None, f"Basic {CURRENT_SECRET}", 401, id="wrong-scheme"
        ),
        pytest.param(
            "GET", "/v1/operations/unknown", None, f"Bearer {WRONG_SECRET}", 401, id="wrong-secret"
        ),
        pytest.param(
            "GET",
            "/v1/operations/unknown",
            None,
            f"bEaReR {CURRENT_SECRET}",
            404,
            id="current-secret",
        ),
        pytest.param(
            "GET",
            "/v1/operations/unknown",
            None,
            f"Bearer {PREVIOUS_SECRET}",
            404,
            id="rotation-window",
        ),
        pytest.param("GET", "/healthz", None, None, 200, id="public-health"),
        pytest.param(
            "POST", "/v1/operations", "{", None, 401, id="review-1-auth-before-json-parsing"
        ),
        pytest.param(
            "GET", "/v1/operations/x/result", None, None, 401, id="review-1-result-no-header"
        ),
        pytest.param(
            "POST", "/v1/operations/x/cancel", None, None, 401, id="review-1-cancel-no-header"
        ),
        pytest.param(
            "GET", "/v1/does-not-exist", None, None, 401, id="review-1-auth-before-not-found"
        ),
        pytest.param(
            "OPTIONS", "/v1/operations/x", None, None, 401, id="review-1-auth-before-method-routing"
        ),
        pytest.param(
            "GET", "/v1/operations/x/", None, None, 401, id="review-1-auth-before-slash-redirect"
        ),
    ],
)
def test_service_auth_request(
    method: str, path: str, body: str | None, authorization: str | None, expected_status: int
) -> None:
    """Protects #34 and #41 review 1: authenticate before parsing or routing any /v1 call."""
    settings = Settings(
        environment="pilot",
        service_secret=SecretStr(CURRENT_SECRET),
        service_secret_previous=SecretStr(PREVIOUS_SECRET),
        auth_disabled=False,
    )
    headers = {} if authorization is None else {"Authorization": authorization}
    if body is not None:
        headers["Content-Type"] = "application/json"
    with TestClient(create_app(settings=settings)) as client:
        response = client.request(
            method, path, content=body, headers=headers, follow_redirects=False
        )
    assert response.status_code == expected_status
    if expected_status == 401:
        assert response.json()["error"]["code"] == "unauthorized"
        assert response.headers["WWW-Authenticate"] == "Bearer"
    if authorization == f"Bearer {WRONG_SECRET}":
        assert WRONG_SECRET not in response.text


@pytest.mark.parametrize(
    ("environment", "auth_disabled", "secret", "previous_secret", "error_match"),
    [
        pytest.param("pilot", False, None, None, "service_secret", id="missing-secret"),
        pytest.param("pilot", True, None, None, "auth_disabled", id="pilot-cannot-disable"),
        pytest.param("local", True, None, None, None, id="local-explicit-disable"),
        pytest.param("pilot", False, "short", None, "32", id="short-secret"),
        pytest.param(
            "production",
            True,
            CURRENT_SECRET,
            None,
            "auth_disabled",
            id="review-1-production-cannot-disable-with-secret",
        ),
        pytest.param(
            "pilot",
            False,
            CURRENT_SECRET,
            "short",
            "service_secret_previous.*32",
            id="review-1-short-previous-secret",
        ),
        pytest.param(
            "pilot",
            False,
            None,
            PREVIOUS_SECRET,
            "service_secret_previous requires",
            id="review-1-previous-without-current",
        ),
        pytest.param(
            "pilot",
            False,
            "fake-current secret-not-for-production",
            None,
            "whitespace",
            id="review-1-current-secret-with-inner-space",
        ),
    ],
)
def test_service_auth_startup(
    environment: str,
    auth_disabled: bool,
    secret: str | None,
    previous_secret: str | None,
    error_match: str | None,
) -> None:
    """Protects #41 startup guards and review 1: fail closed on unusable auth settings."""
    settings = Settings(
        environment=environment,
        service_secret=SecretStr(secret) if secret is not None else None,
        service_secret_previous=SecretStr(previous_secret) if previous_secret is not None else None,
        auth_disabled=auth_disabled,
    )
    if error_match is not None:
        with pytest.raises(RuntimeError, match=error_match):
            create_app(settings=settings)
    else:
        with TestClient(create_app(settings=settings)) as client:
            assert client.get("/v1/operations/unknown").status_code == 404
