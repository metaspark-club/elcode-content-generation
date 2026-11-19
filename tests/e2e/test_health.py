"""Service skeleton smoke scenario.

Protects: #36 "Scaffold the repo" — the service boots and answers /healthz
(the app's and compose's readiness checks depend on it).
"""

from fastapi.testclient import TestClient
from pydantic import SecretStr

from content_gen import __version__
from content_gen.config import Settings
from content_gen.main import create_app


def test_service_boots_and_reports_health() -> None:
    response = TestClient(
        create_app(Settings(service_secret=SecretStr("fake-health-test-secret-not-for-production")))
    ).get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}
