from fastapi.testclient import TestClient

from philodebat import __version__
from philodebat.api.app import create_app


def test_health() -> None:
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert "x-request-id" in response.headers


def test_version() -> None:
    client = TestClient(create_app())
    assert client.get("/version").json()["version"] == __version__
