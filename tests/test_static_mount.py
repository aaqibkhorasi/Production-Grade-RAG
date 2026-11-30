from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import main
from api.main import _mount_web


def _dist(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>shell</body></html>")
    return dist


def _app_with_mount(dist):
    app = FastAPI()

    @app.post("/query")
    def query() -> dict:
        return {"from": "api"}

    _mount_web(app, dist)
    return app


def test_api_routes_not_shadowed_by_static_mount(tmp_path):
    client = TestClient(_app_with_mount(_dist(tmp_path)))
    response = client.post("/query")
    assert response.status_code == 200
    assert response.json() == {"from": "api"}


def test_root_serves_index_html_when_built(tmp_path):
    client = TestClient(_app_with_mount(_dist(tmp_path)))
    response = client.get("/")
    assert response.status_code == 200
    assert "shell" in response.text


def test_app_starts_without_web_dist(tmp_path):
    app = FastAPI()
    _mount_web(app, tmp_path / "missing")
    assert TestClient(app).get("/").status_code == 404


def test_real_app_health_responds_without_dist():
    client = TestClient(main.app)
    with patch("api.main.get_chroma_collection") as coll:
        coll.return_value.count.return_value = 3
        assert client.get("/health").status_code == 200


def test_real_app_mounts_web_last_so_api_routes_win():
    if not main.WEB_DIST.is_dir():
        # The mount is conditional on a built web/dist; build it to exercise this.
        import pytest

        pytest.skip("web/dist not built")
    assert main.app.routes[-1].name == "web"
    client = TestClient(main.app)
    assert client.get("/openapi.json").status_code == 200
