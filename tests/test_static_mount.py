import importlib
import shutil
from unittest.mock import patch

import pytest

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


@pytest.fixture
def real_app_with_dist():
    # api.main computes WEB_DIST at import, so make a real web/dist exist
    # (only if absent, and remove it again) and reload the module around it.
    created = not main.WEB_DIST.exists()
    if created:
        main.WEB_DIST.mkdir(parents=True)
        (main.WEB_DIST / "index.html").write_text("<html><body>shell</body></html>")
    importlib.reload(main)
    try:
        yield main.app
    finally:
        if created:
            shutil.rmtree(main.WEB_DIST)
            if not any(main.WEB_DIST.parent.iterdir()):
                main.WEB_DIST.parent.rmdir()
        importlib.reload(main)


def test_real_app_mounts_web_last_so_api_routes_win(real_app_with_dist):
    app = real_app_with_dist
    assert app.routes[-1].name == "web"
    client = TestClient(app)
    assert client.get("/openapi.json").status_code == 200
    with patch("api.main.get_chroma_collection") as coll:
        coll.return_value.count.return_value = 3
        assert client.get("/health").status_code == 200
    root = client.get("/")
    assert root.status_code == 200
    assert "<html" in root.text.lower()
