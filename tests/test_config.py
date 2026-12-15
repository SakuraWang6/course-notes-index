"""The release examples must work without private endpoints or credentials."""

import json
from pathlib import Path

from app.config import configured_groups, indexing_service
from app.router import MultiModelRouter


def test_example_only_enables_local_inference(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "config.example.json"
    for group in json.loads(path.read_text())["groups"]:
        assert "api_key" not in group
        if "api_key_env" in group:
            monkeypatch.setenv(group["api_key_env"], "synthetic")
    assert [m["scope"] for m in MultiModelRouter(path).get_model_status()] == ["local"]
    assert indexing_service(path) is None


def test_environment_credential_and_explicit_embedding_opt_in(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    group = {"group_id": "example", "base_url": "https://example.test/v1",
             "api_key_env": "COURSE_TEST_KEY", "models": ["chat"]}
    path.write_text(json.dumps({"groups": [group]}))
    monkeypatch.delenv("COURSE_TEST_KEY", raising=False)
    assert not configured_groups(path)
    monkeypatch.setenv("COURSE_TEST_KEY", "synthetic")
    assert configured_groups(path)[0]["api_key"] == "synthetic"
    assert indexing_service(path) is None
    group["embedding_model"] = "embedding"
    path.write_text(json.dumps({"groups": [group]}))
    assert indexing_service(path)["embedding_model"] == "embedding"
    assert "synthetic" not in path.read_text()
