"""Read credentials from the environment without writing them to project files."""

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def configured_groups(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    groups = []
    for group in json.loads(path.read_text(encoding="utf-8")).get("groups", []):
        variable = group.get("api_key_env")
        if variable:
            key = os.environ.get(variable)
            if not key or (urlsplit(group["base_url"]).hostname or "").endswith(".invalid"):
                continue
            group["api_key"] = key
        groups.append(group)
    return groups


def indexing_service(path: Path) -> dict[str, str] | None:
    """Only use a service explicitly enabled for optional remote indexing."""
    for group in configured_groups(path):
        if group.get("embedding_model") and group.get("api_key"):
            return {
                "base_url": group["base_url"].rstrip("/"),
                "api_key": group["api_key"],
                "model": group["models"][0],
                "embedding_model": group["embedding_model"],
            }
    return None
