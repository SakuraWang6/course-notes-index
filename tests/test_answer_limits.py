"""Check answer budgets against outbound payloads without network or course data."""

import json
from types import SimpleNamespace

import httpx
import pytest

from app import main
from app.router import MultiModelRouter
from scripts.eval_accuracy import QueryStream


@pytest.mark.asyncio
@pytest.mark.parametrize("kind, default, qwen", [
    ("essay", 2200, 4096), ("short", 1400, 1400), ("mcq", 1400, 1400), ("tf", 1400, 1400),
])
async def test_limits_follow_actual_model_on_each_attempt(tmp_path, monkeypatch, kind, default, qwen):
    config = tmp_path / "models.json"
    groups = [
        {"group_id": "a", "models": ["other", "Qwen4-Max"], "base_url": "https://a.invalid"},
        {"group_id": "b", "models": ["qwen4-max"], "base_url": "https://b.invalid", "total_timeout_sec": 65},
        {"group_id": "c", "models": ["qwen4-max"], "base_url": "https://c.invalid", "scope": "company"},
    ]
    config.write_text(json.dumps({"groups": groups}))
    router = MultiModelRouter(config)
    monkeypatch.setattr(main, "router_engine", router)

    async def embeddings(_):
        return None

    monkeypatch.setattr(main, "retriever_engine", SimpleNamespace(
        get_sub_queries=lambda q: [("stem", q, 1.0)], _fetch_query_embeddings=embeddings,
        search_instant=lambda *a, **kw: {
            "hits": [{"slide": {"chapter_order": 1, "slide_no": 2}}], "keywords": [], "elapsed_ms": 0,
        },
        format_hits_for_llm=lambda hits: ["example"],
    ))
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append((request.url.host, body["model"], body["max_tokens"], request.extensions["timeout"]["read"]))
        if len(calls) < 4:
            return httpx.Response(503)
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        router._client = client
        stream = QueryStream()
        await stream.post_inprocess(main.app, {"query": "示例", "question_type": kind})
        assert stream.done["fallback_level"] == 3
        assert calls == [
            ("a.invalid", "other", default, 30),
            ("a.invalid", "Qwen4-Max", qwen, 50 if kind == "essay" else 30),
            ("b.invalid", "qwen4-max", qwen, 65),
            ("c.invalid", "qwen4-max", default, 30),
        ]
        assert (await router.probe("a", "Qwen4-Max"))["ok"]
        assert calls[-1] == ("a.invalid", "Qwen4-Max", 96, 30)
