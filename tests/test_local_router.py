"""Local routing, fail-closed behaviour and timing without a running Ollama."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio

from app.router import MultiModelRouter
from scripts.eval_accuracy import QueryStream

MODEL = "qwen1.0:1b"
LOCAL_ID = f"local:{MODEL}"
LOCAL = {
    "group_id": "local_ollama",
    "provider": "ollama",
    "base_url": "http://127.0.0.1:11434",
    "models": [MODEL],
    "extra_body": {"think": False, "options": {"num_ctx": 8192}, "keep_alive": "30m"},
}
CLOUD = {"group_id": "other", "models": ["other"], "base_url": "https://other.invalid/v1"}
INSTALLED = {"name": MODEL, "size": 7000000000}
PROMPT = [{"role": "user", "content": "short"}]


def router_for(tmp_path: Path, handler, local=LOCAL) -> MultiModelRouter:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"groups": [CLOUD, local]}))
    engine = MultiModelRouter(path)
    engine._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return engine


def ndjson(*parts):
    return "".join(json.dumps({"model": MODEL, **part}) + "\n" for part in parts)


def test_reject_nonlocal_origin(tmp_path):
    with pytest.raises(ValueError, match="loopback"):
        router_for(tmp_path, None, {**LOCAL, "base_url": "https://other.invalid"})


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", [{"preferred_group": "local_ollama"}, {"preferred_model": LOCAL_ID}])
async def test_local_choice_bypasses_remote_embedding_and_cooldown(tmp_path, monkeypatch, selection):
    from app import main

    bodies = []

    def handler(req):
        assert req.url.host == "127.0.0.1"
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [INSTALLED]})
        assert req.url.path == "/api/chat" and "authorization" not in req.headers
        body = json.loads(req.content)
        bodies.append(body)
        if not body["messages"]:
            return httpx.Response(200, json={"model": MODEL, "done": True, "done_reason": "load"})
        return httpx.Response(200, text=ndjson(
            {"message": {"thinking": "skip"}},
            {"message": {"content": "text"}},
            {"done": True, "done_reason": "stop", "prompt_eval_count": 285, "eval_count": 11},
        ))

    router = router_for(tmp_path, handler)
    router.group_nodes["local_ollama"][0].record_failure()
    monkeypatch.setattr(main, "router_engine", router)
    slide = {"chapter_order": 1, "slide_no": 3}
    # A minimal retriever deliberately has no embeddings endpoint.
    retriever = SimpleNamespace(search_instant=lambda *a, **kw: {
        "hits": [{"slide": slide}], "keywords": [], "elapsed_ms": 0,
    })
    monkeypatch.setattr(main, "retriever_engine", retriever)
    monkeypatch.setattr(main, "select_local_slides", lambda *a: [slide])
    monkeypatch.setattr(main, "format_local_slides", lambda slides: ["[第1章 P.3] test"])
    async with main.lifespan(main.app):
        assert await main.app.state.warmup
        stream = QueryStream()
        await stream.post_inprocess(main.app, {"query": "测试", **selection})
        assert stream.validate(True, "local_ollama", MODEL) is None
        assert stream.model["model_id"] == stream.done["model_id"] == LOCAL_ID
        assert stream.model["context_slides"] == [slide]
        assert stream.pieces == ["text"]
        assert stream.done["prompt_eval_count"] == 285
    assert len(bodies) == 2
    for body in bodies:
        assert body["options"]["num_ctx"] == 8192 and not body["think"]
        assert body["keep_alive"] == "30m"
        assert not body["truncate"] and not body["shift"]
    assert "test" in bodies[-1]["messages"][-1]["content"]


@pytest_asyncio.fixture
async def model_api(tmp_path, monkeypatch):
    from app import main

    calls = []

    def handler(req):
        calls.append(req.url.path)
        assert req.url.host == "127.0.0.1"
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [INSTALLED]})
        assert json.loads(req.content)["model"] == MODEL
        return httpx.Response(200, text=ndjson({
            "message": {"content": "一月"}, "done": True, "done_reason": "stop",
            "eval_count": 8, "eval_duration": 400_000_000,
        }))

    router = router_for(tmp_path, handler)
    monkeypatch.setattr(main, "router_engine", router)
    monkeypatch.setattr(main, "retriever_engine", SimpleNamespace())
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://127.0.0.1") as client:
            yield client, calls
    finally:
        await router.close()


@pytest.mark.asyncio
async def test_model_api_reports_actual_probe_in_status(model_api):
    client, calls = model_api
    models = (await client.get("/api/models/status")).json()["models"]
    assert [(m["id"], m["sample"]) for m in models] == [("online:other", None), (LOCAL_ID, None)]
    assert not calls
    result = await client.post("/api/models/probe", json={"model_id": LOCAL_ID, "offline": True})
    assert result.status_code == 200
    sample = result.json()["sample"]
    assert result.json()["model_id"] == LOCAL_ID
    assert sample["ok"] and sample["source"] == "probe" and sample["tokens_per_sec"] == 20
    models = (await client.get("/api/models/status")).json()["models"]
    assert [m["sample"] for m in models] == [None, sample]
    assert calls == ["/api/tags", "/api/chat"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("endpoint", "body"), [
    ("/api/models/probe", {"model_id": "online:missing", "offline": False}),
    ("/api/models/probe", {"model_id": "online:other", "offline": True}),
    ("/api/query/stream", {"query": "测试", "preferred_model": "local:missing"}),
    ("/api/query/stream", {"query": "测试", "preferred_model": LOCAL_ID, "preferred_group": "other"}),
])
async def test_invalid_selection_rejected_before_retrieval_or_inference(model_api, endpoint, body):
    client, calls = model_api
    response = await client.post(endpoint, json=body)
    assert response.status_code == 400
    assert not calls


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", [None, {**INSTALLED, "remote_host": "https://remote.invalid"}, {**INSTALLED, "size": 0}])
async def test_missing_or_cloud_weights_fail_closed(tmp_path, entry):
    def handler(req):
        assert req.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [entry] if entry else []})

    router = router_for(tmp_path, handler)
    assert not await router.warmup()
    assert not router.build_candidate_chain("other", offline=True)
    assert not router.build_candidate_chain("local_ollama_7b")
    events = [e async for e in router.stream_chat(PROMPT, offline=True)]
    assert [e["type"] for e in events] == ["error"]
    await router.close()


@pytest.mark.asyncio
async def test_auto_fallback_uses_compact_prompt_and_retries_cooling_local(tmp_path):
    def handler(req):
        if req.url.host == "other.invalid":
            return httpx.Response(503)
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [INSTALLED]})
        assert json.loads(req.content)["messages"] == PROMPT
        return httpx.Response(200, text=ndjson({"message": {"content": "ok"}, "done": True, "done_reason": "stop"}))

    router = router_for(tmp_path, handler)
    for _ in range(2):
        events = [e async for e in router.stream_chat([], local_messages=lambda: PROMPT)]
        assert events[-1]["model"] == MODEL and events[-1]["type"] == "done"
    await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["wrong", "eof", "length", "timeout", "hidden"])
async def test_no_cloud_credit_after_local_failure(tmp_path, end):
    class InterruptedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            if end == "wrong":
                yield ndjson({"model": "unexpected", "message": {"content": "test"}}).encode()
                return
            if end == "hidden":
                yield ndjson({"message": {"thinking": "processing", "content": " "}}).encode()
                await asyncio.sleep(1)
            yield ndjson({"message": {"content": "visible"}}).encode()
            if end == "timeout":
                await asyncio.sleep(1)
            if end != "eof":
                yield ndjson({"done": True, "done_reason": "length" if end == "length" else "stop"}).encode()

    def handler(req):
        assert req.url.host == "127.0.0.1"
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [INSTALLED]})
        return httpx.Response(200, stream=InterruptedStream())

    router = router_for(tmp_path, handler, {**LOCAL, "ttft_timeout_sec": 0.08, "total_timeout_sec": 0.15})
    events = [e async for e in router.stream_chat(PROMPT, offline=True)]
    if end in ("wrong", "hidden"):
        assert [e["type"] for e in events] == ["error"]
    else:
        assert [e["type"] for e in events] == ["model", "delta", "done"]
        assert events[-1]["partial"]
    await router.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["null", '{"choices":[null]}', '{"error":"unavailable"}'])
@pytest.mark.parametrize("emitted", [True, False])
async def test_malformed_cloud_stream_before_and_after_answer(tmp_path, broken, emitted):
    def handler(req):
        if req.url.host == "other.invalid":
            prefix = 'data: {"choices":[{"delta":{"content":"begin"}}]}\n\n' if emitted else ""
            return httpx.Response(200, text=prefix + f"data: {broken}\n\ndata: [DONE]\n\n")
        assert not emitted
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [INSTALLED]})
        return httpx.Response(200, text=ndjson({"message": {"content": "ok"}, "done": True, "done_reason": "stop"}))

    router = router_for(tmp_path, handler)
    events = [e async for e in router.stream_chat(PROMPT)]
    assert events[-1]["model"] == ("other" if emitted else MODEL)
    assert bool(events[-1].get("partial")) == emitted
    await router.close()


@pytest.mark.asyncio
async def test_recovered_cloud_available_only_in_auto_mode(tmp_path):
    def handler(req):
        if req.url.host == "other.invalid":
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(503)

    router = router_for(tmp_path, handler)
    for node in router.build_candidate_chain():
        node.record_failure()
    events = [e async for e in router.stream_chat(PROMPT, offline=True)]
    assert events[-1]["type"] == "error"
    auto = [e async for e in router.stream_chat(PROMPT)]
    assert auto[-1]["model"] == "other" and auto[-1]["fallback_level"] == 1
    await router.close()
