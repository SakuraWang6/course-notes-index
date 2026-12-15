"""Speed samples must describe one real output stream, never a routing estimate."""

import json
import time
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio

from app import router as routing


pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def engine(tmp_path, monkeypatch):
    cloud = {"group_id": "cloud", "base_url": "https://cloud.invalid/v1", "models": ["same"]}
    groups = [
        cloud,
        {**cloud, "group_id": "cluster", "base_url": "https://pool.invalid/v1",
         "strategy": "latency_round_robin", "models": ["same", "sibling"]},
        {"group_id": "local_ollama", "provider": "ollama", "base_url": "http://127.0.0.1:11434",
         "models": ["local:4b"]},
    ]
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"groups": groups}))
    router = routing.MultiModelRouter(config)
    clock = SimpleNamespace(now=10.0, time=time.time)
    clock.perf_counter = lambda: clock.now
    monkeypatch.setattr(routing, "time", clock)
    requests = []
    responses = []

    def respond(request):
        requests.append(request)
        clock.now += 0.25
        return responses.pop(0)

    router._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        yield router, requests, responses, clock
    finally:
        await router.close()


async def test_probe_uses_only_visible_characters_and_does_not_route(engine):
    router, requests, responses, clock = engine
    assert all(node["sample"] is None for node in router.get_status_snapshot())
    node = router.group_nodes["cluster"][0]
    node.record_failure()
    cooldown = node.cooldown_until
    cursors = router._rr_cursors.copy()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for text in ("<think>hidden</think>", "可见", "文本"):
                clock.now += 0.25
                frame = {"choices": [{"delta": {"content": text}}]}
                yield f"data: {json.dumps(frame)}\n\n".encode()
            yield b"data: [DONE]\n\n"

    responses.append(httpx.Response(200, stream=Stream()))
    result = await router.probe("cluster", "same")
    assert result["ok"] and result["source"] == "probe"
    assert result["ttft_ms"] == 750 and result["total_ms"] == 1000
    assert result["chars_per_sec"] == 4 and result["tokens_per_sec"] is None
    assert abs(result["measured_at"] - time.time()) < 5
    assert len(requests) == 1 and requests[0].url.host == "pool.invalid"
    assert json.loads(requests[0].content)["model"] == "same"
    assert [n["sample"] for n in router.get_status_snapshot()] == [None, result, None, None]
    assert node.cooldown_until == cooldown and node.total_calls == node.total_failures == 1
    assert router._rr_cursors == cursors


async def test_local_probe_then_query_replaces_sample_with_ollama_rate(engine):
    router, _, responses, _ = engine
    for count in (8, 12):
        responses.append(httpx.Response(200, json={"models": [{"name": "local:4b", "size": 12345}]}))
        responses.append(httpx.Response(200, json={
            "model": "local:4b", "message": {"content": "正文"}, "done": True, "done_reason": "stop",
            "eval_count": count, "eval_duration": 400_000_000, "prompt_eval_count": 900,
        }))
    sample = await router.probe("local_ollama", "local:4b", offline=True)
    assert sample["ok"] and sample["tokens_per_sec"] == 20
    events = [e async for e in router.stream_chat([{"role": "user", "content": "问"}], offline=True)]
    assert events[-1]["type"] == "done"
    current = events[-1]["sample"]
    assert current["source"] == "query" and current["tokens_per_sec"] == 30
    assert router.get_status_snapshot()[-1]["sample"] == current


@pytest.mark.parametrize("partial", [False, True])
async def test_failed_probe_never_falls_back_or_records_speed(engine, partial):
    router, requests, responses, _ = engine
    if partial:
        responses.append(httpx.Response(200, text='data: {"choices":[{"delta":{"content":"x"}}]}\n\n'))
    else:
        responses.append(httpx.Response(503))
    result = await router.probe("cloud", "same")
    assert len(requests) == 1
    assert not result["ok"] and result["error"]
    assert result["chars_per_sec"] is None and result["tokens_per_sec"] is None
    node = router.get_status_snapshot()[0]
    assert node["sample"] == result and node["healthy"] and not node["calls"]


async def test_invalid_or_offline_cloud_target_fails_before_request(engine):
    router, requests, _, _ = engine
    for group, model, offline in (("cloud", "same", True), ("missing", "same", False),
                                  ("cloud", "sibling", False)):
        with pytest.raises(ValueError):
            await router.probe(group, model, offline=offline)
    assert not requests


@pytest.mark.parametrize("probe", [True, False])
async def test_same_model_retry_includes_wait_in_displayed_speed_only(engine, probe):
    router, requests, responses, _ = engine
    responses.extend([
        httpx.Response(503),
        httpx.Response(200, text='data: {"choices":[{"delta":{"content":"正文"}}]}\n\ndata: [DONE]\n\n'),
    ])
    if probe:
        result = await router.probe_model("online:same")
    else:
        events = [e async for e in router.stream_chat([], preferred_model="online:same")]
        assert events[0]["ttft_ms"] == 500
        result = events[-1]["sample"]
        assert router.group_nodes["cluster"][0].ewma_latency_ms == 250
    assert len(requests) == 2
    assert result["ok"] and result["ttft_ms"] == result["total_ms"] == 500
    assert result["chars_per_sec"] == 4
    assert router.get_model_status()[0]["sample"] == result
