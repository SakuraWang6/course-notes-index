"""Model selection keeps paid, company-hosted and on-device routes separate."""

import json

import httpx
import pytest
import pytest_asyncio

from app.router import MultiModelRouter


pytestmark = pytest.mark.asyncio
ONLINE = "online:qwen-max"
LOCAL = "local:Qwen-Max"
POOL = "online:deepseek-v1.0-flash-0001-local"
COMPANY = "company:deepseek-v1.0-flash-0001-local"
REPLICAS = [f"DeepSeek-V1.0-Flash-0001-Local-{i:02d}" for i in range(1, 4)]
MESSAGES = [{"role": "user", "content": "问"}]


@pytest_asyncio.fixture
async def engine(tmp_path):
    groups = [
        {"group_id": "alpha", "base_url": "https://alpha.invalid/v1", "models": ["qwen-max", "qwen-max-0002"]},
        {"group_id": "beta", "base_url": "https://beta.invalid/v1", "models": ["Qwen-Max"]},
        {"group_id": "pool", "base_url": "https://pool.invalid/v1", "strategy": "latency_round_robin",
         "models": ["DeepSeek-V1.0-Flash-0001-Local-01", "DeepSeek-V1.0-Flash-0001-Local-02",
                    "DeepSeek-V1.0-Flash-0002-Local-01"]},
        {"group_id": "local_ollama", "base_url": "http://127.0.0.1:11434", "provider": "ollama",
         "models": ["Qwen-Max"]},
    ]
    config = tmp_path / "models.json"
    config.write_text(json.dumps({"groups": groups}))
    router = MultiModelRouter(config)
    calls, failures = [], set()

    def respond(request):
        model = json.loads(request.content)["model"] if request.content else None
        calls.append((request.url.host, model))
        if request.url.host == "127.0.0.1":
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "Qwen-Max", "size": 123}]})
            return httpx.Response(200, json={"model": model, "message": {"content": "ok"}, "done": True})
        if model in failures:
            return httpx.Response(503)
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')

    router._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        yield router, calls, failures
    finally:
        await router.close()


async def test_grouping_preserves_versions_and_first_appearance(engine):
    router, _, _ = engine
    status = router.get_model_status()
    assert [(s["id"], s["count"], s["local"]) for s in status] == [
        (ONLINE, 2, False), ("online:qwen-max-0002", 1, False),
        (POOL, 2, False), ("online:deepseek-v1.0-flash-0002-local", 1, False), (LOCAL, 1, True),
    ]
    assert all(s["name"] and s["available"] and s["sample"] is None for s in status)
    assert [n.group_id for n in router.build_candidate_chain()][:3] == ["alpha", "beta", "alpha"]
    assert [n.group_id for n in router.build_candidate_chain(preferred_model=ONLINE)] == [
        "alpha", "beta", "local_ollama",
    ]
    assert not router.build_candidate_chain(preferred_model="local:qwen-max")
    assert not router.build_candidate_chain(preferred_model="online:missing")


@pytest.mark.parametrize("both_fail", [False, True])
async def test_selected_model_tries_its_other_channel_before_local(engine, both_fail):
    router, calls, failures = engine
    failures.add("qwen-max")
    if both_fail:
        failures.add("Qwen-Max")
    events = [e async for e in router.stream_chat(MESSAGES, preferred_model=ONLINE)]
    assert events[-1]["type"] == "done"
    assert events[0]["model_id"] == events[-1]["model_id"] == (LOCAL if both_fail else ONLINE)
    expected = [("alpha.invalid", "qwen-max"), ("beta.invalid", "Qwen-Max")]
    if both_fail:
        expected += [("127.0.0.1", None), ("127.0.0.1", "Qwen-Max")]
    assert calls == expected


@pytest.mark.parametrize("options", [{"preferred_model": LOCAL}, {"offline": True}])
async def test_local_selection_and_offline_never_contact_cloud(engine, options):
    router, calls, _ = engine
    events = [e async for e in router.stream_chat(MESSAGES, **options)]
    assert events[-1]["type"] == "done"
    assert calls == [("127.0.0.1", None), ("127.0.0.1", "Qwen-Max")]


@pytest.mark.parametrize("both_fail", [False, True])
async def test_probe_stays_in_model_and_preserves_routing_state(engine, both_fail):
    router, calls, failures = engine
    first, second, _ = router.group_nodes["pool"]
    failures.add(first.model)
    if both_fail:
        failures.add(second.model)
    cursors = router._rr_cursors.copy()
    sample = await router.probe_model(POOL)
    assert sample["ok"] == (not both_fail)
    assert calls == [("pool.invalid", first.model), ("pool.invalid", second.model)]
    assert next(s["sample"] for s in router.get_model_status() if s["id"] == POOL) == sample
    assert router._rr_cursors == cursors
    assert all(n.total_calls == n.total_failures == n.cooldown_until == 0 for n in (first, second))


async def test_probe_rejects_unknown_and_offline_cloud_targets(engine):
    router, calls, _ = engine
    with pytest.raises(ValueError):
        await router.probe_model(ONLINE, offline=True)
    with pytest.raises(ValueError):
        await router.probe_model("online:missing")
    assert not calls


@pytest.fixture(params=[{"group_id": "company_pool"}, {"group_id": "corp", "scope": "company"}])
def company_engine(engine, request):
    """Include a paid pool with the same model names to detect cross-pool traffic."""
    router, _, _ = engine
    config = json.loads(router.config_path.read_text())
    config["groups"].insert(-1, {
        **request.param, "base_url": "https://corp.invalid/v1",
        "strategy": "latency_round_robin", "models": REPLICAS,
    })
    router.config_path.write_text(json.dumps(config))
    router.reload_config()
    return engine


async def test_company_pool_is_distinct_from_paid_and_offline(company_engine):
    router, calls, _ = company_engine
    status = router.get_model_status()
    company = [s for s in status if s["scope"] == "company"]
    assert [(s["id"], s["count"], s["local"]) for s in company] == [(COMPANY, 3, False)]
    assert next(s["count"] for s in status if s["id"] == POOL) == 2
    assert [n.model_id for n in router.build_candidate_chain(preferred_model=POOL)] == [POOL, POOL, LOCAL]
    assert [n.model_id for n in router.build_candidate_chain(offline=True)] == [LOCAL]
    assert not router.build_candidate_chain(preferred_model=COMPANY, offline=True)
    with pytest.raises(ValueError):
        await router.probe_model(COMPANY, offline=True)
    assert not calls


@pytest.mark.parametrize("all_fail", [False, True])
async def test_company_retries_only_company_replicas_before_local(company_engine, all_fail):
    router, calls, failures = company_engine
    failures.update(REPLICAS if all_fail else REPLICAS[:2])
    events = [e async for e in router.stream_chat(MESSAGES, preferred_model=COMPANY)]
    assert [e["type"] for e in events] == ["model", "delta", "done"]
    assert calls[:3] == [("corp.invalid", model) for model in REPLICAS]
    if all_fail:
        assert calls[3:] == [("127.0.0.1", None), ("127.0.0.1", "Qwen-Max")]
        assert events[0]["model_id"] == events[-1]["model_id"] == LOCAL
    else:
        assert len(calls) == 3
        for e in (events[0], events[-1]):
            assert e["model_id"] == COMPANY and e["scope"] == "company" and not e["local"]


async def test_failed_company_probe_never_switches_to_paid_or_local(company_engine):
    router, calls, failures = company_engine
    failures.update(REPLICAS)
    result = await router.probe_model(COMPANY)
    assert not result["ok"]
    assert calls == [("corp.invalid", model) for model in REPLICAS]
    measured = {s["id"]: s["sample"] for s in router.get_model_status() if s["sample"]}
    assert measured == {COMPANY: result}


@pytest.mark.parametrize("legacy", [False, True])
async def test_company_selection_skips_external_embeddings(company_engine, legacy, monkeypatch):
    from types import SimpleNamespace

    from app import main
    from scripts.eval_accuracy import QueryStream

    router, calls, _ = company_engine
    company = next(m for m in router.get_model_status() if m["scope"] == "company")
    assert company["name"] == "DeepSeek-Local V1.0 Flash 0001"
    monkeypatch.setattr(main, "router_engine", router)
    # Only local lexical retrieval is provided. Any embedding request fails the test.
    monkeypatch.setattr(main, "retriever_engine", SimpleNamespace(
        search_instant=lambda *a, **kw: {
            "hits": [{"slide": {"chapter_order": 1, "slide_no": 3}}], "keywords": [], "elapsed_ms": 0,
        },
        format_hits_for_llm=lambda hits: ["[第1章 P.3] example"],
    ))
    group = next(gid for gid in router.groups_order if router.company_group(gid))
    selection = {"preferred_group": group} if legacy else {"preferred_model": company["id"]}
    stream = QueryStream()
    await stream.post_inprocess(main.app, {"query": "测试", **selection})
    assert stream.meta["offline"] is False and not stream.augmented
    assert stream.model["scope"] == stream.done["scope"] == "company"
    assert calls == [("corp.invalid", REPLICAS[0])]
    if legacy:
        assert all(n.scope in {"company", "local"} for n in router.build_candidate_chain(group))
