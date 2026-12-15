"""Purely synthetic, in-process channel checks. No real model, deck or API key required."""

import json
from types import SimpleNamespace

import httpx
import pytest

from app.router import MultiModelRouter
from scripts import compare_models as matrix


QUESTION = {"id": "one", "type": "tf", "query": "判断：周五开馆。", "expected_tf": "正确",
            "expected_slides": [{"chapter_order": 1, "slide_no": 2}]}


@pytest.fixture
def setup_matrix(tmp_path, monkeypatch):
    from app import main
    groups = [
        {"group_id": "first", "models": ["Same"], "base_url": "https://first.invalid"},
        {"group_id": "second", "models": ["same", "other"], "base_url": "https://second.invalid"},
        {"group_id": "internal", "scope": "company", "models": ["same"], "base_url": "https://corp.invalid"},
        {"group_id": "local_ollama", "provider": "ollama", "models": ["same"], "base_url": "http://127.0.0.1:11434"},
    ]
    config = tmp_path / "models.json"
    config.write_text(json.dumps({"groups": groups}))
    monkeypatch.setattr(main, "CONFIG_PATH", config)
    monkeypatch.setattr(main, "router_engine", MultiModelRouter(config))

    async def embeddings(_):
        assert retriever.embedding_api_cfg is None

    retriever = SimpleNamespace(
        embedding_api_cfg={"example": True}, get_sub_queries=lambda q: [("stem", q, 1.0)],
        _fetch_query_embeddings=embeddings, format_hits_for_llm=lambda hits: ["example"],
        search_instant=lambda *a, **kw: {
            "hits": [{"slide": QUESTION["expected_slides"][0]}], "keywords": [], "elapsed_ms": 0,
        },
    )
    monkeypatch.setattr(main, "retriever_engine", retriever)
    return main


def test_scopes_channel_enumeration_and_question_sampling(tmp_path, setup_matrix):
    router = setup_matrix.router_engine
    assert [t["scope"] for t in matrix.targets_for(router, matrix.parse_args([]))] == ["local"]
    assert len(matrix.targets_for(router, matrix.parse_args(["--all"]))) == 4
    targets = matrix.targets_for(router, matrix.parse_args(["--all", "--per-channel"]))
    assert [len(t["channels"]) for t in targets] == [1] * 5
    assert ".invalid" not in json.dumps(targets)
    with pytest.raises(SystemExit):
        matrix.targets_for(router, matrix.parse_args(["--model", "online:same"]))
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text(json.dumps([QUESTION, {**QUESTION, "id": "two"}]))
    b.write_text(json.dumps([{**QUESTION, "id": "three", "type": "short", "required_keywords": ["开馆"]}]))
    args = matrix.parse_args(["--bank", str(a), "--bank", str(b), "--per-type", "1"])
    assert [q["id"] for q in matrix.questions_for(args)] == ["one", "three"]
    b.write_text(json.dumps([QUESTION]))
    with pytest.raises(SystemExit, match="Duplicate"):
        matrix.questions_for(args)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["isolated", "pool", "success"])
async def test_failed_channel_cannot_borrow_another_score(setup_matrix, monkeypatch, mode):
    server = setup_matrix
    original = server.router_engine
    args = ["--scope", "online", "--model", "online:same"]
    if mode != "pool":
        args.append("--per-channel")
    targets = matrix.targets_for(original, matrix.parse_args(args))
    target = targets[-1] if mode == "success" else targets[0]
    hosts = []

    def respond(request):
        hosts.append(request.url.host)
        if request.url.host == "first.invalid":
            return httpx.Response(503)
        assert request.url.host == "second.invalid"
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"核验结论：正确"}}]}\n\ndata: [DONE]\n\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        async def mocked_client(self):
            return client

        monkeypatch.setattr(matrix.TargetRouter, "_get_client", mocked_client)
        result = await matrix.benchmark_target(server, target, [QUESTION], {(1, 2)})
    expected = {"isolated": ["first.invalid"], "pool": ["first.invalid", "second.invalid"],
                "success": ["second.invalid"]}
    assert hosts == expected[mode]
    assert result["summary"]["tf_accuracy_pct"] == (0 if mode == "isolated" else 100)
    assert result["summary"]["errors"] == int(mode == "isolated")
    assert result["summary"]["same_model_retries"] == int(mode == "pool")
    if mode == "pool":
        row = result["results"][0]
        assert (row["routed_group"], row["routed_model"], row["fallback_level"]) == ("second", "same", 1)
    assert server.router_engine is original
    assert server.retriever_engine.embedding_api_cfg == {"example": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("tampering", [{"group_id": "other"}, {"model": "other"}, {"fallback_level": 1}])
async def test_final_channel_must_match_first_event(monkeypatch, setup_matrix, tampering):
    server = setup_matrix
    target = matrix.targets_for(server.router_engine, matrix.parse_args(["--scope", "online"]))[0]
    route = {"model_id": "online:same", "scope": "online", "model": "Same", "group_id": "first",
             "local": False, "fallback_level": 0}

    async def fake_stream(*args, **kwargs):
        yield {"type": "model", **route}
        yield {"type": "delta", "text": "核验结论：正确"}
        yield {"type": "done", **route, **tampering}

    monkeypatch.setattr(MultiModelRouter, "stream_chat", fake_stream)
    result = await matrix.benchmark_target(server, target, [QUESTION], None)
    assert result["summary"]["errors"] == 1
    assert result["summary"]["tf_accuracy_pct"] == 0


@pytest.mark.asyncio
async def test_retrieval_only_validates_exact_and_neighbor_hits(setup_matrix, monkeypatch, tmp_path):
    """The same streaming endpoint stops before requesting answer generation."""
    from scripts import eval_accuracy as ev

    def forbidden(*args, **kwargs):
        pytest.fail("Retrieval-only mode must never request embeddings or inference")

    setup_matrix.retriever_engine._fetch_query_embeddings = forbidden
    setup_matrix.router_engine.stream_chat = forbidden
    monkeypatch.setattr(ev, "slide_catalog", lambda: {(1, 2), (1, 3)})
    bank = tmp_path / "mini.json"
    bank.write_text(json.dumps([QUESTION, {
        **QUESTION, "id": "neighbor", "expected_slides": [{"chapter_order": 1, "slide_no": 3}]
    }]))
    output = tmp_path / "report.json"
    assert await ev.run(ev.parse_args(["--retrieval-only", "--bank", str(bank), "--output", str(output)])) == 0
    summary = json.loads(output.read_text())["summary"]
    assert summary["exact"] == summary["first"] == 1
    assert summary["near"] == 2


@pytest.mark.parametrize("kind, invalid", [
    ("mcq", {"expected_option": "x"}), ("tf", {"expected_tf": "unknown"}),
    ("short", {"required_keywords": []}), ("essay", {"required_keywords": [" "]}),
])
def test_rejects_invalid_keys_before_inference(tmp_path, kind, invalid):
    path = tmp_path / 'bank.json'
    path.write_text(json.dumps([{**QUESTION, "type": kind, **invalid}]))
    with pytest.raises(SystemExit):
        matrix.questions_for(matrix.parse_args(["--bank", str(path)]))


def test_report_rejects_cross_model_credit_and_escapes_answers(tmp_path):
    from scripts.channel_report import load_targets, render

    result = {
        **QUESTION, "query": "<b>question</b>", "answer": "<script>alert(1)</script>",
        "routed_group": "first", "routed_model": "same", "fallback_level": 0, "local": False,
        "answer_correct": True, "ttft_ms": 30, "total_ms": 100, "error": None,
    }
    doc = {
        "question_ids": [QUESTION["id"]], "per_channel": True, "remote_embeddings": False,
        "targets": [{"model_id": "online:same", "model_name": "Same", "scope": "online",
                     "channels": [{"group_id": "first", "model": "same"}], "results": [result]}],
    }
    path = tmp_path / "out.json"
    path.write_text(json.dumps(doc))
    page = render(load_targets([path]))
    assert "&lt;script&gt;" in page and "<script>" not in page and "&lt;b&gt;" in page
    result["routed_group"] = "other"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        load_targets([path])
