"""Streaming benchmark checks with a small ASGI stand-in, no providers or index needed."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from scripts import eval_accuracy as ev


PAGE = {"chapter_order": 1, "slide_no": 4}
NEIGHBOR = {**PAGE, "slide_no": 3}
QUESTION = {
    "query": "测试", "type": "short", "required_keywords": ["关键词"], "expected_slides": [PAGE],
}
ROUTE = {"group_id": "local_ollama", "model": "sample:4b", "fallback_level": 0}
STATS = {"prompt_eval_count": 1050, "eval_count": 64, "eval_duration": 500000000, "done_reason": "stop"}


def stream_app(events: dict, requests: list):
    async def app(scope, receive, send):
        requests.append(json.loads((await receive())["body"]))
        await send({"type": "http.response.start", "status": 200})
        for name, value in events.items():
            frame = f"event: {name}\ndata: {json.dumps(value, ensure_ascii=False)}\n\n".encode()
            await send({"type": "http.response.body", "body": frame, "more_body": True})
        await send({"type": "http.response.body", "body": b""})

    return app


@pytest.fixture()
def events():
    return {
        "meta": {"offline": True},
        "hits": {"hits": [{"slide": PAGE}, {"slide": NEIGHBOR}]},
        "model": {**ROUTE, "local": True, "context_slides": [NEIGHBOR]},
        "delta": {"text": "关键词 [第1章 P.4]"},
        "done": {**ROUTE, **STATS},
    }


def test_offline_forces_inprocess_and_rejects_url():
    args = ev.parse_args(["--offline", "--expect-model", "sample:4b"])
    assert args.inprocess and args.preferred_group == "local_ollama" and not args.url
    assert ev.parse_args([]).url == "http://127.0.0.1:8090"
    with pytest.raises(SystemExit) as exc:
        ev.parse_args(["--offline", "--url", "http://127.0.0.1:8090"])
    assert exc.value.code == 2
    assert ev.parse_args(["--offline", "--local-model", "sample:4b"]).expect_model == "sample:4b"
    with pytest.raises(SystemExit):
        ev.parse_args(["--local-model", "sample:4b"])
    with pytest.raises(SystemExit):
        ev.parse_args(["--offline", "--local-model", "sample:4b", "--expect-model", "another"])


@pytest.mark.asyncio
async def test_offline_run_waits_for_warmup_and_reports_it(events, monkeypatch, tmp_path):
    requests = []
    app = stream_app(events, requests)

    async def warmup():
        assert not requests
        return True

    @asynccontextmanager
    async def lifespan(local_app):
        local_app.state = SimpleNamespace(warmup=asyncio.create_task(warmup()))
        yield

    app.router = SimpleNamespace(lifespan_context=lifespan)
    monkeypatch.setitem(sys.modules, "app.main", SimpleNamespace(app=app))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(ev, "slide_catalog", lambda: None)
    benchmark = tmp_path / "questions.json"
    benchmark.write_text(json.dumps([{**QUESTION, "id": i} for i in ("a", "b", "c")]))
    monkeypatch.setattr(ev, "BENCHMARK", benchmark)
    report = tmp_path / "report.json"
    args = ev.parse_args(["--offline", "--ids", "b,a", "--output", str(report)])
    assert await ev.run(args) == 0
    data = json.loads(report.read_text())
    assert data["warmup_ok"] and data["warmup_ms"] >= 0
    assert [r["id"] for r in data["results"]] == ["b", "a"]


@pytest.mark.asyncio
async def test_offline_audit_and_exact_context(events):
    requests = []
    app = stream_app(events, requests)
    row = await ev.evaluate(QUESTION, None, None, app=app, offline=True, expect_model=ROUTE["model"])
    assert requests == [{"query": "测试", "question_type": "short", "offline": True, "preferred_group": "local_ollama"}]
    assert row["answer_correct"] and not row["error"]
    assert row["offline"] and not row["augmented"]
    assert {key: row[key] for key in STATS} == STATS
    assert row["context_slides"] == [NEIGHBOR]
    assert row["retrieval_exact_hit"] and not row["context_exact_hit"]

    events["hits"]["hits"] = [{"slide": NEIGHBOR}]
    neighbor = await ev.evaluate(QUESTION, None, None, app=app, offline=True)
    assert neighbor["retrieval_hit"] and not neighbor["retrieval_exact_hit"]
    summary = ev.summarize([row, neighbor])
    assert summary["retrieval_hit_rate_pct"] == 100
    assert summary["retrieval_exact_hit_rate_pct"] == 50
    assert summary["context_exact_hit_rate_pct"] == 0
    assert summary["generation_tokens_per_sec"] == 128


@pytest.mark.asyncio
@pytest.mark.parametrize(("event", "change"), [
    ("meta", None), ("meta", {"offline": False}), ("hits", {"augmented": True}),
    ("model", {"local": False}), ("done", {"done_reason": None}),
    ("model", None), ("model", {"group_id": "remote"}), ("model", {"model": "other"}),
    ("model", {"fallback_level": 1}), ("done", None), ("done", {"model": "other"}),
    ("done", {"group_id": "remote"}), ("done", {"fallback_level": 1}),
    ("done", {"done_reason": "length"}), ("done", {"partial": True}),
])
async def test_unverified_answers_earn_no_credit(events, event, change):
    if change is None:
        del events[event]
    else:
        events[event].update(change)
    row = await ev.evaluate(QUESTION, None, None, app=stream_app(events, []), offline=True)
    assert row["error"] and row["answer"] and not row["answer_correct"]
    assert row["keyword_recall"] == row["citation_count"] == 0


@pytest.mark.asyncio
async def test_online_allows_fallback_but_respects_model_assertion(events):
    del events["meta"]
    events["hits"]["augmented"] = True
    for event in ("model", "done"):
        events[event].update(group_id="remote", fallback_level=1)
    requests = []
    app = stream_app(events, requests)
    row = await ev.evaluate(QUESTION, "primary", None, app=app)
    assert row["answer_correct"] and "offline" not in requests[0]
    mismatch = await ev.evaluate(QUESTION, "primary", None, app=app, expect_model="other")
    assert mismatch["error"] and not mismatch["answer_correct"]
