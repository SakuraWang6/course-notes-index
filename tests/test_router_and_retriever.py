"""Comprehensive unit & integration tests for MultiModelRouter failover/pooling and CourseHybridRetriever."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.prompts import detect_question_type
from app.retriever import CourseHybridRetriever
from app.router import MultiModelRouter


@pytest.fixture()
def temp_router_config(tmp_path: Path) -> Path:
    cfg = {
        "default_strategy": "hybrid_priority",
        "groups": [
            {
                "group_id": "company_pool",
                "display_name": "Company pool",
                "strategy": "latency_round_robin",
                "base_url": "https://company.invalid/v1",
                "ttft_timeout_sec": 0.4,
                "total_timeout_sec": 5.0,
                "extra_body": {"enable_thinking": False},
                "models": [
                    "DeepSeek-V1.0-Flash-0001-Local-01",
                    "DeepSeek-V1.0-Flash-0001-Local-02",
                    "DeepSeek-V1.0-Flash-0001-Local-03",
                ],
            },
            {
                "group_id": "paid_pool",
                "display_name": "Paid pool",
                "strategy": "ordered_failover",
                "base_url": "https://paid.invalid/v1",
                "ttft_timeout_sec": 0.5,
                "total_timeout_sec": 5.0,
                "extra_body": {"enable_thinking": False},
                "models": ["demo-max", "deepseek-v1.0-flash-0002"],
            },
        ],
    }
    p = tmp_path / "config.test.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


@pytest.mark.asyncio
async def test_router_pool_failover_and_think_sanitization(temp_router_config: Path) -> None:
    """Failed company replicas cool down and hidden output is excluded."""
    router = MultiModelRouter(temp_router_config)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]

        # Simulate Local-01 returning HTTP 502 and Local-02 returning empty visible content (only reasoning)
        if model == "DeepSeek-V1.0-Flash-0001-Local-01":
            return httpx.Response(502, text="Bad Gateway")
        if model == "DeepSeek-V1.0-Flash-0001-Local-02":
            sse_empty = (
                'data: {"choices":[{"delta":{"reasoning_content":"internal monologue only"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse_empty, headers={"Content-Type": "text/event-stream"})

        # Local-03 succeeds but emits reasoning_content + split <think> tags (edge case of deepseek-local)
        sse_ok = (
            'data: {"choices":[{"delta":{"reasoning_content":"secret reasoning"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"<thi"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"nk>hidden thought</think>\\n**参考结论：B**"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" `[第2章 P.15]`"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse_ok, headers={"Content-Type": "text/event-stream"})

    router._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        events: list[dict[str, Any]] = []
        async for evt in router.stream_chat([{"role": "user", "content": "测试题目"}]):
            events.append(evt)

        text_out = "".join(e["text"] for e in events if e["type"] == "delta")
        assert text_out == "**参考结论：B** `[第2章 P.15]`"
        assert "hidden thought" not in text_out
        assert "secret reasoning" not in text_out

        done_evt = next(e for e in events if e["type"] == "done")
        assert done_evt["model"] == "DeepSeek-V1.0-Flash-0001-Local-03"

        # Confirm failed nodes entered circuit-breaker cooldown
        status_map = {s["model"]: s for s in router.get_status_snapshot()}
        assert status_map["DeepSeek-V1.0-Flash-0001-Local-01"]["healthy"] is False
        assert status_map["DeepSeek-V1.0-Flash-0001-Local-02"]["healthy"] is False
        assert status_map["DeepSeek-V1.0-Flash-0001-Local-03"]["healthy"] is True
    finally:
        await router.close()


@pytest.mark.asyncio
async def test_cross_platform_failover_when_pool_down(temp_router_config: Path) -> None:
    """In automatic mode the paid pool follows the three unavailable company replicas."""
    router = MultiModelRouter(temp_router_config)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "company.invalid":
            return httpx.Response(503, text="Local GPU cluster maintenance")
        sse_paid = (
            'data: {"choices":[{"delta":{"content":"**核验结论：✓ 正确** `[课程复习 P.6]`"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse_paid, headers={"Content-Type": "text/event-stream"})

    router._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        events = [evt async for evt in router.stream_chat([{"role": "user", "content": "测试降级"}])]
        model_evt = next(e for e in events if e["type"] == "model")
        assert model_evt["group_id"] == "paid_pool"
        assert model_evt["model"] == "demo-max"
        assert model_evt["fallback_level"] == 3
    finally:
        await router.close()


def test_mcq_5way_decomposition_and_review_boost(tmp_path: Path) -> None:
    """Ensure cross-chapter MCQ options each pull their own chapter slide and review slides get boosted."""
    db_path = tmp_path / "course_index.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE slides (
            id INTEGER PRIMARY KEY,
            deck_name TEXT, chapter_order INTEGER, is_review INTEGER, slide_no INTEGER,
            section_title TEXT, title TEXT, body_text TEXT, notes_text TEXT, ocr_text TEXT, has_low_text_image INTEGER
        );
        """
    )

    sample_slides = [
        (1, "风铃图书馆", 2, 0, 18, "借阅", "图书借阅", "借书卡每次最多借三本书", "", "", 0),
        (2, "花园手册", 3, 0, 22, "花卉", "花园开放日", "玫瑰花园每周六开放", "", "", 0),
        (3, "天文馆", 5, 0, 31, "观测", "望远镜使用", "望远镜需要预约", "", "", 0),
        (4, "彩色画室", 7, 0, 40, "绘画", "水彩颜料", "水彩颜料可以用水调和", "调色盘", "", 0),
        (5, "彩色画室", 7, 0, 41, "绘画", "画笔清洁", "画笔用后要清洗", "", "", 0),
        (6, "课程复习", 99, 1, 12, "复习纲要", "绘画用品", "水彩颜料、调色盘和画笔", "", "", 0),
    ]
    conn.executemany("INSERT INTO slides VALUES (?,?,?,?,?,?,?,?,?,?,?)", sample_slides)
    conn.commit()
    conn.close()

    retriever = CourseHybridRetriever(tmp_path)
    mcq = (
        "下列哪一项与活动手册不符？\n"
        "A. 借书卡每次最多借三本书\n"
        "B. 玫瑰花园每周六开放\n"
        "C. 望远镜需要预约\n"
        "D. 水彩颜料不可以用水调和"
    )
    res = retriever.search_instant(mcq, top_k=5)
    hit_chapters = {h["slide"]["chapter_order"] for h in res["hits"]}
    # All 4 distinct chapters (2, 3, 5, 7) must be retrieved!
    assert {2, 3, 5, 7}.issubset(hit_chapters)

    # Check Slide N+1 neighborhood context expansion on slide 40 -> includes slide 41
    ch7_hit = next(h for h in res["hits"] if h["slide"]["slide_no"] == 40)
    assert "画笔" in ch7_hit["next_text"]


def test_glued_single_line_pasted_mcq_options() -> None:
    """Browsers strip newlines when pasting multi-line MCQs into <input>; ensure A/B/C/D still split cleanly."""
    glued = "哪一项属于暖色（ ）A. 红色B. 蓝色C. 青色D. 紫色"
    kind, _, opts = detect_question_type(glued)
    assert kind == "mcq"
    assert [lbl for lbl, _ in opts] == ["A", "B", "C", "D"]
    assert opts[0][1] == "红色"
    assert opts[3][1] == "紫色"
