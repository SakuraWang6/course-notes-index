"""Local evidence must stay traceable and small without losing key subtopics."""

from types import SimpleNamespace

import pytest

from app.local_context import format_local_slides, select_local_slides


def slide(page, chapter=1, **fields):
    return {
        "id": chapter * 100 + page,
        "chapter_order": chapter,
        "is_review": chapter == 99,
        "slide_no": page,
        "title": "",
        **fields,
    }


def select(kind, query, ranked, extra=()):
    retriever = SimpleNamespace(slides=[*ranked, *extra])
    hits = [{"slide": page, "prev_text": "无关相邻页"} for page in ranked]
    return select_local_slides(retriever, query, kind, hits)


@pytest.mark.parametrize(("kind", "limit"), [("tf", 3), ("mcq", 4)])
def test_objective_questions_keep_first_hits_in_order(kind, limit):
    pages = [slide(n, 99) for n in range(1, 9)]
    selected = select(kind, "图书借阅", pages)
    assert selected == pages[:limit]
    blocks = format_local_slides(selected)
    assert blocks[0].startswith("[课程复习 P.1]")
    assert "无关相邻页" not in "".join(blocks)


def test_explicit_chapter_and_quoted_heading_include_the_matching_ocr_page():
    pages = [slide(n, 99, title="图书分类") for n in range(1, 7)]
    wanted = slide(12, 0, ocr_text="图书分类\n小说\n散文")
    selected = select("short", "第0章“图书分类”中包含哪些条目？", pages, [wanted])
    assert selected[0] == wanted
    assert len(selected) == 4
    assert "[第0章 P.12]" in format_local_slides(selected)[0]
    assert "小说 散文" in format_local_slides(selected)[0]


def test_short_answer_restores_a_relevant_neighbor_and_preserves_notes():
    pages = [slide(1, title="阅读方式"), slide(5), slide(9), slide(15)]
    detail = slide(2, notes_text="摘要" * 250 + "亲子共读")
    selected = select("short", "简述阅读方式和亲子共读的关系", pages, [detail])
    assert selected == pages[:3] + [detail]
    assert "亲子共读" in format_local_slides(selected)[-1]


def test_essay_keeps_follow_up_clause_and_avoids_duplicate_pages():
    pages = [slide(i, title="图书借阅") for i in range(1, 12)]
    detail = slide(30, title="图书归还时间", body_text="下周三")
    selected = select("essay", "论述图书借阅。说明图书归还时间和图书归还时间的规定。", pages, [detail])
    assert selected[:3] == pages[:3]
    assert detail in selected
    assert len(selected) == len({s["id"] for s in selected}) <= 8


def test_extreme_fields_keep_notes_ocr_and_attribution_for_each_page():
    pages = [slide(n, title="标题" * 200, body_text="正文" * 1000,
                   notes_text="笔记" * 500, ocr_text="图示" * 300) for n in range(1, 9)]
    blocks = format_local_slides(pages)
    assert sum(map(len, blocks)) < 4100
    for page, block in enumerate(blocks, 1):
        assert block.startswith(f"[第1章 P.{page}]")
        assert all(word in block for word in ("标题", "正文", "笔记", "图示", "…"))
