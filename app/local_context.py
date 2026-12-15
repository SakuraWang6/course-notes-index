"""Compact, page-attributed evidence for local inference."""

from __future__ import annotations

import re
from collections import Counter

from app.retriever import CourseHybridRetriever, tokenize_bilingual


def _text(slide: dict) -> str:
    return "\n".join(slide.get(k) or "" for k in ("title", "body_text", "notes_text", "ocr_text")).lower()


def _terms(text: str) -> set[str]:
    return {w for w in tokenize_bilingual(text) if len(w) >= 2}


def _essay_pages(query: str, pool: list[dict], seeds: list[dict]) -> list[dict]:
    """Cover follow-up clauses even if the opening topic dominates BM25."""
    covered = "\n".join(map(_text, seeds))
    candidates = [(s, _text(s)) for s in pool]
    picks: dict[int, tuple[int, dict]] = {}
    for clause in re.split(r"[，。；、？！,;和]", query, maxsplit=12)[1:12]:
        if len(clause) < 3:
            continue
        # Overlapping pairs retain terms that Jieba splits into single characters.
        terms = _terms(clause) | set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", clause))
        scored = []
        for slide, text in candidates:
            matches = [w for w in terms if w in text]
            if len(matches) < 2:
                continue
            title = slide["title"].lower()
            score = sum((1 if w in covered else 3) * (2 if w in title else 1) for w in matches)
            scored.append((score, slide))
        if scored:
            score, page = max(scored, key=lambda pair: pair[0])
            previous = picks.get(page["id"])
            if previous is None or score > previous[0]:
                picks[page["id"]] = (score, page)

    result = [p for _, p in sorted(picks.values(), key=lambda pair: -pair[0])]
    # A term that occurs on just one page can point to a missed sub-question.
    covered += "\n" + "\n".join(map(_text, result))
    missing = {word for word in _terms(query) if word not in covered}
    unique = {w for w in missing if sum(w in text for _, text in candidates) == 1}
    result.extend(slide for slide, text in candidates if any(w in text for w in unique))
    return result


def select_local_slides(
    retriever: CourseHybridRetriever, query: str, kind: str, hits: list[dict]
) -> list[dict]:
    ranked = [hit["slide"] for hit in hits]
    if not ranked or kind in ("tf", "mcq"):
        return ranked[:3] if kind == "tf" else ranked[:4]

    # Look beyond the top hits for an explicitly named chapter or OCR-only heading.
    chapters = Counter(s["chapter_order"] for s in ranked if not s["is_review"])
    chapter = re.search(r"第\s*(\d{1,3})\s*章", query)
    if chapter:
        target = int(chapter[1])
    else:
        target = chapters.most_common(1)[0][0] if chapters else ranked[0]["chapter_order"]
    pool = [s for s in retriever.slides if s["chapter_order"] == target]
    phrases = re.findall(r'[“「《"]([^”」》"]{3,})[”」》"]', query.lower())
    if phrases:
        matches = [s for s in pool if any(p in _text(s) for p in phrases)]
        matches.sort(key=lambda s: sum(p in _text(s) for p in phrases), reverse=True)
        ranked = matches[:2] + ranked

    if kind == "essay":
        ranked = ranked[:3] + _essay_pages(query, pool, ranked[:3]) + ranked[3:]
    elif not phrases:
        # A list and its explanations often occupy consecutive pages. Restore
        # one relevant neighbor, without appending two raw neighbors per hit.
        numbers = {s["slide_no"] for s in ranked[:3] if s["chapter_order"] == target}
        adjacent = {n + offset for n in numbers for offset in (-1, 1)} - numbers
        neighbors = [s for s in pool if s["slide_no"] in adjacent]
        terms = _terms(query)
        if neighbors:
            neighbor = max(neighbors, key=lambda s: sum(t in _text(s) for t in terms))
            if any(t in _text(neighbor) for t in terms):
                ranked.insert(3, neighbor)

    unique = {}
    for slide in ranked:
        unique.setdefault(slide["id"], slide)
    return list(unique.values())[:8 if kind == "essay" else 4]


def format_local_slides(slides: list[dict]) -> list[str]:
    """Limit each field independently so long notes cannot crowd out OCR."""
    blocks = []
    fields = (
        ("body_text", "", 360),
        ("notes_text", "备注 ", 650 if len(slides) <= 4 else 180),
        ("ocr_text", "图表 ", 240),
    )
    page_budget = 3200 // max(1, len(slides))
    for slide in slides:
        chapter = "课程复习" if slide["is_review"] else f"第{slide['chapter_order']}章"
        lines = [f"[{chapter} P.{slide['slide_no']}] {slide['title'][:70]}"]
        parts = [(label, re.sub(r"\s+", " ", slide.get(field) or "").strip(), limit)
                 for field, label, limit in fields]
        size = sum(min(len(text), limit) for _, text, limit in parts)
        for label, text, limit in parts:
            if text:
                budget = min(len(text), limit) * page_budget // max(page_budget, size)
                lines.append(label + text[:budget] + ("…" if len(text) > budget else ""))
        blocks.append("\n".join(lines))
    return blocks
