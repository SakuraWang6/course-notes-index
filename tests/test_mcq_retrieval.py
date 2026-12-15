from pathlib import Path

import pytest

from app.retriever import CourseHybridRetriever


@pytest.mark.parametrize("stem_score, expected_pages", [(25, [2, 3]), (55, [3, 2])])
def test_complete_option_beats_partial_matches_in_shared_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stem_score: int, expected_pages: list[int]
) -> None:
    """A shared section name alone cannot establish the pairing in an option."""
    retriever = CourseHybridRetriever(tmp_path)
    retriever.slides = [
        {
            "deck_name": "sample",
            "slide_no": page,
            "section_title": "System",
            "title": title,
            "body_text": body,
            "notes_text": "",
            "ocr_text": "",
        }
        for page, title, body in (
            (1, "Alpha", "Alpha"),
            (2, "Alpha", "System"),
            (3, "Other", "Beta Device"),
        )
    ]
    # Simulate the strong matches that used to tie at the lexical score cap.
    ranks = {
        "Which pair?": [(2, stem_score)],
        "Alpha System": [(0, 74), (1, 70)],
        "Beta Device": [(2, 20)],
    }
    monkeypatch.setattr(retriever, "_single_lexical_rank", lambda query, top_n: ranks[query])

    result = retriever.search_instant("Which pair?\nA. Alpha System\nB. Beta Device", top_k=1)
    assert [hit["slide"]["slide_no"] for hit in result["hits"]] == expected_pages
