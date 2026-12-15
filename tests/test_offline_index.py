"""Exercise the offline index with a tiny, synthetic, text-only deck."""

import sys
from unittest.mock import patch

from pptx import Presentation

from app.retriever import CourseHybridRetriever
from scripts import build_index


def test_small_deck_offline_search(tmp_path, monkeypatch):
    out = tmp_path / "index"
    deck = Presentation()
    for title, body in [("图书馆", "工作日开放。"), ("校园花园", "种植了向日葵和月季。")]:
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
    deck.save(tmp_path / "第1章 示例.pptx")
    monkeypatch.setattr(sys, "argv", [
        "build_index.py", "--offline", "--pptx-dir", str(tmp_path), "--data-dir", str(out),
    ])
    with patch("subprocess.Popen", side_effect=AssertionError("Unexpected program")), \
         patch("httpx.Client", side_effect=AssertionError("Unexpected network")):
        build_index.main()
    retriever = CourseHybridRetriever(out)
    assert len(retriever.slides) == 2
    assert retriever.search_instant("向日葵", top_k=1)["hits"][0]["slide"]["slide_no"] == 2
    assert not retriever.search_instant("冬青树")["hits"]
