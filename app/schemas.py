"""Pydantic contracts shared by the lecture index and its HTTP API."""

from typing import Literal

from pydantic import BaseModel

QuestionType = Literal["auto", "mcq", "tf", "short", "essay"]


class SlideRecord(BaseModel):
    """One page of a deck, with speaker notes and optional diagram text."""

    id: int
    deck_name: str
    chapter_order: int
    is_review: bool
    slide_no: int
    section_title: str
    title: str
    body_text: str
    notes_text: str
    ocr_text: str = ""
    has_low_text_image: bool = False


class SearchHit(BaseModel):
    """A ranked slide and the optional context of its adjacent pages."""

    slide: SlideRecord
    score: float
    matched_queries: list[str] = []
    prev_text: str = ""
    next_text: str = ""


class QueryRequest(BaseModel):
    query: str
    question_type: QuestionType = "auto"
    top_k: int = 6
    preferred_group: str | None = None
    preferred_model: str | None = None
    offline: bool = False


class ModelProbeRequest(BaseModel):
    model_id: str
    offline: bool


class ModelNodeStatus(BaseModel):
    group_id: str
    group_name: str
    model: str
    healthy: bool
    cooldown_until: float
    avg_latency_ms: float | None
    calls: int
    failures: int
