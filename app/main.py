"""FastAPI server for the low-profile Course Lecture Notes Index & Precision Lookup System."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import indexing_service
from app.local_context import format_local_slides, select_local_slides
from app.prompts import build_local_messages, build_rag_messages, detect_question_type
from app.retriever import CourseHybridRetriever
from app.router import MultiModelRouter
from app.schemas import ModelProbeRequest, QueryRequest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
STATIC_DIR = PROJECT_ROOT / "app" / "static"
CONFIG_PATH = (
    PROJECT_ROOT / "config.local.json"
    if (PROJECT_ROOT / "config.local.json").exists()
    else PROJECT_ROOT / "config.example.json"
)

QUESTION_LABELS = {
    "mcq": "选择题核验",
    "tf": "判断题核验",
    "short": "简答要点",
    "essay": "论述提纲",
}


def _extract_embedding_cfg(config_path: Path) -> dict[str, str] | None:
    service = indexing_service(config_path)
    if service is None:
        return None
    return {**service, "model": service["embedding_model"]}


router_engine = MultiModelRouter(CONFIG_PATH)
retriever_engine = CourseHybridRetriever(DATA_DIR, embedding_api_cfg=_extract_embedding_cfg(CONFIG_PATH))


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    warmup = application.state.warmup = asyncio.create_task(router_engine.warmup())
    try:
        yield
    finally:
        warmup.cancel()
        await asyncio.gather(warmup, return_exceptions=True)
        await router_engine.close()


app = FastAPI(
    title="Lecture Notes - Index",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


def _sse_frame(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _node_code(group_id: str, model_name: str) -> str:
    snap = router_engine.get_status_snapshot()
    for item in snap:
        if item["group_id"] == group_id and item["model"] == model_name:
            return item["code"]
    return "M1"


@app.get("/api/chapters")
async def api_list_chapters() -> dict[str, Any]:
    return {"chapters": retriever_engine.list_chapters()}


@app.get("/api/chapters/{chapter_order}")
async def api_get_chapter(chapter_order: int) -> dict[str, Any]:
    slides = retriever_engine.get_chapter_slides(chapter_order)
    if not slides:
        raise HTTPException(status_code=404, detail="Chapter not found")
    return {"chapter_order": chapter_order, "slides": slides}


@app.get("/api/slide-image/{chapter_order}/{slide_no}")
async def api_slide_image(chapter_order: int, slide_no: int) -> FileResponse:
    img_path = DATA_DIR / "slides_webp" / f"ch{chapter_order}" / f"s{slide_no}.webp"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Slide image not found")
    return FileResponse(
        img_path,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/slide-thumb/{chapter_order}/{slide_no}")
async def api_slide_thumb(chapter_order: int, slide_no: int) -> FileResponse:
    thumb_path = DATA_DIR / "slides_webp" / f"ch{chapter_order}" / f"thumb_{slide_no}.webp"
    if not thumb_path.exists():
        raise HTTPException(status_code=404, detail="Slide thumbnail not found")
    return FileResponse(
        thumb_path,
        media_type="image/webp",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/models/status")
async def api_models_status() -> dict[str, Any]:
    return {
        "models": router_engine.get_model_status(),
        "groups": list(router_engine.group_meta.values()),
        "nodes": router_engine.get_status_snapshot(),
    }


@app.post("/api/models/probe")
async def api_models_probe(req: ModelProbeRequest) -> dict[str, Any]:
    try:
        sample = await router_engine.probe_model(req.model_id, offline=req.offline)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"model_id": req.model_id, "sample": sample}


@app.post("/api/search")
async def api_instant_search(req: QueryRequest) -> dict[str, Any]:
    kind, cleaned, _ = detect_question_type(req.query, req.question_type)
    res = retriever_engine.search_instant(cleaned, top_k=req.top_k)
    return {
        "query": cleaned,
        "question_type": kind,
        "question_type_label": QUESTION_LABELS[kind],
        **res,
    }


@app.post("/api/query/stream")
async def api_query_stream(req: QueryRequest) -> StreamingResponse:
    raw_q = req.query.strip()
    if not raw_q:
        raise HTTPException(status_code=400, detail="Empty query")

    offline = req.offline or router_engine.local_only(req.preferred_group)
    company = router_engine.company_group(req.preferred_group)
    if req.preferred_model is not None:
        if req.preferred_group is not None:
            raise HTTPException(status_code=400, detail="请选择模型或通道其中一项")
        selected = next((m for m in router_engine.get_model_status() if m["id"] == req.preferred_model), None)
        if not selected or (offline and not selected["local"]):
            raise HTTPException(status_code=400, detail="当前模式下无法使用所选模型，请重新选择")
        offline = selected["local"]
        company = selected["scope"] == "company"
    kind, cleaned, mcq_opts = detect_question_type(raw_q, req.question_type)
    # Use wider context window for multi-facet essay and multi-option MCQ
    if kind == "essay":
        effective_top_k = max(req.top_k, 11)
    elif kind == "mcq":
        effective_top_k = max(req.top_k, 8)
    else:
        effective_top_k = max(req.top_k, 7)

    async def event_generator() -> AsyncIterator[str]:
        yield _sse_frame(
            "meta",
            {
                "query": cleaned,
                "question_type": kind,
                "question_type_label": QUESTION_LABELS[kind],
                "option_count": len(mcq_opts),
                "offline": offline,
                "top_k": effective_top_k,
            },
        )

        # Stage 1 (<30ms): Immediate zero-network lexical + BM25 hits pushed to browser first!
        instant_res = retriever_engine.search_instant(cleaned, top_k=effective_top_k)
        yield _sse_frame(
            "hits",
            {
                "hits": instant_res["hits"],
                "keywords": instant_res["keywords"],
                "elapsed_ms": instant_res["elapsed_ms"],
            },
        )

        # Stage 1.5 (<=650ms): Augment with 1024-dim batch multi-facet semantic vector hits if available
        llm_hits = instant_res["hits"]
        dense_mat = None
        # A company-only request can reach the internal inference pool but
        # must not send the question to the external embedding service.
        if not offline and not company:
            sub_qs = [sq for _, sq, _ in retriever_engine.get_sub_queries(cleaned)]
            dense_mat = await retriever_engine._fetch_query_embeddings(sub_qs[:6])
        if dense_mat is not None:
            aug_res = retriever_engine.search_instant(cleaned, top_k=effective_top_k, dense_vec=dense_mat)
            old_ids = [h["slide"]["id"] for h in llm_hits]
            new_ids = [h["slide"]["id"] for h in aug_res["hits"]]
            if new_ids != old_ids:
                llm_hits = aug_res["hits"]
                yield _sse_frame(
                    "hits",
                    {
                        "hits": aug_res["hits"],
                        "keywords": aug_res["keywords"],
                        "elapsed_ms": aug_res["elapsed_ms"],
                        "augmented": True,
                    },
                )

        if not llm_hits:
            yield _sse_frame("error", {"message": "未在课件索引中检索到相关条目，请尝试缩短关键词。"})
            return

        # Stage 2: Multi-Model Aggregation & Failover Streaming Answer
        messages = []
        if not offline:
            messages = build_rag_messages(cleaned, kind, retriever_engine.format_hits_for_llm(llm_hits))

        local_slides = []

        def local_messages() -> list[dict[str, str]]:
            nonlocal local_slides
            local_slides = select_local_slides(retriever_engine, cleaned, kind, llm_hits)
            return build_local_messages(cleaned, kind, format_local_slides(local_slides))

        max_toks = 2200 if kind == "essay" else 1400

        async for evt in router_engine.stream_chat(
            messages=messages,
            offline=offline,
            local_messages=local_messages,
            preferred_group=req.preferred_group,
            preferred_model=req.preferred_model,
            question_type=kind,
            max_tokens=max_toks,
            temperature=0.05,
        ):
            etype = evt["type"]
            if etype == "model":
                code = _node_code(evt["group_id"], evt["model"])
                if evt["local"]:
                    evt["context_slides"] = [
                        {"chapter_order": s["chapter_order"], "slide_no": s["slide_no"]} for s in local_slides
                    ]
                yield _sse_frame("model", {**evt, "code": code})
            elif etype == "delta":
                yield _sse_frame("delta", {"text": evt["text"]})
            elif etype == "done":
                code = _node_code(evt["group_id"], evt["model"])
                yield _sse_frame("done", {**evt, "code": code})
            elif etype == "error":
                yield _sse_frame("error", {"message": evt["message"]})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/styles.css")
async def serve_root_css() -> FileResponse:
    return FileResponse(STATIC_DIR / "styles.css", media_type="text/css")


@app.get("/app.js")
async def serve_root_js() -> FileResponse:
    return FileResponse(STATIC_DIR / "app.js", media_type="application/javascript")


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
