"""Evaluate the course benchmark against the streaming API.

Run with --url for a running server or --inprocess for the local FastAPI app.
Use --offline for a local-only run with verified routing, optionally pinning the
expected model with --expect-model. Review equivalents are annotated
as chapter 99 in expected_slides, so unrelated review pages cannot earn credit.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sqlite3
import sys
import unicodedata
from contextlib import AsyncExitStack, aclosing, closing
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "tests" / "exam_benchmark.json"
DEFAULT_URL = "http://127.0.0.1:8090"
LOCAL_GROUP = "local_ollama"
ENDPOINT = "/api/query/stream"
CITATION = re.compile(r"\[\s*(?:第\s*([0-8])\s*章|课程复习)\s*P\.\s*([1-9]\d*)\s*\]")
CHOICES = r"([A-E](?:[ \t、,/]*[A-E])*)(?![A-Za-z])"
FRAME_END = re.compile(rb"\r?\n\r?\n")


def slide_catalog() -> set[tuple[int, int]] | None:
    """Check citation page numbers when the local index is available."""
    db = ROOT / "data" / "course_index.db"
    if not db.is_file():
        return None
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        return set(conn.execute("SELECT chapter_order, slide_no FROM slides"))


def parse_option(answer: str) -> str | None:
    text = answer.upper().replace("`", "")
    match = re.search(r"参考结论\s*[:：]\s*[\[【(]?\s*" + CHOICES, text.replace("**", ""))
    if not match:
        # Keep the fallback local to the conclusion. Later bullets commonly
        # start with a bold A even when the correct answer is B, C or D.
        if "参考结论" in text:
            text = text.split("参考结论", 1)[1].split("\n", 1)[0]
        match = re.search(r"\*\*\s*" + CHOICES + r"\s*\*\*", text)
    return "".join(re.findall("[A-E]", match[1])) if match else None


def parse_tf(answer: str) -> str | None:
    match = re.search(r"核验结论\s*[:：]\s*.*?(不正确|正确|错误)", answer.replace("**", ""))
    if not match:
        return None
    return "错误" if match[1] == "不正确" else match[1]


def normalize_keyword(text: str) -> str:
    return re.sub(r"[\s*`]+", "", unicodedata.normalize("NFKC", text)).casefold()


def grade_answer(question: dict, answer: str) -> dict:
    text = unicodedata.normalize("NFKC", answer)
    if question["type"] == "mcq":
        option = parse_option(text)
        return {"predicted_option": option, "answer_correct": option == question["expected_option"]}
    if question["type"] == "tf":
        verdict = parse_tf(text)
        return {"predicted_tf": verdict, "answer_correct": verdict == question["expected_tf"]}

    keywords = question["required_keywords"]
    normalized = normalize_keyword(text)
    matched = [k for k in keywords if normalize_keyword(k) in normalized]
    recall = len(matched) / len(keywords)
    return {"matched_keywords": matched, "keyword_recall": recall, "answer_correct": recall >= 0.75}


class QueryStream:
    """Accumulate complete UTF-8 SSE frames and time them at receipt."""

    def __init__(self) -> None:
        self.started = perf_counter()
        self.buffer = b""
        self.hits_ms = self.hits_received_ms = self.ttft_ms = None
        self.pages: set[tuple[int, int]] = set()
        self.pieces: list[str] = []
        self.meta: dict = {}
        self.augmented = False
        self.model: dict = {}
        self.done: dict = {}
        self.error = None

    def elapsed_ms(self) -> float:
        return round((perf_counter() - self.started) * 1000, 2)

    def feed(self, chunk: bytes) -> None:
        self.buffer += chunk
        while end := FRAME_END.search(self.buffer):
            frame, self.buffer = self.buffer[:end.start()], self.buffer[end.end():]
            event = ""
            data = []
            for line in frame.decode("utf-8").split("\n"):
                key, _, value = line.partition(":")
                if key == "event":
                    event = value.strip()
                elif key == "data":
                    data.append(value.strip())
            if data:
                self.record(event, json.loads("\n".join(data)))

    def record(self, event: str, payload: dict) -> None:
        if event == "meta":
            self.meta = payload
        elif event == "hits":
            self.augmented |= bool(payload.get("augmented"))
            # The optional augmented hits arrive later. Keep Stage 1's time.
            if self.hits_received_ms is None:
                self.hits_received_ms = self.elapsed_ms()
                self.hits_ms = payload.get("elapsed_ms", self.hits_received_ms)
            for hit in payload["hits"]:
                slide = hit["slide"]
                self.pages.add((slide["chapter_order"], slide["slide_no"]))
        elif event == "delta" and payload["text"]:
            if self.ttft_ms is None and payload["text"].strip():
                self.ttft_ms = self.elapsed_ms()
            self.pieces.append(payload["text"])
        elif event == "model":
            if self.model or self.done:
                self.error = "Unexpected model event"
            self.model = payload
        elif event == "done":
            if self.done:
                self.error = "Duplicate done event"
            self.done = payload
            if payload.get("partial") or payload.get("done_reason") == "length":
                self.error = "Incomplete model response"
        elif event == "error":
            self.error = payload.get("message") or "SSE error"

    def validate(self, offline: bool, group: str | None, expect_model: str | None) -> str | None:
        if self.error:
            return self.error
        if not self.done or self.ttft_ms is None:
            return "Missing done event or empty answer"
        if offline and (self.meta.get("offline") is not True or self.augmented):
            return "Offline mode unconfirmed or augmented retrieval observed"
        if offline and (self.model.get("local") is not True or self.done.get("done_reason") != "stop"):
            return "Unverified local model or completion"
        if offline or expect_model:
            name = self.model.get("model")
            if not name or self.done.get("model") != name:
                return "Missing or inconsistent model identity"
            if expect_model and name != expect_model:
                return f"Expected model {expect_model}, got {name}"
            for event in (self.model, self.done):
                if offline and (event.get("group_id") != group or event.get("fallback_level") != 0):
                    return "Unexpected group or fallback in offline mode"
        return None

    async def post_inprocess(self, app: Any, payload: dict) -> None:
        # ASGITransport buffers the entire body. Observe send() before it does
        # so that TTFT includes retrieval and routing, but not later deltas.
        async def observed_app(scope, receive, send):
            async def observed_send(message):
                if message["type"] == "http.response.body":
                    self.feed(message.get("body", b""))
                await send(message)

            await app(scope, receive, observed_send)

        transport = httpx.ASGITransport(app=observed_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://local") as client:
            response = await client.post(ENDPOINT, json=payload)
            response.raise_for_status()


async def evaluate(
    question: dict,
    preferred_group: str | None,
    pages: set[tuple[int, int]] | None,
    *,
    client: httpx.AsyncClient | None = None,
    app: Any = None,
    offline: bool = False,
    expect_model: str | None = None,
) -> dict:
    if offline and client is not None:
        raise ValueError("Offline evaluation requires the in-process app")
    if offline and not preferred_group:
        preferred_group = LOCAL_GROUP
    payload = {
        "query": question["query"],
        "question_type": question["type"],
        "preferred_group": preferred_group,
    }
    if offline:
        payload["offline"] = True
    stream = QueryStream()
    try:
        if client is None:
            await stream.post_inprocess(app, payload)
        else:
            async with client.stream("POST", ENDPOINT, json=payload) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    stream.feed(chunk)
    except Exception as exc:
        # A provider/transport failure should still produce a report for this run.
        stream.error = f"{type(exc).__name__}: {exc}"
    total_ms = stream.elapsed_ms()
    answer = "".join(stream.pieces)
    error = stream.validate(offline, preferred_group, expect_model)
    expected = {(s["chapter_order"], s["slide_no"]) for s in question["expected_slides"]}
    context = stream.model.get("context_slides")
    context_pages = {(s["chapter_order"], s["slide_no"]) for s in context or []}
    retrieval_hit = any(
        (c, p + offset) in stream.pages for c, p in expected for offset in (-1, 0, 1)
    )
    # Keep faulty output for diagnosis but never award it keyword or citation credit.
    scored = "" if error else answer
    citations = [(int(chapter or 99), int(page)) for chapter, page in CITATION.findall(scored)]
    route = stream.done or stream.model
    return {
        **question,
        "hits_ms": stream.hits_ms,
        "hits_received_ms": stream.hits_received_ms,
        "ttft_ms": stream.ttft_ms,
        "total_ms": total_ms,
        "offline": stream.meta.get("offline"),
        "augmented": stream.augmented,
        "local": stream.model.get("local"),
        "routed_model": route.get("model"),
        "routed_group": route.get("group_id"),
        "fallback_level": route.get("fallback_level"),
        **{key: stream.done.get(key) for key in (
            "prompt_eval_count", "prompt_eval_duration", "load_duration", "eval_count", "eval_duration", "done_reason"
        )},
        "retrieved_slides": [{"chapter_order": c, "slide_no": p} for c, p in sorted(stream.pages)],
        "retrieval_hit": retrieval_hit,
        "retrieval_exact_hit": bool(expected & stream.pages),
        "context_slides": context,
        "context_exact_hit": bool(expected & context_pages) if context is not None or offline else None,
        "answer": answer,
        **grade_answer(question, scored),
        "citation_count": sum(pages is None or citation in pages for citation in citations),
        "error": error,
    }


def summarize(results: list[dict]) -> dict:
    def average(field: str, kind: str | None = None, scale: int = 100) -> float | None:
        values = [r[field] for r in results if r.get(field) is not None and (not kind or r["type"] == kind)]
        return round(mean(values) * scale, 2) if values else None

    measured = [r for r in results if not r["error"] and r.get("eval_duration") and r.get("eval_count")]
    ttfts = [r["ttft_ms"] for r in results if not r["error"] and r.get("ttft_ms") is not None]
    return {
        "questions": len(results),
        "median_ttft_ms": round(median(ttfts), 2) if ttfts else None,
        "max_ttft_ms": max(ttfts, default=None),
        "generation_tokens_per_sec": round(
            1e9 * sum(r["eval_count"] for r in measured) / sum(r["eval_duration"] for r in measured), 2
        ) if measured else None,
        "errors": sum(bool(r["error"]) for r in results),
        "mcq_accuracy_pct": average("answer_correct", "mcq"),
        "tf_accuracy_pct": average("answer_correct", "tf"),
        "short_keyword_recall_pct": average("keyword_recall", "short"),
        "essay_keyword_recall_pct": average("keyword_recall", "essay"),
        "short_essay_keyword_recall_pct": average("keyword_recall"),
        "retrieval_hit_rate_pct": average("retrieval_hit"),
        "retrieval_exact_hit_rate_pct": average("retrieval_exact_hit"),
        "context_exact_hit_rate_pct": average("context_exact_hit"),
        "avg_hits_ms": average("hits_ms", scale=1),
        "avg_ttft_ms": average("ttft_ms", scale=1),
        "avg_total_ms": average("total_ms", scale=1),
    }


def show(value: float | None, unit: str = "") -> str:
    return "—" if value is None else f"{value:.2f}{unit}"


def print_row(row: dict) -> None:
    recall = show(100 * row["keyword_recall"], "%") if "keyword_recall" in row else "—"
    print(
        f"{row['id']:<8} {row['type']:<6} {'yes' if row['retrieval_hit'] else 'no':<4} "
        f"{'pass' if row['answer_correct'] else 'fail':<6} {recall:>8} {row['citation_count']:>5} "
        f"{show(row['hits_ms']):>9} {show(row['ttft_ms']):>10} {show(row['total_ms']):>11} "
        f"{row['routed_model'] or '—'}",
        flush=True,
    )
    if row["error"]:
        print(f"         Error: {row['error']}", flush=True)


def print_summary(summary: dict) -> None:
    print(f"\n{summary['questions']} questions, {summary['errors']} errors")
    print(f"MCQ Accuracy {show(summary['mcq_accuracy_pct'], '%')}    TF Accuracy {show(summary['tf_accuracy_pct'], '%')}")
    print(
        f"Short/Essay Keyword Recall {show(summary['short_essay_keyword_recall_pct'], '%')} "
        f"(short {show(summary['short_keyword_recall_pct'], '%')}, essay {show(summary['essay_keyword_recall_pct'], '%')})"
    )
    print(
        f"Retrieval Hit Rate ±1 {show(summary['retrieval_hit_rate_pct'], '%')}    "
        f"Exact {show(summary['retrieval_exact_hit_rate_pct'], '%')}    "
        f"Context Exact {show(summary['context_exact_hit_rate_pct'], '%')}"
    )
    print(
        f"Avg Stage-1 {show(summary['avg_hits_ms'], ' ms')}    "
        f"Avg TTFT {show(summary['avg_ttft_ms'], ' ms')}    Avg Total {show(summary['avg_total_ms'], ' ms')}"
    )


def load_banks(banks: list[Path] | None, output: Path | None) -> list[dict]:
    """Reject ambiguous IDs and malformed answer keys before calling any provider."""
    seen = set()
    rows = []
    for bank in banks or [BENCHMARK]:
        if output and bank.resolve() == output.resolve():
            raise SystemExit("The output must not overwrite a question bank.")
        if not bank.is_file():
            raise SystemExit(f"Question bank not found: {bank.name}. Supply --bank PATH.")
        entries = json.loads(bank.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            raise SystemExit(f"Expected a non-empty JSON array in {bank.name}")
        for i, q in enumerate(entries, 1):
            if not isinstance(q, dict) or not isinstance(q.get("id"), str) or not q["id"].strip():
                raise SystemExit(f"Missing question ID in {bank.name} row {i}")
            qid, kind = q["id"], q.get("type")
            if qid in seen:
                raise SystemExit(f"Duplicate question ID: {qid}")
            seen.add(qid)
            if kind not in {"mcq", "tf", "short", "essay"}:
                raise SystemExit(f"Invalid question type for {qid}")
            if not isinstance(q.get("query"), str) or not q["query"].strip():
                raise SystemExit(f"Empty prompt for {qid}")
            pages = q.get("expected_slides")
            if not isinstance(pages, list) or not pages or not all(
                isinstance(page, dict) and type(page.get("chapter_order")) is int
                and type(page.get("slide_no")) is int and page["slide_no"] > 0 for page in pages
            ):
                raise SystemExit(f"Invalid expected_slides for {qid}")
            keywords = q.get("required_keywords")
            if kind in {"short", "essay"}:
                if not isinstance(keywords, list) or not keywords or not all(isinstance(k, str) and k.strip() for k in keywords):
                    raise SystemExit(f"Missing keywords for {qid}")
            elif kind == "tf" and q.get("expected_tf") not in ("正确", "错误"):
                raise SystemExit(f"Invalid expected_tf for {qid}")
            elif kind == "mcq" and not re.fullmatch("[A-E]+", str(q.get("expected_option"))):
                raise SystemExit(f"Invalid expected_option for {qid}")
            rows.append(q)
    return rows


async def retrieval_only(questions: list[dict], output: Path | None) -> int:
    """Read exactly the first hits event. Never start the model stage or remote embeddings."""
    from app.main import api_query_stream
    from app.schemas import QueryRequest

    rows = []
    valid = slide_catalog()
    if not valid:
        raise SystemExit("Build the local course index first.")
    for q in questions:
        expected = {(p["chapter_order"], p["slide_no"]) for p in q["expected_slides"]}
        if not expected <= valid:
            raise SystemExit(f"Unknown page in {q['id']}: {sorted(expected - valid)}")
        response = await api_query_stream(QueryRequest(query=q["query"], question_type=q["type"], offline=True))
        async with aclosing(response.body_iterator) as events:
            # The API always yields retrieval metadata, then lexical hits, before starting inference.
            meta, event = await anext(events), await anext(events)
            if not meta.startswith("event: meta") or not event.startswith("event: hits"):
                raise RuntimeError("Expected the initial retrieval events")
            payload = json.loads(event.split("data: ", 1)[1])
        hits = [(h["slide"]["chapter_order"], h["slide"]["slide_no"]) for h in payload["hits"]]
        exact = expected.intersection(hits)
        rows.append({
            "id": q["id"], "type": q["type"], "elapsed_ms": payload["elapsed_ms"],
            "rank": next((i for i, h in enumerate(hits, 1) if h in expected), None),
            "exact": bool(exact), "all_pages": exact == expected,
            "near": any((c, p + offset) in expected for c, p in hits for offset in (-1, 0, 1)),
            "expected": sorted(expected), "retrieved": hits,
        })
    summary = {
        "questions": len(rows),
        "first": sum(row["rank"] == 1 for row in rows),
        **{key: sum(row[key] for row in rows) for key in ("exact", "all_pages", "near")},
        "average_ms": round(mean(row["elapsed_ms"] for row in rows), 2),
    }
    print(json.dumps(summary))
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"summary": summary, "results": rows}, ensure_ascii=False, indent=2) + "\n")
    return 0


async def run(args: argparse.Namespace) -> int:
    questions = load_banks(args.bank, args.output)
    if args.ids:
        by_id = {q["id"]: q for q in questions}
        ids = list(dict.fromkeys(part for item in args.ids for part in item.split(",")))
        unknown = [qid for qid in ids if qid not in by_id]
        if unknown:
            raise SystemExit(f"Unknown question IDs: {', '.join(unknown)}")
        questions = [by_id[qid] for qid in ids]
    questions = questions[:args.limit]
    if args.retrieval_only:
        sys.path.insert(0, str(ROOT))
        return await retrieval_only(questions, args.output)
    pages = slide_catalog()
    results = []
    warmup_ok = warmup_ms = None
    async with AsyncExitStack() as stack:
        app = client = None
        if args.inprocess:
            sys.path.insert(0, str(ROOT))
            from app.main import app

            if args.local_model:
                # Override only this CLI process. Do not change the viewer's config on disk.
                from app.main import router_engine

                candidates = router_engine.build_candidate_chain(args.preferred_group, offline=True)
                if len(candidates) != 1:
                    raise SystemExit("--local-model requires one local Ollama node in the selected group")
                node = candidates[0]
                stack.callback(setattr, node, "model", node.model)
                node.model = args.local_model
            await stack.enter_async_context(app.router.lifespan_context(app))
            if args.offline:
                start = perf_counter()
                warmup_ok = await app.state.warmup
                warmup_ms = round((perf_counter() - start) * 1000, 2)
                print(f"Local warmup {'OK' if warmup_ok else 'failed'} in {warmup_ms:.0f} ms", flush=True)
        else:
            client = await stack.enter_async_context(httpx.AsyncClient(base_url=args.url, timeout=180, trust_env=False))

        print("ID       Type   Hit  Answer   Recall  Refs   Hits/ms    TTFT/ms    Total/ms Model", flush=True)
        for question in questions:
            row = await evaluate(
                question, args.preferred_group, pages, client=client, app=app,
                offline=args.offline, expect_model=args.expect_model,
            )
            results.append(row)
            print_row(row)

    summary = summarize(results)
    print_summary(summary)
    if args.output:
        report = {
            "summary": summary, "results": results, "preferred_group": args.preferred_group,
            "offline": args.offline, "expect_model": args.expect_model,
            "warmup_ok": warmup_ok, "warmup_ms": warmup_ms,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 1 if summary["errors"] else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, action="append", help="Question bank JSON, repeatable")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--retrieval-only", action="store_true", help="Local retrieval only, no model calls")
    target.add_argument("--url", help=f"Server base URL (default {DEFAULT_URL})")
    target.add_argument("--inprocess", action="store_true", help="Call the local app via ASGITransport")
    parser.add_argument("--offline", action="store_true", help="Force local-only inference in process")
    parser.add_argument("--preferred-group", help="Preferred model group ID")
    parser.add_argument("--local-model", help="Benchmark an installed Ollama tag without editing config (--offline only)")
    parser.add_argument("--expect-model", help="Fail any response from a different model")
    parser.add_argument("--ids", nargs="+", help="Question IDs separated by spaces or commas")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N questions")
    parser.add_argument("--output", type=Path, help="Optional JSON report, e.g. data/eval_report.json")
    args = parser.parse_args(argv)
    if args.local_model:
        if not args.offline:
            parser.error("--local-model requires --offline")
        if args.expect_model and args.expect_model != args.local_model:
            parser.error("--expect-model and --local-model must agree")
        args.expect_model = args.local_model
    if args.offline:
        if args.url is not None:
            parser.error("--offline cannot be used with --url")
        args.inprocess = True
        args.preferred_group = args.preferred_group or LOCAL_GROUP
    if not args.inprocess and args.url is None:
        args.url = DEFAULT_URL
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def main() -> int:
    return asyncio.run(run(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
