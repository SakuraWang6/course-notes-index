"""Build the complete course index: PPTX XML + Speaker Notes + Multi-Engine OCR/VLM + SQLite FTS5 + 1024-d Embeddings."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import indexing_service
from scripts.extract_pptx_raw import extract_all_pptx
from scripts.ocr_engine import SlideOCREngine


def extract_glossary(records: list[dict[str, Any]]) -> list[str]:
    terms: set[str] = set()
    for r in records:
        for src in (r.get("title", ""), r.get("section_title", "")):
            for chunk in re.findall(r"[\u4e00-\u9fff]{2,8}", src):
                if not chunk.startswith(("本章", "小结", "思考", "复习", "内容", "介绍", "第")):
                    terms.add(chunk)
    return sorted(terms)


def run_ocr_for_records(
    records: list[dict[str, Any]],
    data_dir: Path,
    vlm_cfg: dict[str, Any] | None,
    enable_vlm: bool = True,
) -> int:
    cache_path = data_dir / "ocr_cache.json"
    cache: dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    engine = SlideOCREngine(vlm_config=vlm_cfg if enable_vlm else None)
    work_dir = data_dir / "raster_converted"
    target_records = [r for r in records if r.get("image_paths")]
    print(f"[OCR] Processing {len(target_records)} low-text/diagram slides (RapidOCR + Apple Vision + VLM={bool(vlm_cfg and enable_vlm)})...")

    def _worker(rec: dict[str, Any]) -> tuple[int, str, str, bool]:
        cache_key = f"{rec['deck_name']}::s{rec['slide_no']}"
        if cache_key in cache:
            return rec["id"], cache_key, cache[cache_key], True
        img_paths = [Path(p) for p in rec.get("image_paths", []) if Path(p).exists()]
        if not img_paths:
            return rec["id"], cache_key, "", False
        txt = engine.process_slide_images(
            img_paths,
            work_dir=work_dir,
            slide_title=rec.get("title") or rec.get("section_title", ""),
            use_vlm=enable_vlm,
        )
        return rec["id"], cache_key, txt, True

    ocr_filled = 0
    id_map = {r["id"]: r for r in records}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(_worker, r) for r in target_records]
        for fut in concurrent.futures.as_completed(futs):
            rid, ckey, text, should_cache = fut.result()
            if should_cache:
                cache[ckey] = text
            if text:
                id_map[rid]["ocr_text"] = text
                ocr_filled += 1

    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return ocr_filled


def write_sqlite_db(records: list[dict[str, Any]], db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        CREATE TABLE slides (
            id INTEGER PRIMARY KEY,
            deck_name TEXT NOT NULL,
            chapter_order INTEGER NOT NULL,
            is_review INTEGER NOT NULL,
            slide_no INTEGER NOT NULL,
            section_title TEXT NOT NULL,
            title TEXT NOT NULL,
            body_text TEXT NOT NULL,
            notes_text TEXT NOT NULL,
            ocr_text TEXT NOT NULL,
            has_low_text_image INTEGER NOT NULL
        );

        CREATE VIRTUAL TABLE slides_fts USING fts5(
            section_title,
            title,
            body_text,
            notes_text,
            ocr_text,
            content='slides',
            content_rowid='id'
        );
        """
    )

    for r in records:
        conn.execute(
            """
            INSERT INTO slides (
                id, deck_name, chapter_order, is_review, slide_no,
                section_title, title, body_text, notes_text, ocr_text, has_low_text_image
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                r["id"],
                r["deck_name"],
                r["chapter_order"],
                1 if r["is_review"] else 0,
                r["slide_no"],
                r["section_title"],
                r["title"],
                r["body_text"],
                r["notes_text"],
                r.get("ocr_text", ""),
                1 if r.get("has_low_text_image") else 0,
            ),
        )
    conn.execute("INSERT INTO slides_fts(slides_fts) VALUES('rebuild');")
    conn.commit()
    conn.close()


def build_embeddings(records: list[dict[str, Any]], out_npz: Path, qw_cfg: dict[str, Any] | None) -> bool:
    if not qw_cfg:
        print("[Embeddings] Skipping remote embeddings (BM25+FTS5 active).")
        return False

    texts: list[str] = []
    for r in records:
        tag = "课程复习" if r["is_review"] else f"第{r['chapter_order']}章"
        combined = "\n".join(
            filter(
                None,
                [
                    f"{tag} {r['section_title']} {r['title']}",
                    r["body_text"],
                    r["notes_text"],
                    r.get("ocr_text", ""),
                ],
            )
        )
        texts.append(combined[:1800] if combined.strip() else f"{tag} P.{r['slide_no']}")

    batch_size = 10
    batches = [(i, texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
    results: dict[int, list[list[float]]] = {}

    url = f"{qw_cfg['base_url']}/embeddings"
    headers = {
        "Authorization": f"Bearer {qw_cfg['api_key']}",
        "Content-Type": "application/json",
    }
    emb_model = qw_cfg.get("embedding_model", "qwen3.7-text-embedding-flash")

    def _embed_batch(start_idx: int, batch_texts: list[str]) -> tuple[int, list[list[float]]]:
        with httpx.Client(timeout=20.0, trust_env=False) as client:
            for attempt in range(3):
                resp = client.post(
                    url,
                    headers=headers,
                    json={"model": emb_model, "input": batch_texts},
                )
                if resp.status_code == 200:
                    data = sorted(resp.json()["data"], key=lambda x: x["index"])
                    return start_idx, [item["embedding"] for item in data]
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"Embedding batch failed at {start_idx}")

    print(f"[Embeddings] Computing {len(texts)} slide vectors via {emb_model}...")
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_embed_batch, idx, b) for idx, b in batches]
            for fut in concurrent.futures.as_completed(futs):
                s_idx, vecs = fut.result()
                results[s_idx] = vecs

        ordered_vecs: list[list[float]] = []
        for idx, _ in batches:
            ordered_vecs.extend(results[idx])

        arr = np.array(ordered_vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
        arr = arr / norms
        np.savez_compressed(out_npz, embeddings=arr)
        print(f"[Embeddings] Saved {arr.shape} matrix to {out_npz.name}")
        return True
    except Exception as exc:
        print(f"[Embeddings] Warning: remote embedding skipped ({exc}); lexical index remains 100% ready.")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pptx-dir",
        type=Path,
        default=PROJECT_ROOT / "courseware",
        help="Path to PPTX directory",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Output index directory",
    )
    parser.add_argument(
        "--no-vlm",
        action="store_true",
        help="Use offline RapidOCR + Apple Vision only without VLM diagram description",
    )
    parser.add_argument(
        "--require-remote",
        action="store_true",
        help="Fail fast if remote VLM/Embedding API is unreachable (e.g. no network)",
    )
    parser.add_argument("--offline", action="store_true", help="Disable remote VLM and embeddings")
    args = parser.parse_args()
    if args.offline and args.require_remote:
        parser.error("--offline cannot be combined with --require-remote")
    if not args.pptx_dir.is_dir() or not any(p.suffix.lower() == ".pptx" and not p.name.startswith("~$") for p in args.pptx_dir.iterdir()):
        parser.error("Place your own PPTX files in courseware/ or supply --pptx-dir.")

    if args.require_remote:
        qw_test = indexing_service(PROJECT_ROOT / "config.local.json")
        if not qw_test:
            parser.error("No remote indexing service configured.")
        with httpx.Client(timeout=4.0, trust_env=False) as client:
            client.get(f"{qw_test['base_url']}/models", headers={"Authorization": f"Bearer {qw_test['api_key']}"}).raise_for_status()

    t0 = time.perf_counter()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.data_dir / "slide_images"

    print(f"[1/4] Extracting PPTX slides from {args.pptx_dir} ...")
    records = extract_all_pptx(args.pptx_dir, img_dir)
    # Sort canonically by (chapter_order, slide_no) and reassign 1..N IDs so retriever index matches 1:1
    records.sort(key=lambda r: (r["chapter_order"], r["slide_no"]))
    for idx, r in enumerate(records, 1):
        r["id"] = idx
    print(f"      Extracted {len(records)} slides across {len({r['deck_name'] for r in records})} decks.")

    qw_cfg = None if args.offline else indexing_service(PROJECT_ROOT / "config.local.json")

    print("[2/4] Running multi-engine OCR on low-text/diagram slides ...")
    ocr_count = run_ocr_for_records(records, args.data_dir, qw_cfg, enable_vlm=not args.no_vlm)
    print(f"      Enriched {ocr_count} diagram/image slides with OCR & structural text.")

    print("[3/4] Writing glossary & SQLite FTS5 index ...")
    terms = extract_glossary(records)
    (args.data_dir / "terms.txt").write_text("\n".join(terms) + "\n", encoding="utf-8")
    write_sqlite_db(records, args.data_dir / "course_index.db")

    print("[4/4] Building dense semantic vector index ...")
    build_embeddings(records, args.data_dir / "embeddings.npz", qw_cfg)

    dt = time.perf_counter() - t0
    print(f"\nIndex build complete in {dt:.1f}s -> {args.data_dir}")


if __name__ == "__main__":
    main()
