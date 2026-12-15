"""Chinese/English course retrieval with BM25, optional embeddings and neighboring slides."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import httpx
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from app.prompts import extract_mcq_parts

TOKEN_RE = re.compile(r"[a-zA-Z0-9_\-\+/\.]{2,}|[\u4e00-\u9fff]+")
TOC_TITLE_RE = re.compile(r"^(?:目录|本章内容|内容提纲|教学内容|课程内容|本章提纲|提纲)$")


def decompose_complex_query(query: str) -> list[tuple[str, str, float]]:
    """Decompose multi-clause / multi-facet short-answer & essay prompts into targeted sub-queries."""
    sentences = [s.strip() for s in re.split(r"[。；？！\n]+", query) if len(s.strip()) >= 4]
    if len(sentences) <= 1 and len(query) < 42:
        return [("全文", query, 1.0)]

    # Extract core subject anchor from the opening clause
    anchor = re.sub(r"^(?:试论述|论述|简述|试分析|试述|结合课件|请说明|如何围绕)", "", sentences[0]).strip()
    anchor = re.split(r"[，,、的与和及]", anchor)[0][:18].strip() or sentences[0][:18]
    has_defense_cue = bool(re.search(r"(防御|防范|防护|保护|措施|对策|降低.*风险)", query))
    def_word = " 防御 保护" if has_defense_cue else ""

    subs: list[tuple[str, str, float]] = [("主干", query, 1.15)]
    for s_idx, sent in enumerate(sentences[:4], 1):
        # If sentence enumerates parallel facets with `、` / `和` (e.g. "结合A、B、C和D，说明...")
        enum_parts = [p.strip() for p in re.split(r"[、]|(?<=[\u4e00-\u9fff]{2})和(?=[\u4e00-\u9fff]{2})", sent) if 2 <= len(p.strip()) <= 16]
        if len(enum_parts) >= 3:
            for f_idx, facet in enumerate(enum_parts[:5], 1):
                clean_f = re.sub(r"^(?:结合|从|围绕|以及|包括)", "", facet).strip()
                if len(clean_f) >= 2:
                    subs.append((f"维度{s_idx}.{f_idx}", f"{anchor}{def_word} {clean_f}", 0.85))
        elif s_idx > 1 or len(sentences) > 1:
            subs.append((f"分句{s_idx}", f"{anchor} {sent}", 0.9))

    return subs[:7]


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize mixed Chinese + English course terms cleanly."""
    if not text:
        return []
    lower = text.lower()
    tokens: list[str] = []
    # Extract English words and acronyms.
    for m in re.finditer(r"[a-z0-9][a-z0-9_\-\+/\.]{1,}", lower):
        tokens.append(m.group(0))
    # Jieba cut for Chinese + mixed words
    for w in jieba.cut_for_search(lower):
        w = w.strip()
        if len(w) >= 2 or ("\u4e00" <= w <= "\u9fff"):
            tokens.append(w)
    return tokens


class CourseHybridRetriever:
    def __init__(
        self,
        data_dir: Path,
        embedding_api_cfg: dict[str, str] | None = None,
    ) -> None:
        self.data_dir = data_dir
        self.db_path = data_dir / "course_index.db"
        self.terms_path = data_dir / "terms.txt"
        self.emb_path = data_dir / "embeddings.npz"
        self.embedding_api_cfg = embedding_api_cfg  # {"base_url": ..., "api_key": ..., "model": "qwen3.7-text-embedding-flash"}

        self.slides: list[dict[str, Any]] = []
        self.id_to_idx: dict[int, int] = {}
        self.deck_slide_map: dict[tuple[str, int], int] = {}
        self.bm25: BM25Okapi | None = None
        self.embeddings: np.ndarray | None = None  # shape (N, D), L2-normalized float32
        self._load_index()

    def _load_index(self) -> None:
        if self.terms_path.exists():
            for line in self.terms_path.read_text(encoding="utf-8").splitlines():
                term = line.strip()
                if len(term) >= 2:
                    jieba.add_word(term, freq=20000)

        if not self.db_path.exists():
            return

        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, deck_name, chapter_order, is_review, slide_no,
                   section_title, title, body_text, notes_text, ocr_text, has_low_text_image
            FROM slides
            ORDER BY chapter_order ASC, slide_no ASC
            """
        ).fetchall()
        conn.close()

        self.slides = []
        self.id_to_idx = {}
        self.deck_slide_map = {}
        tokenized_corpus: list[list[str]] = []

        for idx, r in enumerate(rows):
            item = dict(r)
            item["is_review"] = bool(item["is_review"])
            item["has_low_text_image"] = bool(item["has_low_text_image"])
            full_searchable = "\n".join(
                filter(
                    None,
                    [
                        item["section_title"],
                        item["title"],
                        item["title"],  # Title weighted 2x in BM25
                        item["body_text"],
                        item["notes_text"],
                        item["ocr_text"],
                    ],
                )
            )
            item["_searchable"] = full_searchable
            item["_norm"] = re.sub(r"\s+", "", full_searchable.lower())
            self.slides.append(item)
            self.id_to_idx[item["id"]] = idx
            self.deck_slide_map[(item["deck_name"], item["slide_no"])] = idx
            tokenized_corpus.append(tokenize_bilingual(full_searchable))

        if any(tokenized_corpus):
            self.bm25 = BM25Okapi(tokenized_corpus)

        if self.emb_path.exists():
            try:
                loaded = np.load(self.emb_path)
                vecs = loaded["embeddings"].astype(np.float32)
                if vecs.shape[0] == len(self.slides):
                    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
                    self.embeddings = vecs / norms
            except Exception:
                self.embeddings = None

    def _single_lexical_rank(self, sub_query: str, top_n: int = 25) -> list[tuple[int, float]]:
        """Return [(slide_idx, fused_lexical_score), ...] in <5ms."""
        if not self.slides or not self.bm25:
            return []

        q_tokens = tokenize_bilingual(sub_query)
        if not q_tokens:
            return []

        bm25_scores = self.bm25.get_scores(q_tokens)
        q_norm = re.sub(r"\s+", "", sub_query.lower())

        # Extract salient phrases (>=3 chars Chinese/English chunks) for exact substring verification
        phrases = [p for p in re.findall(r"[a-zA-Z0-9_\-]{3,}|[\u4e00-\u9fff]{3,10}", sub_query.lower())]

        scored: list[tuple[int, float]] = []
        for idx, base_score in enumerate(bm25_scores):
            if base_score <= 0.05 and not phrases:
                continue
            s = float(base_score)
            doc_norm = self.slides[idx]["_norm"]

            # Exact clause or technical phrase bonus (critical for True/False verbatim matching)
            if len(q_norm) >= 6 and q_norm in doc_norm:
                s *= 1.55
            elif phrases:
                hit_p = sum(1 for p in phrases if p in doc_norm)
                if hit_p:
                    s *= 1.0 + min(0.35, 0.10 * hit_p)

            # Demote pure table-of-contents / outline slides so detail slides rank higher
            title_clean = self.slides[idx]["title"].strip()
            if TOC_TITLE_RE.match(title_clean) and self.slides[idx]["chapter_order"] != 0:
                s *= 0.62

            # Review syllabus slide boost (1.25x)
            if self.slides[idx]["is_review"]:
                s *= 1.25

            if s > 0.1:
                scored.append((idx, s))

        # With two slides a term on just one slide has zero BM25 IDF.
        # Keep an exact text match usable even with a very small collection.
        if not scored and q_norm:
            return [(i, 1.0) for i, slide in enumerate(self.slides) if q_norm in slide["_norm"]][:top_n]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]

    async def _fetch_query_embeddings(self, texts: list[str]) -> np.ndarray | None:
        if self.embeddings is None or not self.embedding_api_cfg or not texts:
            return None
        try:
            async with httpx.AsyncClient(timeout=0.65, trust_env=False) as client:
                resp = await client.post(
                    f"{self.embedding_api_cfg['base_url'].rstrip('/')}/embeddings",
                    headers={
                        "Authorization": f"Bearer {self.embedding_api_cfg['api_key']}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.embedding_api_cfg.get("model", "qwen3.7-text-embedding-flash"),
                        "input": [t[:1500] for t in texts],
                    },
                )
                if resp.status_code == 200:
                    data = sorted(resp.json()["data"], key=lambda x: x["index"])
                    mat = np.array([d["embedding"] for d in data], dtype=np.float32)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
                    return mat / norms
        except Exception:
            return None
        return None

    async def _fetch_query_embedding(self, text: str) -> np.ndarray | None:
        mat = await self._fetch_query_embeddings([text])
        return mat[0] if mat is not None and len(mat) > 0 else None

    def get_sub_queries(self, query: str) -> list[tuple[str, str, float]]:
        stem, mcq_options = extract_mcq_parts(query)
        if len(mcq_options) >= 2:
            subs: list[tuple[str, str, float]] = []
            if stem:
                subs.append(("题干", stem, 1.15))
            for lbl, opt_txt in mcq_options:
                combined_opt = f"{stem[:24]} {opt_txt}" if len(opt_txt) < 8 and stem else opt_txt
                subs.append((f"选项{lbl}", combined_opt, 1.0))
            return subs
        return decompose_complex_query(query)

    def search_instant(
        self,
        query: str,
        top_k: int = 7,
        dense_vec: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Execute decomposed hybrid search + Slide N±1 context expansion."""
        t0 = time.perf_counter()
        if not self.slides:
            return {"hits": [], "keywords": [], "elapsed_ms": 0}

        sub_queries = self.get_sub_queries(query)

        rrf_scores: dict[int, float] = {}
        matched_tags: dict[int, list[str]] = {}
        k_rrf = 35.0

        # Ensure every MCQ option or essay sub-facet gets its top match represented!
        guaranteed_sub_picks: list[int] = []

        for label, sq, weight in sub_queries:
            ranked = self._single_lexical_rank(sq, top_n=20)
            option_terms: set[str] = set()
            if label.startswith("选项"):
                option_terms = {t for t in tokenize_bilingual(sq) if len(t) >= 2}
            contributions: dict[int, float] = {}
            for rank_pos, (s_idx, raw_sc) in enumerate(ranked):
                # Allow one strong, complete option match to compete with two
                # weaker matches. Shared section headings do not prove a pairing.
                cap = 40.0
                if len(option_terms) >= 2 and raw_sc > cap:
                    slide = self.slides[s_idx]
                    fields = ("title", "body_text", "notes_text", "ocr_text")
                    content = "\n".join(slide[field] or "" for field in fields).lower()
                    if all(term in content for term in option_terms):
                        cap *= 2
                contrib = weight * (1.0 / (k_rrf + rank_pos + 1)) + 0.0015 * min(raw_sc, cap)
                contributions[s_idx] = contrib
                rrf_scores[s_idx] = rrf_scores.get(s_idx, 0.0) + contrib
                tags = matched_tags.setdefault(s_idx, [])
                if label not in tags:
                    tags.append(label)
            if contributions and label.startswith(("选项", "维度", "分句")):
                guaranteed_sub_picks.append(max(contributions, key=contributions.__getitem__))

        # Fuse dense 1024-dim semantic similarity (supports 1D single vector or 2D multi-facet batch matrix!)
        if dense_vec is not None and self.embeddings is not None:
            mat = dense_vec[None, :] if dense_vec.ndim == 1 else dense_vec
            if mat.shape[1] == self.embeddings.shape[1]:
                sim_matrix = mat @ self.embeddings.T  # shape (Q, N)
                for q_i in range(sim_matrix.shape[0]):
                    sims = sim_matrix[q_i]
                    q_weight = 1.15 if q_i == 0 else 0.85
                    top_vec_indices = np.argsort(sims)[::-1][:18]
                    if q_i > 0 and len(top_vec_indices) > 0 and float(sims[int(top_vec_indices[0])]) >= 0.42:
                        guaranteed_sub_picks.append(int(top_vec_indices[0]))
                    for rank_pos, s_idx_np in enumerate(top_vec_indices):
                        s_idx = int(s_idx_np)
                        sim_val = float(sims[s_idx])
                        if sim_val < 0.35:
                            continue
                        boost = 1.25 if self.slides[s_idx]["is_review"] else 1.0
                        contrib = boost * (q_weight / (k_rrf + rank_pos + 1))
                        rrf_scores[s_idx] = rrf_scores.get(s_idx, 0.0) + contrib
                        tags = matched_tags.setdefault(s_idx, [])
                        if "语义关联" not in tags:
                            tags.append("语义关联")

        sorted_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)

        # Select top_k while avoiding redundant ±1 adjacent slides (already covered by prev_text/next_text)
        final_indices: list[int] = []
        deferred_adjacent: list[int] = []
        for idx in sorted_indices:
            if len(final_indices) >= top_k:
                break
            cand = self.slides[idx]
            if len(final_indices) >= 2 and any(
                self.slides[ex]["deck_name"] == cand["deck_name"]
                and abs(self.slides[ex]["slide_no"] - cand["slide_no"]) <= 1
                for ex in final_indices
            ):
                deferred_adjacent.append(idx)
                continue
            final_indices.append(idx)

        for g_idx in guaranteed_sub_picks:
            if g_idx not in final_indices and len(final_indices) < top_k + 3:
                cand = self.slides[g_idx]
                if not any(
                    self.slides[ex]["deck_name"] == cand["deck_name"]
                    and self.slides[ex]["slide_no"] == cand["slide_no"]
                    for ex in final_indices
                ):
                    final_indices.append(g_idx)

        for d_idx in deferred_adjacent:
            if len(final_indices) >= top_k:
                break
            if d_idx not in final_indices:
                final_indices.append(d_idx)

        hits: list[dict[str, Any]] = []
        for s_idx in final_indices:
            slide = self.slides[s_idx]
            deck = slide["deck_name"]
            sno = slide["slide_no"]
            prev_slide = self._neighbor_summary(deck, sno - 1)
            next_slide = self._neighbor_summary(deck, sno + 1)
            public_slide = {k: v for k, v in slide.items() if not k.startswith("_")}
            hits.append(
                {
                    "slide": public_slide,
                    "score": round(rrf_scores.get(s_idx, 0.0), 4),
                    "matched_queries": matched_tags.get(s_idx, []),
                    "prev_text": prev_slide,
                    "next_text": next_slide,
                }
            )

        # Extract highlight keywords for UI
        kw_candidates = [
            t
            for t in dict.fromkeys(tokenize_bilingual(query))
            if len(t) >= 2 and t not in {"下列", "关于", "说法", "正确", "错误", "属于", "不是", "哪些", "什么", "简述", "论述"}
        ][:14]

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "hits": hits,
            "keywords": kw_candidates,
            "elapsed_ms": elapsed_ms,
        }

    async def search_with_semantic_augment(self, query: str, top_k: int = 7) -> dict[str, Any]:
        vec = await self._fetch_query_embedding(query)
        return self.search_instant(query, top_k=top_k, dense_vec=vec)

    def _neighbor_summary(self, deck_name: str, slide_no: int) -> str:
        n_idx = self.deck_slide_map.get((deck_name, slide_no))
        if n_idx is None:
            return ""
        ns = self.slides[n_idx]
        parts = [f"[P.{slide_no} {ns['title']}]"]
        if ns["body_text"]:
            parts.append(ns["body_text"][:700])
        if ns["notes_text"]:
            parts.append(f"(备注: {ns['notes_text'][:260]})")
        if ns["ocr_text"]:
            parts.append(f"(图表: {ns['ocr_text'][:220]})")
        return " ".join(parts)

    @staticmethod
    def format_hits_for_llm(hits: list[dict[str, Any]]) -> list[str]:
        blocks: list[str] = []
        for idx, h in enumerate(hits, 1):
            s = h["slide"]
            chapter_tag = "课程复习" if s["is_review"] else f"第{s['chapter_order']}章"
            header = f"【片段 {idx}】出处：[{chapter_tag} P.{s['slide_no']}] （课件文件：{s['deck_name']} | 所属小节：{s['section_title'] or s['title']}）"
            lines = [header]
            if s["title"]:
                lines.append(f"本页标题：{s['title']}")
            if s["body_text"]:
                lines.append(f"本页正文：\n{s['body_text']}")
            if s["notes_text"]:
                lines.append(f"讲义备注：\n{s['notes_text']}")
            if s["ocr_text"]:
                lines.append(f"本页图表OCR与解析：\n{s['ocr_text']}")
            if h.get("prev_text"):
                lines.append(f"相邻上一页参考：{h['prev_text']}")
            if h.get("next_text"):
                lines.append(f"相邻下一页参考：{h['next_text']}")
            blocks.append("\n".join(lines))
        return blocks

    def list_chapters(self) -> list[dict[str, Any]]:
        chapters: dict[int, dict[str, Any]] = {}
        for s in self.slides:
            co = s["chapter_order"]
            if co not in chapters:
                label = "课程复习纲要" if s["is_review"] else s["deck_name"].replace(".pptx", "").split("(")[0].split(" - ")[0].strip()
                chapters[co] = {
                    "chapter_order": co,
                    "is_review": s["is_review"],
                    "deck_name": s["deck_name"],
                    "title": label,
                    "slide_count": 0,
                }
            chapters[co]["slide_count"] += 1
        # Put 课程复习 (99) first, then 0..8
        return sorted(chapters.values(), key=lambda c: (-1 if c["is_review"] else c["chapter_order"]))

    def get_chapter_slides(self, chapter_order: int) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in s.items() if not k.startswith("_")}
            for s in self.slides
            if s["chapter_order"] == chapter_order
        ]
