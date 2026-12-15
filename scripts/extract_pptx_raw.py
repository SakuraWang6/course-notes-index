"""Extract lecture slides to JSON and save low-text diagrams for offline OCR."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER
from pptx.oxml.ns import qn
from pptx.presentation import Presentation as Deck
from pptx.shapes.base import BaseShape
from pptx.slide import Slide
from pptx.table import Table


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".emf", ".wmf")
MEDIA_EXTENSIONS = (".mp4", ".mkv", ".avi", ".mov", ".wav", ".mp3")
FOOTER_TYPES = {
    PP_PLACEHOLDER.DATE,
    PP_PLACEHOLDER.FOOTER,
    PP_PLACEHOLDER.HEADER,
    PP_PLACEHOLDER.SLIDE_NUMBER,
}
FOOTER = re.compile(
    r"(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2})+"
)
HEADING = re.compile(
    r"^(?:第\s*[\d零〇一二三四五六七八九十]+\s*[章节]|\d+(?:[.．]\d+)+|[一二三四五六七八九十]+、)"
)
GENERIC_TITLE = re.compile(r"(?:本章)?内容(?:介绍|安排)?|目录|提纲|概述|示例|举例|小结|总结|续|续上页")


def _presentation(archive: ZipFile) -> Deck:
    """Keep relationships intact without loading every binary into python-pptx."""
    # Presentation eagerly reads every ZIP entry. Supply XML and empty image parts
    # so we can retrieve only the requested diagrams from the original archive.
    with BytesIO() as buffer:
        with ZipFile(buffer, "w") as package:
            for name in archive.namelist():
                lower = name.lower()
                if lower.endswith(MEDIA_EXTENSIONS):
                    continue
                if lower.endswith((".xml", ".rels")):
                    package.writestr(name, archive.read(name))
                elif lower.endswith(IMAGE_EXTENSIONS):
                    package.writestr(name, b"")
        buffer.seek(0)
        return Presentation(buffer)


def _ordered_shapes(shapes: Iterable[BaseShape]) -> Iterator[BaseShape]:
    """Preserve XML order on ties and sort group children in local coordinates."""

    def position(shape: BaseShape) -> tuple[float, float]:
        top, left = shape.top, shape.left
        return top if top is not None else float("inf"), left if left is not None else float("inf")

    for shape in sorted(shapes, key=position):
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _ordered_shapes(shape.shapes)
        else:
            yield shape


def _markdown_table(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = [cell.text.strip().replace("|", r"\|") for cell in row.cells]
        rows.append("| " + " | ".join("<br>".join(text.splitlines()) for text in cells) + " |")
    rows.insert(1, "| " + " | ".join(["---"] * len(table.columns)) + " |")
    return "\n".join(rows)


def _slide_text(slide: Slide, height: int | None) -> tuple[str, str, str]:
    title_shape = slide.shapes.title
    # Converted decks sometimes assign a nonzero index to the title placeholder.
    if title_shape is None or not title_shape.text.strip():
        title_shape = next((
            shape for shape in slide.placeholders
            if shape.placeholder_format.type in {PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE}
            and shape.has_text_frame and shape.text.strip()
        ), None)
    title = title_shape.text.strip() if title_shape is not None else ""
    body = []
    for shape in _ordered_shapes(slide.shapes):
        if title_shape is not None and shape.element is title_shape.element:
            continue
        if shape.is_placeholder and shape.placeholder_format.type in FOOTER_TYPES:
            continue
        if shape.has_table:
            body.append(_markdown_table(shape.table))
            continue
        if not shape.has_text_frame:
            continue

        # Converted decks can contain plain text boxes duplicating the footer.
        top = shape.top
        for paragraph in shape.text_frame.paragraphs:
            text = paragraph.text.strip()
            if not text or FOOTER.fullmatch(re.sub(r"\s+", "", text)):
                continue
            if height and top is not None and top > height * 0.9 and text.isdecimal():
                continue
            # Some slides use a short text box in place of a title placeholder.
            if not title and not body and not shape.is_placeholder and len(text) < 65:
                if HEADING.match(text) or (height and top is not None and top < height * 0.18):
                    title = text
                    continue
            indent = "  " * paragraph.level
            body.extend(indent + line for line in text.splitlines())

    notes = slide.notes_slide.notes_text_frame if slide.has_notes_slide else None
    return title, "\n".join(body), notes.text.strip() if notes is not None else ""


def _images(archive: ZipFile, slide: Slide, prefix: Path, text: str) -> tuple[bool, list[str]]:
    # Count content rather than table delimiters, line breaks or indentation.
    cleaned = re.sub(r"\s+|\||<br>|\-{3,}", "", text)
    if len(FOOTER.sub("", cleaned)) >= 45:
        return False, []
    blips = slide.element.xpath(".//p:spTree//a:blip")
    paths = []
    seen = set()
    for blip in blips:
        rid = blip.get(qn("r:embed"))
        rel = slide.part.rels.get(rid)
        if rel is None or rel.is_external:
            continue
        name = rel.target_part.partname.membername
        ext = Path(name).suffix.lower()
        if ext not in IMAGE_EXTENSIONS or name in seen:
            continue
        seen.add(name)
        path = prefix.with_name(f"{prefix.name}_{len(paths) + 1}{ext}")
        path.write_bytes(archive.read(name))
        paths.append(str(path))
    return bool(blips), paths


def _chapter_order(deck: Path) -> int:
    if "复习" in deck.stem:
        return 99
    match = re.search(r"第\s*([0-8])\s*章", deck.stem)
    return int(match.group(1)) if match else 98  # Unnumbered decks follow the chapters.


def _section_heading(slide: Slide, title: str, first: bool) -> str:
    """Recognize outline headings and normalize numbered continuation titles."""
    heading = re.sub(r"\s*[（(](?:续|\d+)[）)]$", "", title).strip()
    if not heading or GENERIC_TITLE.fullmatch(heading):
        return ""
    if first or HEADING.match(heading) or slide.slide_layout.element.get("type") in {"secHead", "title"}:
        return heading
    return ""


def extract_all_pptx(pptx_dir: Path, image_out_dir: Path) -> list[dict]:
    """Read decks in chapter order and return one record per slide, before OCR."""
    image_out_dir.mkdir(parents=True, exist_ok=True)
    decks = [
        p for p in pptx_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".pptx" and not p.name.startswith("~$")
    ]
    records = []
    for deck in sorted(decks, key=lambda p: (_chapter_order(p), p.name)):
        chapter_order = _chapter_order(deck)
        section = deck.stem
        with ZipFile(deck) as archive:
            presentation = _presentation(archive)
            for number, slide in enumerate(presentation.slides, 1):
                title, body, notes = _slide_text(slide, presentation.slide_height)
                section = _section_heading(slide, title, number == 1) or section
                prefix = image_out_dir / f"{deck.stem}_s{number}"
                low_text, paths = _images(archive, slide, prefix, title + body)
                records.append({
                    "id": len(records) + 1,
                    "deck_name": deck.stem,
                    "chapter_order": chapter_order,
                    "is_review": "复习" in deck.name,
                    "slide_no": number,
                    "section_title": section,
                    "title": title,
                    "body_text": body,
                    "notes_text": notes,
                    "ocr_text": "",
                    "has_low_text_image": low_text,
                    "image_paths": paths,
                })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pptx_dir", type=Path)
    parser.add_argument("image_out_dir", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="JSON file (default stdout)")
    args = parser.parse_args()
    records = extract_all_pptx(args.pptx_dir, args.image_out_dir)
    payload = json.dumps(records, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
