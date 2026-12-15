"""Render PPTX decks to WebP slides and thumbnails through temporary PDF files."""

from __future__ import annotations

import concurrent.futures
import re
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import fitz  # PyMuPDF
from PIL import Image

if __package__:
    from .office_conversion import convert
else:
    from office_conversion import convert

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PPTX_DIR = PROJECT_ROOT / "courseware"
OUT_ROOT = PROJECT_ROOT / "data" / "slides_webp"

SKIP_MEDIA_EXTS = (".mp4", ".mkv", ".avi", ".mov", ".wav", ".mp3", ".wmv", ".flv")


def chapter_order_of(deck: Path) -> int:
    if "复习" in deck.stem:
        return 99
    m = re.search(r"第\s*([0-8])\s*章", deck.stem)
    return int(m.group(1)) if m else 98


def create_light_pptx(src_pptx: Path, dst_pptx: Path) -> None:
    with ZipFile(src_pptx, "r") as zin, ZipFile(dst_pptx, "w", compression=ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            low = item.filename.lower()
            if low.endswith(SKIP_MEDIA_EXTS):
                # Write 0-byte placeholder so package relationships stay valid without embedding media
                zout.writestr(item.filename, b"")
            elif low.startswith("ppt/slides/slide") and low.endswith(".xml"):
                # Unhide hidden slides (`show="0"`) so PDF page numbers match PPTX 1..N slide numbers 1:1
                raw_xml = zin.read(item.filename).replace(b' show="0"', b' show="1"')
                zout.writestr(item, raw_xml)
            else:
                zout.writestr(item, zin.read(item.filename))


def render_single_deck(deck_path: Path, out_root: Path) -> tuple[int, str, int, float]:
    t0 = time.perf_counter()
    ch_order = chapter_order_of(deck_path)
    ch_dir = out_root / f"ch{ch_order}"
    ch_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"ppt_render_{ch_order}_") as tmp_str:
        tmp_dir = Path(tmp_str)
        light_pptx = tmp_dir / f"deck_{ch_order}.pptx"
        create_light_pptx(deck_path, light_pptx)

        pdf_path = convert(light_pptx, light_pptx.with_suffix(".pdf"), timeout=180)

        doc = fitz.open(str(pdf_path))
        page_count = len(doc)
        for idx, page in enumerate(doc, 1):
            full_webp = ch_dir / f"s{idx}.webp"
            thumb_webp = ch_dir / f"thumb_{idx}.webp"

            rect = page.rect
            scale_full = 1600.0 / max(rect.width, 1.0)
            pix = page.get_pixmap(matrix=fitz.Matrix(scale_full, scale_full), alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            img.save(full_webp, "WEBP", quality=82, method=3)

            thumb_w = 360
            thumb_h = max(1, round(img.height * (thumb_w / img.width)))
            thumb = img.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            thumb.save(thumb_webp, "WEBP", quality=76, method=3)
        doc.close()

    dt = time.perf_counter() - t0
    return ch_order, deck_path.name, page_count, dt


def main() -> None:
    import sys
    only_ch = int(sys.argv[1]) if len(sys.argv) > 1 else None
    t_all = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    decks = sorted(
        [
            p for p in PPTX_DIR.iterdir()
            if p.is_file() and p.suffix.lower() == ".pptx" and not p.name.startswith("~$")
            and (only_ch is None or chapter_order_of(p) == only_ch)
        ],
        key=lambda p: (chapter_order_of(p), p.name),
    )
    print(f"Rendering {len(decks)} PPTX decks to WebP slides + thumbnails...")

    total_pages = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(render_single_deck, d, OUT_ROOT) for d in decks]
        for fut in concurrent.futures.as_completed(futs):
            ch_order, name, cnt, secs = fut.result()
            total_pages += cnt
            print(f"  [ch{ch_order:>2}] {name:<36} -> {cnt:>3} slides rendered in {secs:.1f}s")

    print(f"\nAll {total_pages} slides rendered in {time.perf_counter() - t_all:.1f}s -> {OUT_ROOT}")


if __name__ == "__main__":
    main()
