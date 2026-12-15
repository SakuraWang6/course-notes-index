"""High-precision multi-engine OCR & diagram understanding pipeline for PPTX slides.

Combines:
1. LibreOffice (`soffice`) headless vector conversion for Windows `.emf` / `.wmf` metafiles.
2. RapidOCR (PaddleOCR PP-OCRv4/v5 ONNX) — high recall on dense Chinese, small fonts, and complex backgrounds.
3. macOS Apple Vision (`apple_vision_ocr` native binary) — high precision on mixed Chinese/English technical terms & code.
4. Optional VLM diagram semantic extraction (`qwen4-max` / `qwen-vl-ocr` from 千问AI平台) for architecture & protocol flowcharts.
"""

from __future__ import annotations

import base64
import mimetypes
import subprocess
from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from scripts.office_conversion import convert

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APPLE_VISION_BIN = PROJECT_ROOT / "scripts" / "apple_vision_ocr"


class SlideOCREngine:
    def __init__(self, vlm_config: dict[str, Any] | None = None) -> None:
        self.rapid = RapidOCR()
        self.has_apple_vision = APPLE_VISION_BIN.exists()
        self.vlm_config = vlm_config  # {"base_url": ..., "api_key": ..., "model": "qwen4-max"}

    def ensure_raster_image(self, img_path: Path, work_dir: Path) -> Path | None:
        """Convert .emf/.wmf or unsupported formats to PNG for OCR & VLM."""
        ext = img_path.suffix.lower()
        if ext in {".png", ".jpg", ".jpeg", ".webp"}:
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
                    # Skip tiny decorative icons/bullets (< 64px)
                    if w < 64 and h < 64:
                        return None
                return img_path
            except Exception:
                pass

        if ext in {".emf", ".wmf"}:
            work_dir.mkdir(parents=True, exist_ok=True)
            out_png = work_dir / f"{img_path.stem}.png"
            if out_png.exists():
                return out_png
            return convert(img_path, out_png, timeout=20)
        return None

    def run_rapid_ocr(self, raster_path: Path) -> list[str]:
        try:
            result, _ = self.rapid(str(raster_path))
            if not result:
                return []
            # Sort by top-to-bottom, left-to-right bounding box
            sorted_items = sorted(result, key=lambda item: (round(item[0][0][1] / 14) * 14, item[0][0][0]))
            lines = [str(item[1]).strip() for item in sorted_items if item[1] and float(item[2]) >= 0.45]
            return [ln for ln in lines if ln]
        except Exception:
            return []

    def run_apple_vision_ocr(self, raster_path: Path) -> list[str]:
        if not self.has_apple_vision:
            return []
        try:
            proc = subprocess.run(
                [str(APPLE_VISION_BIN), str(raster_path)],
                capture_output=True,
                text=True,
                timeout=12,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        except Exception:
            pass
        return []

    @staticmethod
    def fuse_ocr_lines(rapid_lines: list[str], vision_lines: list[str]) -> str:
        """Primary layout from RapidOCR (strongest Chinese detection), enriched with unique technical tokens from Apple Vision."""
        if not rapid_lines and not vision_lines:
            return ""
        if not rapid_lines:
            return "\n".join(vision_lines)
        if not vision_lines:
            return "\n".join(rapid_lines)

        rapid_joined = "\n".join(rapid_lines)
        rapid_norm = rapid_joined.lower().replace(" ", "")
        extras: list[str] = []
        for vline in vision_lines:
            vnorm = vline.lower().replace(" ", "")
            if len(vnorm) >= 3 and vnorm not in rapid_norm:
                extras.append(vline)
        if extras:
            return rapid_joined + "\n" + " | ".join(extras[:12])
        return rapid_joined

    def run_vlm_diagram_parse(self, raster_path: Path, slide_title: str = "") -> str:
        """Use VLM (e.g. qwen4-max) at index time to capture flowchart arrows, topology & table structure."""
        if not self.vlm_config:
            return ""
        try:
            mime = mimetypes.guess_type(str(raster_path))[0] or "image/png"
            b64 = base64.b64encode(raster_path.read_bytes()).decode("ascii")
            prompt = (
                f"这是课件图片（所在页标题：{slide_title or '无'}）。"
                "请准确提取图中全部关键文字、表格项，并用简明要点概括架构图/流程图中的箭头指向、步骤顺序或内存布局关系。"
                "若仅为装饰背景图无实质知识，只回复“装饰图”。禁止编造图中不存在的内容，限220字以内。"
            )
            payload = {
                "model": self.vlm_config.get("model", "qwen4-max"),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
                "max_tokens": 360,
                "temperature": 0.0,
                "enable_thinking": False,
            }
            with httpx.Client(timeout=18.0, trust_env=False) as client:
                resp = client.post(
                    f"{self.vlm_config['base_url'].rstrip('/')}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.vlm_config['api_key']}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if resp.status_code == 200:
                    txt = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                    if txt and "装饰图" not in txt[:10]:
                        return txt
        except Exception:
            pass
        return ""

    def process_slide_images(
        self,
        image_paths: list[Path],
        work_dir: Path,
        slide_title: str = "",
        use_vlm: bool = True,
    ) -> str:
        segments: list[str] = []
        for img_p in image_paths:
            raster = self.ensure_raster_image(img_p, work_dir)
            if not raster:
                continue
            rapid_lines = self.run_rapid_ocr(raster)
            vision_lines = self.run_apple_vision_ocr(raster)
            fused_ocr = self.fuse_ocr_lines(rapid_lines, vision_lines)

            vlm_desc = ""
            # Only invoke VLM on substantial diagrams/screenshots (>= 180x120 px)
            if use_vlm and self.vlm_config:
                try:
                    with Image.open(raster) as im:
                        if im.size[0] >= 180 and im.size[1] >= 120:
                            vlm_desc = self.run_vlm_diagram_parse(raster, slide_title)
                except Exception:
                    pass

            parts = []
            if fused_ocr:
                parts.append(f"[图中文字] {fused_ocr}")
            if vlm_desc:
                parts.append(f"[图表解析] {vlm_desc}")
            if parts:
                segments.append("\n".join(parts))
        return "\n".join(segments)
