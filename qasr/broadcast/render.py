"""Render a sentence into 1-bit screen pages for the ESP32 receivers.

Devanagari needs real text shaping (conjuncts, matras, reph), which no microcontroller
font library does. So the central device shapes with HarfBuzz (uharfbuzz), rasterises
with FreeType (freetype-py), wraps words to the screen width and sends finished pixels.
The receiver only copies bitmaps to its display: no fonts, no Unicode, tiny firmware.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

FONT_CANDIDATES = {
    "hi": ["C:/Windows/Fonts/Nirmala.ttc", "C:/Windows/Fonts/Nirmala.ttf", "C:/Windows/Fonts/mangal.ttf",
           "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
           "/usr/share/fonts/opentype/noto/NotoSansDevanagari-Regular.ttf",
           "/usr/share/fonts/noto/NotoSansDevanagari-Regular.ttf"],
    "en": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
           "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"],
}


def find_font(lang: str, override: str | None = None) -> str:
    for p in ([override] if override else []) + FONT_CANDIDATES.get(lang, FONT_CANDIDATES["en"]):
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(f"no font for {lang!r}; set broadcast.font_{lang} "
                            "(Linux: sudo apt install fonts-noto-core fonts-dejavu-core)")


class Shaper:
    def __init__(self, path: str, size: int):
        import freetype
        import uharfbuzz as hb

        self.size = size
        self.hb = hb
        blob = hb.Blob.from_file_path(path)
        self.hb_font = hb.Font(hb.Face(blob, 0))
        self.upem = self.hb_font.face.upem
        self.ft = freetype.Face(path, 0)
        self.ft.set_pixel_sizes(0, size)
        self.ascender = self.ft.size.ascender / 64.0
        self.line_h = int(round((self.ft.size.ascender - self.ft.size.descender) / 64.0)) + 1
        self._ft = freetype

    def shape(self, text: str):
        buf = self.hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        self.hb.shape(self.hb_font, buf, {})
        k = self.size / self.upem
        return [(i.codepoint, p.x_advance * k, p.x_offset * k, p.y_offset * k)
                for i, p in zip(buf.glyph_infos, buf.glyph_positions)]

    def width(self, text: str) -> float:
        return sum(g[1] for g in self.shape(text))

    def draw(self, canvas: np.ndarray, text: str, x0: float, baseline: float) -> None:
        x = x0
        for gid, adv, xo, yo in self.shape(text):
            self.ft.load_glyph(gid, self._ft.FT_LOAD_RENDER)
            g = self.ft.glyph
            bm = g.bitmap
            if bm.width and bm.rows:
                a = np.array(bm.buffer, dtype=np.uint8).reshape(bm.rows, bm.pitch)[:, :bm.width]
                gx = int(round(x + xo + g.bitmap_left))
                gy = int(round(baseline - yo - g.bitmap_top))
                y1, x1 = max(gy, 0), max(gx, 0)
                y2, x2 = min(gy + bm.rows, canvas.shape[0]), min(gx + bm.width, canvas.shape[1])
                if y2 > y1 and x2 > x1:
                    sub = a[y1 - gy:y2 - gy, x1 - gx:x2 - gx]
                    canvas[y1:y2, x1:x2] = np.maximum(canvas[y1:y2, x1:x2], sub)
            x += adv


@lru_cache(maxsize=4)
def _shaper(path: str, size: int) -> Shaper:
    return Shaper(path, size)


def wrap(sh: Shaper, text: str, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        cand = f"{cur} {word}".strip()
        if sh.width(cand) <= width or not cur:
            cur = cand
            while sh.width(cur) > width and len(cur) > 1:  # one very long word: hard-break it
                cut = len(cur) - 1
                while cut > 1 and sh.width(cur[:cut]) > width:
                    cut -= 1
                lines.append(cur[:cut])
                cur = cur[cut:]
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def render_pages(text: str, lang: str, width: int = 128, height: int = 64, size: int = 14,
                 font: str | None = None, threshold: int = 110) -> list[np.ndarray]:
    """Return a list of boolean [height, width] pages."""
    sh = _shaper(find_font(lang, font), size)
    lines = wrap(sh, " ".join(text.split()), width - 2) or [""]
    per_page = max(1, height // sh.line_h)
    pages = []
    for i in range(0, len(lines), per_page):
        canvas = np.zeros((height, width), dtype=np.uint8)
        for j, line in enumerate(lines[i:i + per_page]):
            sh.draw(canvas, line, 1, j * sh.line_h + sh.ascender)
        pages.append(canvas >= threshold)
    return pages


def pack_bits(page: np.ndarray) -> bytes:
    """Row-major, MSB first, rows padded to bytes (Adafruit_GFX drawBitmap layout)."""
    return np.packbits(page.astype(np.uint8), axis=1, bitorder="big").tobytes()


def save_preview(pages: list[np.ndarray], path: str | Path, scale: int = 4) -> None:
    from PIL import Image

    h, w = pages[0].shape
    img = Image.new("L", (w * scale, (h + 2) * scale * len(pages)), 40)
    for k, p in enumerate(pages):
        im = Image.fromarray((p * 255).astype(np.uint8)).resize((w * scale, h * scale), Image.NEAREST)
        img.paste(im, (0, k * (h + 2) * scale))
    img.save(path)
