"""Render letter text into photo-like images (clean or degraded) so the real vision path can be exercised end to end."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]

# name -> kwargs for render_letter; used for the "degraded photo" benchmark items (blurry, rotated, low light)
DEGRADATIONS = {
    "blurry": {"blur": 6.0},
    "dark": {"brightness": 0.16},
    "rotated": {"rotate": 14.0},
    "cropped": {"crop_bottom": 0.62},
}


def _font(size: int):
    for p in FONT_CANDIDATES:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def _wrap(text: str, font, max_width: int) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        if not raw.strip():
            lines.append("")
            continue
        cur = ""
        for word in raw.split():
            trial = f"{cur} {word}".strip()
            if font.getlength(trial) <= max_width:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def render_letter(text: str, path: str | Path, *, width: int = 1100, font_size: int = 30, blur: float = 0.0,
                  rotate: float = 0.0, brightness: float = 1.0, crop_bottom: Optional[float] = None,
                  seed: int = 7) -> Path:
    font = _font(font_size)
    margin, leading = 70, int(font_size * 1.5)
    lines = _wrap(text.strip("\n"), font, width - 2 * margin)
    height = max(500, 2 * margin + leading * len(lines))
    img = Image.new("RGB", (width, height), (252, 250, 244))
    draw = ImageDraw.Draw(img)
    y = margin
    for line in lines:
        draw.text((margin, y), line, fill=(25, 25, 30), font=font)
        y += leading
    if crop_bottom:
        img = img.crop((0, 0, width, int(height * (1 - crop_bottom))))
    if rotate:
        img = img.rotate(rotate, expand=True, fillcolor=(70, 70, 70), resample=Image.BICUBIC)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    if brightness != 1.0:
        img = ImageEnhance.Contrast(ImageEnhance.Brightness(img).enhance(brightness)).enhance(0.8)
        rnd = random.Random(seed)
        px = img.load()
        for _ in range(img.width * img.height // 40):  # sensor noise in low light
            x, yy = rnd.randrange(img.width), rnd.randrange(img.height)
            r, g, b = px[x, yy]
            n = rnd.randint(-12, 12)
            px[x, yy] = (max(0, min(255, r + n)), max(0, min(255, g + n)), max(0, min(255, b + n)))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=88)
    return path
