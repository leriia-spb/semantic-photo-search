"""Синтетическая фототека: 8 классов по N картинок, нарисованных PIL. CLIP их различает,
поэтому на них можно мерить качество int8 без личных фото."""

from __future__ import annotations

import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SIZE = 448


def _lerp(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def _gradient(draw, w, h, top, bottom):
    for y in range(h):
        draw.line([(0, y), (w, y)], fill=_lerp(top, bottom, y / max(h - 1, 1)))


def sunset(draw, rng, w, h):
    _gradient(draw, w, h, (30, 30, 70), (255, 140, 40))
    r = rng.randint(45, 70)
    cx = rng.randint(90, w - 90)
    cy = rng.randint(int(h * 0.42), int(h * 0.55))
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 232, 120))
    draw.rectangle([0, cy, w, h], fill=(70, 60, 100))
    for _ in range(10):
        y = rng.randint(cy + 8, h - 6)
        draw.line([(cx - rng.randint(5, 60), y), (cx + rng.randint(5, 60), y)], fill=(255, 215, 140))


def forest(draw, rng, w, h):
    _gradient(draw, w, h, (205, 228, 242), (232, 240, 222))
    for _ in range(rng.randint(10, 16)):
        x = rng.randint(0, w)
        s = rng.randint(60, 130)
        base = rng.randint(int(h * 0.8), h - 5)
        green = (rng.randint(20, 55), rng.randint(85, 135), rng.randint(40, 75))
        for i in range(3):
            k = 1.0 - 0.28 * i
            ww = s * k / 2
            y0 = base - int(s * 0.36 * i)
            draw.polygon([(x - ww, y0), (x + ww, y0), (x, y0 - int(s * k))], fill=green)
        draw.rectangle([x - 4, base - 8, x + 4, base + 18], fill=(95, 65, 42))


def sea(draw, rng, w, h):
    _gradient(draw, w, h, (125, 192, 236), (18, 76, 138))
    for _ in range(30):
        y = rng.randint(int(h * 0.45), h - 4)
        x = rng.randint(0, max(1, w - 90))
        draw.line([(x, y), (x + rng.randint(30, 90), y)], fill=(240, 250, 255), width=2)


def city(draw, rng, w, h):
    _gradient(draw, w, h, (250, 200, 130), (85, 85, 125))
    x = 0
    while x < w:
        bw = rng.randint(45, 95)
        bh = rng.randint(int(h * 0.25), int(h * 0.6))
        top = h - bh
        shade = rng.randint(55, 105)
        draw.rectangle([x, top, x + bw, h], fill=(shade, shade, shade + 18))
        for wy in range(top + 12, h - 10, 16):
            for wx in range(x + 7, x + bw - 8, 13):
                if rng.random() < 0.55:
                    draw.rectangle([wx, wy, wx + 6, wy + 8], fill=(255, 228, 150))
        x += bw + rng.randint(4, 16)


def cat(draw, rng, w, h):
    _gradient(draw, w, h, (246, 236, 216), (226, 206, 182))
    mx, my = w // 2, int(h * 0.40)
    draw.rectangle([mx - 150, my - 115, mx + 150, my + 115], fill=(172, 212, 242), outline=(122, 92, 62), width=9)
    draw.line([(mx, my - 115), (mx, my + 115)], fill=(122, 92, 62), width=6)
    draw.line([(mx - 150, my), (mx + 150, my)], fill=(122, 92, 62), width=6)
    draw.rectangle([0, my + 115, w, h], fill=(165, 124, 92))
    body = (42, 36, 36)
    cx = mx + rng.randint(-55, 55)
    base = my + 115
    draw.ellipse([cx - 58, base - 72, cx + 58, base], fill=body)
    draw.ellipse([cx + 12, base - 112, cx + 76, base - 54], fill=body)
    draw.polygon([(cx + 18, base - 106), (cx + 30, base - 138), (cx + 44, base - 102)], fill=body)
    draw.polygon([(cx + 48, base - 104), (cx + 62, base - 134), (cx + 74, base - 98)], fill=body)
    draw.arc([cx - 95, base - 60, cx - 45, base - 5], 20, 160, fill=body, width=10)


def flower(draw, rng, w, h):
    _gradient(draw, w, h, (204, 240, 204), (182, 230, 172))
    cx, cy = rng.randint(150, w - 150), rng.randint(150, h - 150)
    petal = rng.choice([(238, 84, 84), (238, 160, 62), (202, 82, 182), (248, 218, 92)])
    for ang in range(0, 360, 45):
        a = math.radians(ang + rng.randint(-7, 7))
        pr = rng.randint(30, 45)
        px, py = cx + math.cos(a) * 62, cy + math.sin(a) * 62
        draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=petal)
    draw.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=(250, 202, 62))


def night(draw, rng, w, h):
    _gradient(draw, w, h, (8, 10, 30), (24, 34, 78))
    for _ in range(150):
        x, y = rng.randint(0, w - 2), rng.randint(0, h - 2)
        rr = rng.choice([1, 1, 1, 2])
        b = rng.randint(180, 255)
        draw.ellipse([x, y, x + rr, y + rr], fill=(b, b, min(255, b + 12)))
    r = rng.randint(30, 45)
    mx, my = rng.randint(80, w - 80), rng.randint(80, h // 2)
    draw.ellipse([mx - r, my - r, mx + r, my + r], fill=(240, 240, 218))


def food(draw, rng, w, h):
    _gradient(draw, w, h, (250, 245, 235), (234, 224, 208))
    cx, cy = w // 2, h // 2
    draw.ellipse([cx - 165, cy - 75, cx + 165, cy + 145], fill=(252, 252, 252), outline=(205, 205, 205), width=4)
    for _ in range(8):
        rr = rng.randint(24, 44)
        a = rng.uniform(0, 2 * math.pi)
        d = rng.randint(0, 62)
        ex, ey = cx + math.cos(a) * d, cy + 32 + math.sin(a) * d * 0.5
        col = rng.choice([(210, 62, 52), (230, 162, 62), (132, 160, 72), (190, 120, 90)])
        draw.ellipse([ex - rr, ey - rr, ex + rr, ey + rr], fill=col)


CLASSES = {
    "sunset": sunset, "forest": forest, "sea": sea, "city": city,
    "cat": cat, "flower": flower, "night": night, "food": food,
}

# Для openai-весов CLIP английские промпты стабильнее русских.
PROMPTS = {
    "sunset": "a photo of a sunset over the sea",
    "forest": "a photo of a green forest with fir trees",
    "sea": "a photo of the sea with waves",
    "city": "a photo of a city with buildings",
    "cat": "a photo of a cat sitting on a windowsill",
    "flower": "a photo of a flower",
    "night": "a photo of the night sky with stars",
    "food": "a photo of food on a plate",
}


def generate(out_dir: Path | str = "demo_photos", per_class: int = 24, size: int = SIZE) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for cls, draw_class in CLASSES.items():
        for i in range(per_class):
            rng = random.Random(f"{cls}-{i}")
            img = Image.new("RGB", (size, size))
            draw_class(ImageDraw.Draw(img), rng, size, size)
            img.filter(ImageFilter.GaussianBlur(0.4)).save(out / f"{cls}_{i:03d}.jpg", quality=90)
    print(f"Демо-фототека: {len(CLASSES) * per_class} картинок -> {out}")
    return out
