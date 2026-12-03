"""Поиск по индексу. Индекс и запрос L2-нормированы, так что косинус — это скалярное произведение."""

from __future__ import annotations

import base64
import html
import io
import logging
import time
from pathlib import Path

import numpy as np

from . import data, engines, index_store
from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)


def rank(idx: index_store.Index, qvec: np.ndarray, k: int) -> list[tuple[str, float]]:
    """Отсортированный топ-K: (относительный путь, косинусная близость)."""
    sims = idx.embeddings @ qvec
    k = max(1, min(k, len(sims)))
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    return [(idx.paths[i], float(sims[i])) for i in top]


def query_vector(query: str | None, image: Path | str | None, eng, s: Settings) -> np.ndarray:
    if query is not None:
        return engines.l2_normalize(eng.encode_text(engines.tokenize([query], s)))[0]
    if image is not None:
        px = data.load_image(Path(image).expanduser(), engines.build_preprocess(s.image_size))
        return engines.l2_normalize(eng.encode_images(px[None]))[0]
    raise ValueError("Нужен текстовый запрос или --image")


def run_search(query: str | None = None, image: Path | str | None = None, k: int = 5,
               engine: str = "onnx-int8", html: Path | str | None = None,
               settings: Settings | None = None) -> list[tuple[Path, float]]:
    s = settings or default_settings
    idx = index_store.load(s.index_dir)
    if len(idx.paths) == 0:
        raise ValueError("Индекс пуст")

    eng = engines.make_engine(engine, s)
    eng.encode_text(engines.tokenize(["warmup"], s))  # загрузка сессий и токенизатора — не часть latency

    t0 = time.perf_counter()
    qvec = query_vector(query, image, eng, s)
    hits = rank(idx, qvec, k)
    took_ms = (time.perf_counter() - t0) * 1000

    root = Path(idx.meta.get("root", "."))
    results = [(root / path, score) for path, score in hits]
    what = f"запрос {query!r}" if query is not None else f"картинка {image}"
    print(f"\n{what} · движок {eng.name} · {len(idx.paths)} фото · {took_ms:.0f} мс\n")
    for i, (path, score) in enumerate(results, 1):
        print(f"{i:>3}  {score:+.4f}  {path}")

    if html is not None:
        render_html(results, Path(html), title=query or f"поиск по {image}", engine=eng.name, took_ms=took_ms)
    return results


def render_html(results: list[tuple[Path, float]], out_path: Path,
                title: str, engine: str, took_ms: float) -> None:
    """Одностраничный отчёт с base64-превью."""
    from PIL import Image

    cards = []
    for rank_, (path, score) in enumerate(results, 1):
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                img.thumbnail((320, 320))
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=82)
            thumb = f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}" alt="">'
        except Exception as exc:
            log.warning("Не удалось создать превью для %s: %s", path, exc)
            thumb = '<div class="miss">нет превью</div>'
        caption = f"#{rank_} · {score:.4f} · {html.escape(path.name)}"
        cards.append(f"<figure>{thumb}<figcaption>{caption}</figcaption></figure>")

    doc = f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><title>photosearch — {html.escape(title)}</title>
<style>
 body {{ font-family: system-ui, sans-serif; margin: 32px auto; max-width: 1080px; color: #222; }}
 h1 {{ font-size: 18px; font-weight: 500; }} h1 span {{ color: #777; }}
 .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 16px; }}
 figure {{ margin: 0; }} img {{ width: 100%; height: 200px; object-fit: cover; border-radius: 8px; }}
 figcaption {{ font-size: 12px; color: #555; padding-top: 4px; }}
 .miss {{ height: 200px; background: #eee; border-radius: 8px; display: flex;
          align-items: center; justify-content: center; color: #999; }}
</style>
<h1>{html.escape(title)} <span>· {engine} · {took_ms:.0f} мс</span></h1>
<div class="grid">{''.join(cards)}</div>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")
    print(f"\nHTML-отчёт: {out_path}")
