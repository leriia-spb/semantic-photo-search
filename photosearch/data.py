"""Обход папки с фото, декодирование в потоках и батчинг."""

from __future__ import annotations

import itertools
import logging
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
from PIL import Image, ImageOps

try:  # HEIC/HEIF с iPhone — опциональная зависимость
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

log = logging.getLogger(__name__)


def iter_image_files(root: Path, exts: Iterable[str]) -> list[Path]:
    """Картинки в root (рекурсивно) в детерминированном порядке, без скрытых каталогов."""
    exts = {e.lower() for e in exts}
    root = Path(root)
    files = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).parts
        if p.is_file() and p.suffix.lower() in exts and not any(part.startswith(".") for part in rel):
            files.append(p)
    return files


def load_image(path: Path, preprocess: Callable) -> np.ndarray:
    """Картинка -> RGB с учётом EXIF-ориентации -> CHW float32."""
    with Image.open(path) as img:
        return preprocess(ImageOps.exif_transpose(img).convert("RGB")).numpy()


class ImageBatcher:
    """Читает картинки в пуле потоков (PIL при декодировании отпускает GIL) и выдаёт батчи [B,3,H,W]
    с путями. Битые файлы пропускаются."""

    def __init__(self, paths: Iterable[Path], preprocess: Callable, batch_size: int = 32,
                 workers: int = 8, prefetch_factor: int = 2):
        self.paths = list(paths)
        self.preprocess = preprocess
        self.batch_size = max(1, batch_size)
        self.workers = max(1, workers)
        self.prefetch = self.workers * max(1, prefetch_factor)

    def __len__(self) -> int:
        return (len(self.paths) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[np.ndarray, list[Path]]]:
        batch_px: list[np.ndarray] = []
        batch_paths: list[Path] = []
        paths = iter(self.paths)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            pending: deque[tuple[Path, Future]] = deque()

            def fill() -> None:
                for p in itertools.islice(paths, self.prefetch - len(pending)):
                    pending.append((p, pool.submit(load_image, p, self.preprocess)))

            fill()
            while pending:
                path, fut = pending.popleft()
                fill()
                try:
                    px = fut.result()
                except Exception as exc:
                    log.warning("Не удалось прочитать %s: %s", path, exc)
                    continue
                batch_px.append(px)
                batch_paths.append(path)
                if len(batch_px) == self.batch_size:
                    yield np.stack(batch_px), batch_paths
                    batch_px, batch_paths = [], []
        if batch_px:
            yield np.stack(batch_px), batch_paths
