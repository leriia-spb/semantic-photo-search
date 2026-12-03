"""Построение индекса по папке: батчево, инкрементально по mtime + size."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from . import data, engines, index_store
from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)


def _fingerprint(p: Path) -> list[int]:
    st = p.stat()
    return [st.st_mtime_ns, st.st_size]


def build_index(folder: Path | str, engine: str = "torch", batch_size: int | None = None,
                rebuild: bool = False, limit: int = 0,
                settings: Settings | None = None) -> dict:
    s = settings or default_settings
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(f"Папка не найдена: {folder}")

    files = data.iter_image_files(folder, s.image_exts)[:limit or None]
    stats = {"total": len(files), "embedded": 0, "reused": 0, "removed": 0, "seconds": 0.0, "imgs_per_sec": 0.0}
    if not files:
        log.warning("В %s не нашлось картинок", folder)
        return stats

    rel = [p.relative_to(folder).as_posix() for p in files]
    old_by_path: dict[str, int] = {}
    old_emb: np.ndarray | None = None
    old_state: dict[str, list[int]] = {}
    if not rebuild and index_store.exists(s.index_dir):
        idx = index_store.load(s.index_dir)
        if not idx.meta.get("root") or Path(idx.meta["root"]) == folder:
            old_emb, old_state = idx.embeddings, idx.files
            old_by_path = {p: i for i, p in enumerate(idx.paths)}

    need = {r for r, p in zip(rel, files)
            if r not in old_by_path or old_state.get(r) != _fingerprint(p)}
    stats["removed"] = sum(p not in set(rel) for p in old_by_path)

    t0 = time.perf_counter()
    new_embs: dict[str, np.ndarray] = {}
    if need:
        eng = engines.make_engine(engine, s)
        preprocess = engines.build_preprocess(s.image_size)
        bs = batch_size or s.batch_size
        todo = [p for p, r in zip(files, rel) if r in need]
        log.info("Эмбеддинги: %d файлов, движок %s, batch %d", len(todo), eng.name, bs)
        done = 0
        for px, paths in data.ImageBatcher(todo, preprocess, bs, s.loader_workers):
            feats = engines.l2_normalize(eng.encode_images(px))
            for path, row in zip(paths, feats):
                new_embs[path.relative_to(folder).as_posix()] = row.astype(np.float32)
            done += len(paths)
            log.info("  %d / %d", done, len(todo))
    stats["seconds"] = round(time.perf_counter() - t0, 2)
    stats["embedded"] = len(need)
    stats["reused"] = len(rel) - len(need)
    if need:
        stats["imgs_per_sec"] = round(len(need) / (stats["seconds"] or 1e-9), 1)

    rows = []
    new_state: dict[str, list[int]] = {}
    for p, r in zip(files, rel):
        rows.append(new_embs[r] if r in new_embs else old_emb[old_by_path[r]])
        new_state[r] = _fingerprint(p)
    embeddings = np.stack(rows).astype(np.float32)

    meta = {"model": s.tag, "engine": engine, "dim": embeddings.shape[1], "count": len(rel),
            "root": str(folder), "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    index_store.save(s.index_dir, rel, embeddings, new_state, meta)
    log.info("Индекс: %d файлов (новых %d, переиспользовано %d, удалено %d) за %.1f s",
             stats["total"], stats["embedded"], stats["reused"], stats["removed"], stats["seconds"])
    return stats
