"""Индекс: embeddings.npz (float32 [N, 512], L2-нормированные) и index.json
(пути в том же порядке, mtime/size для инкрементальности, метаданные)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Index:
    paths: list[str]
    embeddings: np.ndarray
    files: dict[str, list[int]]
    meta: dict = field(default_factory=dict)


def exists(index_dir: Path) -> bool:
    return (index_dir / "index.json").exists() and (index_dir / "embeddings.npz").exists()


def save(index_dir: Path, paths: list[str], embeddings: np.ndarray,
         files_state: dict[str, list[int]], meta: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(index_dir / "embeddings.npz", embeddings=embeddings.astype(np.float32))
    payload = {"meta": meta, "paths": paths, "files": files_state}
    (index_dir / "index.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load(index_dir: Path) -> Index:
    if not exists(index_dir):
        raise FileNotFoundError(f"Индекс не найден в {index_dir}. Запустите `photosearch index <папка>`.")
    payload = json.loads((index_dir / "index.json").read_text(encoding="utf-8"))
    with np.load(index_dir / "embeddings.npz") as z:
        embeddings = z["embeddings"]
    n_paths, n_rows = len(payload["paths"]), embeddings.shape[0]
    if n_paths != n_rows:
        raise ValueError(f"Индекс рассинхронизирован: {n_paths} путей, {n_rows} эмбеддингов")
    return Index(paths=payload["paths"], embeddings=embeddings,
                 files=payload.get("files", {}), meta=payload.get("meta", {}))
