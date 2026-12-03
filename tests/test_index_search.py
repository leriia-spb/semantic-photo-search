"""Индекс, поиск, качество — на фейковом движке, без загрузки моделей."""

import numpy as np
import pytest

from photosearch import index_store
from photosearch.eval import zero_shot_accuracy
from photosearch.indexer import build_index
from photosearch.search import query_vector, rank, run_search

from conftest import Tensor, fake_preprocess, make_photo


def _photos(root):
    for name, gray in (("a.jpg", 40), ("b.png", 80), ("sub/c.jpg", 120)):
        make_photo(root / name, gray)
    return root


def test_build_index_and_reuse(tmp_path, settings, fake_engines):
    root = _photos(tmp_path / "photos")
    stats = build_index(root, engine="fake", settings=settings)
    assert (stats["total"], stats["embedded"], stats["reused"], stats["removed"]) == (3, 3, 0, 0)

    idx = index_store.load(settings.index_dir)
    assert idx.paths == ["a.jpg", "b.png", "sub/c.jpg"]
    assert idx.embeddings.shape == (3, 512)
    np.testing.assert_allclose(np.linalg.norm(idx.embeddings, axis=1), 1.0, atol=1e-6)
    assert idx.meta["root"] == str(root)

    stats = build_index(root, engine="fake", settings=settings)
    assert (stats["embedded"], stats["reused"]) == (0, 3)
    assert fake_engines.image_calls == 1  # движок для переиспользованных файлов не вызывался


def test_incremental_update(tmp_path, settings, fake_engines):
    root = _photos(tmp_path / "photos")
    build_index(root, engine="fake", settings=settings)

    make_photo(root / "b.png", 160)  # изменённый файл пересчитывается
    stats = build_index(root, engine="fake", settings=settings)
    assert (stats["embedded"], stats["reused"]) == (1, 2)
    assert index_store.load(settings.index_dir).embeddings[1, 4] == 1.0

    (root / "sub" / "c.jpg").unlink()
    stats = build_index(root, engine="fake", settings=settings)
    assert (stats["total"], stats["removed"]) == (2, 1)

    stats = build_index(root, engine="fake", rebuild=True, settings=settings)
    assert (stats["embedded"], stats["reused"]) == (2, 0)


def test_index_from_other_folder_is_not_reused(tmp_path, settings, fake_engines):
    first, second = _photos(tmp_path / "one"), _photos(tmp_path / "two")
    build_index(first, engine="fake", settings=settings)
    stats = build_index(second, engine="fake", settings=settings)
    assert stats["reused"] == 0 and index_store.load(settings.index_dir).meta["root"] == str(second)


def test_rank_orders_by_similarity():
    idx = index_store.Index(paths=["x", "y", "z"], files={},
                            embeddings=np.eye(3, dtype=np.float32), meta={})
    assert rank(idx, np.array([0.2, 0.9, 0.5]), 2) == [("y", 0.9), ("z", 0.5)]
    assert rank(idx, np.array([1.0, 0.0, 0.0]), 10) == [("x", 1.0), ("y", 0.0), ("z", 0.0)]  # k > размера индекса


def test_search_by_text_and_image(tmp_path, settings, fake_engines, monkeypatch, capsys):
    root = _photos(tmp_path / "photos")
    build_index(root, engine="fake", settings=settings)

    hits = run_search(query="whatever", k=2, settings=settings)
    assert len(hits) == 2 and all(p.is_relative_to(root) for p, _ in hits)
    assert hits[0][1] >= hits[1][1]
    assert "мс" in capsys.readouterr().out

    results = run_search(image=root / "b.png", k=1, settings=settings)
    assert results[0][0] == root / "b.png" and results[0][1] == pytest.approx(1.0)

    out = tmp_path / "report.html"
    run_search(image=root / "b.png", k=3, html=out, settings=settings)
    assert "data:image/jpeg;base64," in out.read_text(encoding="utf-8")


def test_query_vector_requires_input(settings, fake_engines):
    with pytest.raises(ValueError):
        query_vector(None, None, fake_engines, settings)


def test_zero_shot_accuracy(tmp_path, settings, fake_engines, monkeypatch):
    from photosearch import engines

    monkeypatch.setattr(engines, "tokenize", lambda texts, settings=None: np.eye(len(texts), 77, dtype=np.int64))
    for name, gray in (("cat_000.jpg", 0), ("cat_001.jpg", 0), ("sea_000.jpg", 40), ("sea_001.jpg", 0)):
        make_photo(tmp_path / name, gray)
    res = zero_shot_accuracy(tmp_path, engine="fake", batch_size=2, settings=settings)
    assert res["accuracy"] == 0.75 and res["n"] == 4
    assert res["per_class"]["cat"] == {"accuracy": 1.0, "n": 2}
    assert res["per_class"]["sea"] == {"accuracy": 0.5, "n": 2}


def test_preprocess_stub_returns_chw():
    from PIL import Image

    px = fake_preprocess(Image.new("RGB", (4, 2), (255, 0, 0)))
    assert isinstance(px, Tensor) and px.numpy().shape == (3, 2, 4)
