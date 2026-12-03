"""Утилиты без моделей: нормировка, обход папок, батчинг, хранилище индекса, parity, демо, загрузка."""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from photosearch import data, index_store
from photosearch.demo import generate
from photosearch.engines import l2_normalize
from photosearch.parity import ParityReport, compare
from photosearch.weights import _download

from conftest import FakeEngine, Tensor, fake_preprocess, make_photo


def test_l2_normalize():
    n = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert n.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), [1.0, 0.0], atol=1e-6)


def test_iter_image_files_skips_hidden_and_other_exts(tmp_path):
    for name in ("a.jpg", "sub/b.PNG", "note.txt", ".hidden/c.jpg", "sub/.git/d.jpg"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    files = data.iter_image_files(tmp_path, (".jpg", ".png"))
    assert [f.relative_to(tmp_path).as_posix() for f in files] == ["a.jpg", "sub/b.PNG"]


def test_batcher_skips_broken_files(tmp_path, caplog):
    make_photo(tmp_path / "a.jpg", 10)
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    make_photo(tmp_path / "c.jpg", 30)

    def preprocess(img):
        return Tensor(np.full((3, 4, 4), img.getpixel((0, 0))[0] / 255, dtype=np.float32))

    batcher = data.ImageBatcher(sorted(tmp_path.glob("*.jpg")), preprocess, batch_size=1, workers=1)
    assert len(batcher) == 3
    batches = list(batcher)
    assert [b[0].shape for b in batches] == [(1, 3, 4, 4)] * 2
    assert [b[1][0].name for b in batches] == ["a.jpg", "c.jpg"]
    assert "broken.jpg" in caplog.text


def test_batcher_tail_batch(tmp_path):
    paths = [tmp_path / f"{i}.jpg" for i in range(5)]
    for p in paths:
        make_photo(p, 0)
    batcher = data.ImageBatcher(paths, fake_preprocess, batch_size=2, workers=1)
    assert len(batcher) == 3 and [len(p) for _, p in batcher] == [2, 2, 1]


def test_index_roundtrip_and_mismatch(tmp_path):
    emb = np.eye(3, dtype=np.float32)
    index_store.save(tmp_path, ["a.jpg", "b.jpg", "c.jpg"], emb, {"a.jpg": [1, 2]}, {"model": "test"})
    assert index_store.exists(tmp_path)

    idx = index_store.load(tmp_path)
    assert idx.paths == ["a.jpg", "b.jpg", "c.jpg"]
    assert idx.embeddings.shape == (3, 3)
    assert idx.files == {"a.jpg": [1, 2]} and idx.meta == {"model": "test"}

    index_store.save(tmp_path, ["a.jpg"], emb, {}, {})
    with pytest.raises(ValueError, match="рассинхронизирован"):
        index_store.load(tmp_path)


class ShiftedEngine(FakeEngine):
    name = "shifted"

    def encode_images(self, pixels):
        return super().encode_images(pixels) + 0.5


def test_compare_reports_parity(monkeypatch):
    import photosearch.parity as parity

    monkeypatch.setattr(parity, "_make_input", lambda kind, n, s: np.zeros((n, 3, 224, 224), np.float32))
    ref, same, shifted = FakeEngine(), FakeEngine(), ShiftedEngine()

    ok = compare(ref, same, "image")
    assert ok.ok and ok.max_abs == 0.0 and ok.min_cos == 1.0 and ok.line().startswith("ok")

    bad = compare(ref, shifted, "image")
    assert not bad.ok and "FAIL" in bad.line()
    soft = compare(ref, shifted, "image", strict=False)
    assert not soft.ok and soft.max_abs_limit == parity.INT8_MAX_ABS


def test_parity_report_thresholds():
    strict = ParityReport("image", "a", "b", 1, 1e-3, 1e-4, 0.99995, strict=True)
    loose = ParityReport("image", "a", "b", 1, 5e-2, 1e-3, 0.97, strict=False)
    assert strict.ok and loose.ok
    assert not replace(strict, max_abs=1e-2).ok and replace(loose, max_abs=1e-2).ok


def test_demo_is_deterministic(tmp_path):
    first = generate(tmp_path / "one", per_class=1)
    second = generate(tmp_path / "two", per_class=1)
    names = sorted(p.name for p in first.iterdir())
    assert len(names) == 8
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_download_verifies_sha256(tmp_path):
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    dst = tmp_path / "cache" / "model.pt"

    _download(payload.as_uri(), dst, digest)
    assert dst.read_bytes() == b"weights" and not dst.with_suffix(".part").exists()

    with pytest.raises(RuntimeError, match="sha256"):
        _download(payload.as_uri(), tmp_path / "bad.pt", "0" * 64)
    assert not (tmp_path / "bad.pt").exists()
