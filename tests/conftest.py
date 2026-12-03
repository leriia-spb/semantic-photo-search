"""Общие фикстуры: подмена движка и токенизатора, чтобы тесты не тянули модели."""

import numpy as np
import pytest
from PIL import Image

from photosearch import engines
from photosearch.config import Settings


class FakeEngine:
    """Эмбеддинг картинки — one-hot по яркости, текста — one-hot по позиции максимума токена."""

    name = "fake"

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.image_calls = 0

    def encode_images(self, pixels: np.ndarray) -> np.ndarray:
        self.image_calls += 1
        idx = np.round(pixels.reshape(len(pixels), -1).mean(axis=1) * 255 / 40).astype(int)
        return np.eye(self.dim, dtype=np.float32)[idx]

    def encode_text(self, tokens: np.ndarray) -> np.ndarray:
        return np.eye(self.dim, dtype=np.float32)[tokens.argmax(axis=1)]


class Tensor:
    def __init__(self, array):
        self.array = array

    def numpy(self):
        return self.array


def fake_preprocess(img: Image.Image) -> Tensor:
    return Tensor(np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(models_dir=tmp_path / "models", index_dir=tmp_path / "index", bench_dir=tmp_path / "bench",
                    loader_workers=1)


@pytest.fixture
def fake_engines(monkeypatch) -> FakeEngine:
    engine = FakeEngine()
    monkeypatch.setattr(engines, "make_engine", lambda kind, settings=None: engine)
    monkeypatch.setattr(engines, "build_preprocess", lambda image_size=224: fake_preprocess)

    def tokenize(texts, settings=None):
        tokens = np.zeros((len(texts), 77), dtype=np.int64)
        for i, text in enumerate(texts):
            tokens[i, 0] = abs(hash(text)) % engine.dim
        return tokens

    monkeypatch.setattr(engines, "tokenize", tokenize)
    return engine


def make_photo(path, gray: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (gray, gray, gray)).save(path)


def fingerprint(path) -> list[int]:
    st = path.stat()
    return [st.st_mtime_ns, st.st_size]
