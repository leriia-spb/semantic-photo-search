"""Энкодеры CLIP: PyTorch fp32, ONNX fp32 и ONNX INT8 за одним интерфейсом (numpy на входе и выходе)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from PIL import Image

from .config import Settings, settings as default_settings

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Нормировка строк: косинусная близость превращается в скалярное произведение."""
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def build_preprocess(image_size: int = 224) -> Callable[[Image.Image], np.ndarray]:
    """Resize → CenterCrop → ToTensor → Normalize, как в open_clip."""
    from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
    from torchvision.transforms import InterpolationMode

    return Compose([
        Resize(image_size, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(image_size),
        ToTensor(),
        Normalize(_CLIP_MEAN, _CLIP_STD),
    ])


def tokenize(texts: list[str] | str, settings: Settings | None = None) -> np.ndarray:
    """Тексты -> input_ids [B, 77] int64."""
    import open_clip

    s = settings or default_settings
    tokenizer = open_clip.get_tokenizer(s.model_name)
    if isinstance(texts, str):
        texts = [texts]
    return tokenizer(list(texts)).numpy().astype(np.int64)


class BaseEngine(Protocol):
    name: str

    def encode_images(self, pixels: np.ndarray) -> np.ndarray: ...

    def encode_text(self, tokens: np.ndarray) -> np.ndarray: ...


class TorchEngine:
    name = "torch-fp32"

    def __init__(self, settings: Settings | None = None, device: str = "cpu"):
        import torch

        from .weights import load_clip

        self.torch = torch
        self.device = device
        self.model = load_clip(settings).to(device)

    def _run(self, fn, x: np.ndarray, dtype) -> np.ndarray:
        tensor = self.torch.from_numpy(np.ascontiguousarray(x)).to(self.device, dtype)
        with self.torch.inference_mode():
            return fn(tensor).float().cpu().numpy()

    def encode_images(self, pixels: np.ndarray) -> np.ndarray:
        return self._run(self.model.encode_image, pixels, self.torch.float32)

    def encode_text(self, tokens: np.ndarray) -> np.ndarray:
        return self._run(self.model.encode_text, tokens, self.torch.long)


class OnnxEngine:
    """Сессии ONNX Runtime; fp32 и int8 — один класс, разные файлы."""

    def __init__(self, vision_path: Path | str, text_path: Path | str | None = None,
                 threads: int = 0, name: str = "onnx"):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.name = name
        self._vision = self._session(vision_path, opts)
        self._text = self._session(text_path, opts) if text_path else None

    @staticmethod
    def _session(path, opts):
        import onnxruntime as ort

        return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    @staticmethod
    def _run(session, feed: np.ndarray) -> np.ndarray:
        out = session.run(None, {session.get_inputs()[0].name: np.ascontiguousarray(feed)})
        return out[0].astype(np.float32)

    def encode_images(self, pixels: np.ndarray) -> np.ndarray:
        return self._run(self._vision, pixels)

    def encode_text(self, tokens: np.ndarray) -> np.ndarray:
        if self._text is None:
            raise RuntimeError("Текстовый энкодер не загружен")
        return self._run(self._text, tokens)


def make_engine(kind: str, settings: Settings | None = None) -> BaseEngine:
    """torch | onnx | onnx-int8. Текстовый энкодер в int8-режиме остаётся fp32: он считается один раз на запрос."""
    s = settings or default_settings
    if kind == "torch":
        return TorchEngine(s)
    if kind == "onnx":
        vis, txt = s.vision_onnx_path(), s.text_onnx_path()
        missing = [p for p in (vis, txt) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Нет ONNX-моделей: {missing}. Запустите `photosearch export`.")
        return OnnxEngine(vis, txt, s.ort_threads, name="onnx-fp32")
    if kind == "onnx-int8":
        vis, txt = s.vision_int8_path(), s.text_onnx_path()
        missing = [p for p in (vis, txt) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Нет ONNX-моделей: {missing}. Запустите `photosearch export` "
                                    f"и `photosearch quantize`.")
        return OnnxEngine(vis, txt, s.ort_threads, name="onnx-int8")
    raise ValueError(f"Неизвестный движок {kind!r}: torch | onnx | onnx-int8")
