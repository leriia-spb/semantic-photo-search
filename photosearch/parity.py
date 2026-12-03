"""Parity-тест PyTorch vs ONNX на L2-нормированных эмбеддингах. Качество int8 после этого смотрит eval."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Settings, settings as default_settings
from .engines import BaseEngine, l2_normalize, tokenize

FP32_MAX_ABS = 2e-3
FP32_MIN_COS = 0.9999
INT8_MAX_ABS = 0.10
INT8_MIN_COS = 0.95

TEXT_SAMPLES = [
    "кот на подоконнике", "закат у моря", "зимний лес", "a photo of a cat",
    "город ночью", "цветок крупным планом", "еда на тарелке", "море и волны",
    "снежные горы", "друзья на пикнике", "a dog in the park", "чёрно-белое фото",
    "ночной город", "озеро в тумане", "кошка спит", "прогулка по музею",
]


@dataclass
class ParityReport:
    kind: str  # image | text
    ref: str
    test: str
    n: int
    max_abs: float
    mean_abs: float
    min_cos: float
    strict: bool

    @property
    def max_abs_limit(self) -> float:
        return FP32_MAX_ABS if self.strict else INT8_MAX_ABS

    @property
    def min_cos_limit(self) -> float:
        return FP32_MIN_COS if self.strict else INT8_MIN_COS

    @property
    def ok(self) -> bool:
        return self.max_abs <= self.max_abs_limit and self.min_cos >= self.min_cos_limit

    def line(self) -> str:
        flag = "ok  " if self.ok else "FAIL"
        return (f"{flag} {self.kind:>5} {self.ref} vs {self.test}: "
                f"max_abs={self.max_abs:.2e} (<= {self.max_abs_limit:g}), "
                f"min_cos={self.min_cos:.6f} (>= {self.min_cos_limit:g}), n={self.n}")


def _make_input(kind: str, n: int, s: Settings) -> np.ndarray:
    if kind == "image":
        rng = np.random.default_rng(0)
        return rng.standard_normal((n, 3, s.image_size, s.image_size)).astype(np.float32)
    if kind == "text":
        texts = (TEXT_SAMPLES * (n // len(TEXT_SAMPLES) + 1))[:n]
        return tokenize(texts, s)
    raise ValueError(kind)


def compare(ref: BaseEngine, test: BaseEngine, kind: str,
            n: int = 16, strict: bool = True, settings: Settings | None = None) -> ParityReport:
    s = settings or default_settings
    x = _make_input(kind, n, s)
    encode = "encode_images" if kind == "image" else "encode_text"
    a, b = l2_normalize(getattr(ref, encode)(x)), l2_normalize(getattr(test, encode)(x))
    diff = np.abs(a - b)
    return ParityReport(
        kind=kind, ref=ref.name, test=test.name, n=n,
        max_abs=float(diff.max()), mean_abs=float(diff.mean()),
        min_cos=float((a * b).sum(axis=1).min()), strict=strict,
    )


def run_parity(settings: Settings | None = None, include_int8: bool = False) -> list[ParityReport]:
    from .engines import TorchEngine, make_engine

    s = settings or default_settings
    ref = TorchEngine(s)
    fp32 = make_engine("onnx", s)
    reports = [
        compare(ref, fp32, "image", strict=True, settings=s),
        compare(ref, fp32, "text", strict=True, settings=s),
    ]
    if include_int8:
        reports.append(compare(ref, make_engine("onnx-int8", s), "image", strict=False, settings=s))
    return reports
