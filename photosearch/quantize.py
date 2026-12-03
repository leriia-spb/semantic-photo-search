"""Dynamic INT8 визуального энкодера: веса MatMul и Gemm в uint8, per-channel.
Почему именно так, а не int8 и не с Conv — в README."""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)


@contextmanager
def _inside(directory: Path):
    """ONNX внутри передаёт пути в C++ как узкие строки, и абсолютные пути с кириллицей
    на Windows молча не открываются. С короткими именами из каталога моделей работает."""
    cwd = os.getcwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(cwd)


def _ascii_tempdir() -> None:
    """То же самое для временных каталогов, которые onnxruntime создаёт сам."""
    if os.name != "nt" or str(tempfile.gettempdir()).isascii():
        return
    import ctypes

    buf = ctypes.create_unicode_buffer(512)
    if ctypes.windll.kernel32.GetShortPathNameW(tempfile.gettempdir(), buf, 512) and buf.value.isascii():
        tempfile.tempdir = buf.value


def quantize_vision(settings: Settings | None = None) -> str:
    from onnxruntime.quantization import QuantType, quant_pre_process, quantize_dynamic

    s = settings or default_settings
    s.ensure_dirs()
    src, dst = s.vision_onnx_path(), s.vision_int8_path()
    if not src.exists():
        raise FileNotFoundError(f"{src} не найден. Запустите `photosearch export`.")

    # torch кладёт веса в Constant-узлы, а квантизатор видит только initializers
    pre = src.with_name(f"{s.tag}_vision_preprocessed.onnx")
    _ascii_tempdir()
    with _inside(s.models_dir):
        quant_pre_process(src.name, pre.name)
        quantize_dynamic(pre.name, dst.name, op_types_to_quantize=["MatMul", "Gemm"],
                         per_channel=True, weight_type=QuantType.QUInt8)

    mb_src, mb_dst = src.stat().st_size / 1e6, dst.stat().st_size / 1e6
    log.info("INT8: %s\n  fp32 %.1f МБ -> int8 %.1f МБ (сжатие x%.2f)",
             dst, mb_src, mb_dst, mb_src / mb_dst)
    return str(dst)
