"""Экспорт визуального и текстового энкодеров CLIP в ONNX с динамическим batch."""

from __future__ import annotations

import logging
import time

from .config import Settings, settings as default_settings
from .engines import tokenize

log = logging.getLogger(__name__)


def _export(module, dummy_args, path, input_name, output_name, opset: int) -> None:
    import torch

    kwargs = dict(
        f=str(path),
        input_names=[input_name],
        output_names=[output_name],
        dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
    )
    with torch.no_grad():
        try:
            torch.onnx.export(module, dummy_args, dynamo=False, **kwargs)
        except TypeError:  # старые torch без параметра dynamo
            torch.onnx.export(module, dummy_args, **kwargs)


def export_encoders(settings: Settings | None = None, opset: int = 17) -> dict[str, str]:
    import onnx
    import torch

    from .weights import load_clip

    s = settings or default_settings
    s.ensure_dirs()
    model = load_clip(s).eval()
    for p in model.parameters():
        p.requires_grad_(False)  # иначе трассировщик не сворачивает константы

    class Vision(torch.nn.Module):
        def forward(self, pixel_values):
            return model.encode_image(pixel_values)

    class Text(torch.nn.Module):
        def forward(self, input_ids):
            return model.encode_text(input_ids)

    vision_path = s.vision_onnx_path()
    dummy = torch.randn(2, 3, s.image_size, s.image_size)
    _export(Vision(), (dummy,), vision_path, "pixel_values", "image_features", opset)
    log.info("Визуальный энкодер -> %s (%.1f МБ)", vision_path, vision_path.stat().st_size / 1e6)

    # настоящие токены: трассировка argmax-пулинга должна пройти по реальному пути
    text_path = s.text_onnx_path()
    tokens = torch.from_numpy(tokenize(["кот на подоконнике", "sunset by the sea"], s))
    _export(Text(), (tokens,), text_path, "input_ids", "text_features", opset)
    log.info("Текстовый энкодер -> %s (%.1f МБ)", text_path, text_path.stat().st_size / 1e6)

    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    metadata = {"model": s.model_name, "pretrained": s.pretrained, "opset": str(opset), "exported_at": stamp}
    for path in (vision_path, text_path):
        onnx_model = onnx.load(str(path))
        onnx_model.metadata_props.extend(
            onnx.StringStringEntryProto(key=k, value=v) for k, v in metadata.items()
        )
        onnx.save(onnx_model, str(path))

    return {"vision": str(vision_path), "text": str(text_path)}
