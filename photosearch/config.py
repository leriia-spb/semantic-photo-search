"""Настройки и пути к артефактам."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    model_name: str = "ViT-B-32"
    pretrained: str = "openai"
    image_size: int = 224
    embed_dim: int = 512

    batch_size: int = 32
    loader_workers: int = 8
    ort_threads: int = 0  # 0 = все ядра

    image_exts: tuple[str, ...] = (
        ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".heic", ".heif",
    )

    models_dir: Path = PROJECT_ROOT / "models"
    index_dir: Path = PROJECT_ROOT / "index"
    bench_dir: Path = PROJECT_ROOT / "benchmarks"

    def ensure_dirs(self) -> None:
        for d in (self.models_dir, self.index_dir, self.bench_dir):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def tag(self) -> str:
        """Пара модель+веса в именах файлов."""
        return f"{self.model_name}_{self.pretrained}".replace("/", "-")

    def vision_onnx_path(self) -> Path:
        return self.models_dir / f"{self.tag}_vision.onnx"

    def text_onnx_path(self) -> Path:
        return self.models_dir / f"{self.tag}_text.onnx"

    def vision_int8_path(self) -> Path:
        return self.models_dir / f"{self.tag}_vision_int8.onnx"


settings = Settings()
