"""Zero-shot точность на папке с файлами вида `метка_*.jpg`: картинка относится к классу,
чей промпт ближе к её эмбеддингу."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import data, engines
from .config import Settings, settings as default_settings
from .demo import PROMPTS


def zero_shot_accuracy(folder: Path | str, engine: str = "onnx", batch_size: int | None = None,
                       settings: Settings | None = None) -> dict:
    s = settings or default_settings
    folder = Path(folder).expanduser()
    files = data.iter_image_files(folder, s.image_exts)
    if not files:
        raise FileNotFoundError(f"В {folder} нет картинок")

    labels = [f.name.split("_")[0].lower() for f in files]
    classes = sorted(set(labels))
    prompts = {c: PROMPTS.get(c, f"a photo of {c}") for c in classes}
    names = list(prompts)

    eng = engines.make_engine(engine, s)
    text = engines.l2_normalize(eng.encode_text(engines.tokenize(list(prompts.values()), s)))
    correct = 0
    per_class = {c: {"ok": 0, "n": 0} for c in classes}
    preprocess = engines.build_preprocess(s.image_size)
    for px, paths in data.ImageBatcher(files, preprocess, batch_size or s.batch_size, s.loader_workers):
        pred = (engines.l2_normalize(eng.encode_images(px)) @ text.T).argmax(axis=1)
        for path, p in zip(paths, pred):
            label = path.name.split("_")[0].lower()
            hit = names[p] == label
            correct += hit
            per_class[label]["n"] += 1
            per_class[label]["ok"] += hit

    result = {
        "engine": eng.name,
        "accuracy": round(correct / len(files), 4),
        "n": len(files),
        "per_class": {
            c: {"accuracy": round(v["ok"] / v["n"], 3) if v["n"] else 0.0, "n": v["n"]}
            for c, v in per_class.items()
        },
    }
    return result


def compare_engines(folder: Path | str, kinds: tuple[str, ...] = ("torch", "onnx", "onnx-int8"),
                    settings: Settings | None = None) -> list[dict]:
    return [zero_shot_accuracy(folder, kind, settings=settings) for kind in kinds]
