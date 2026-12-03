"""Замеры скорости на CPU: torch-fp32 / onnx-fp32 / onnx-int8. Отчёт пишется в benchmarks/."""

from __future__ import annotations

import json
import platform
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from .config import Settings, settings as default_settings
from .engines import make_engine, tokenize

SERIES_COLORS = {"torch-fp32": "#2a78d6", "onnx-fp32": "#eb6834", "onnx-int8": "#1baf7a"}
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"


def _stats(samples: list[float]) -> dict:
    a = np.asarray(samples)
    return {"mean_ms": round(float(a.mean()), 2), "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2)}


def _env_info() -> dict:
    def ver(pkg: str) -> str:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return "?"

    return {"machine": f"{platform.machine()} · {platform.processor()} · {platform.platform()}",
            "torch": ver("torch"), "onnxruntime": ver("onnxruntime"),
            "date": time.strftime("%Y-%m-%d")}


def run_bench(kinds: tuple[str, ...] = ("torch", "onnx", "onnx-int8"),
              batches: tuple[int, ...] = (1, 8, 32), runs: int = 20, warmup: int = 3,
              settings: Settings | None = None) -> dict:
    s = settings or default_settings
    s.ensure_dirs()
    rng = np.random.default_rng(0)

    loaded: dict[str, object] = {}
    for kind in kinds:
        try:
            loaded[kind] = make_engine(kind, s)
        except FileNotFoundError as exc:
            print(f"Пропускаю {kind}: {exc}")

    # движки чередуются внутри одной серии, иначе троттлинг CPU вносит случайный разброс
    def series(engines: dict, x, label, encode: str = "encode_images") -> list[dict]:
        for eng in engines.values():
            for _ in range(warmup):
                getattr(eng, encode)(x)
        samples = {name: [] for name in engines}
        for _ in range(runs):
            for name, eng in engines.items():
                t0 = time.perf_counter()
                getattr(eng, encode)(x)
                samples[name].append((time.perf_counter() - t0) * 1000)
        rows = []
        for name, eng in engines.items():
            row = {"engine": eng.name, "batch": label, **_stats(samples[name])}
            row["imgs_per_sec"] = round(label / row["mean_ms"] * 1000, 1) if label else None
            rows.append(row)
            print(f"{eng.name:<10} {('батч %d' % label) if label else 'текст, батч 1':<14} "
                  f"среднее {row['mean_ms']:7.2f} мс  p50 {row['p50_ms']:7.2f} мс  "
                  f"p95 {row['p95_ms']:7.2f} мс" + (f"  {row['imgs_per_sec']:6.1f} изображений/с" if label else ""))
        return rows

    rows: list[dict] = []
    for b in batches:
        pixels = rng.standard_normal((b, 3, s.image_size, s.image_size)).astype(np.float32)
        rows += series(loaded, pixels, b)

    tokens = tokenize(["кот на подоконнике"], s)
    text_rows = series({k: e for k, e in loaded.items() if k != "onnx-int8"}, tokens, None, "encode_text")

    sizes = {p.name: round(p.stat().st_size / 1e6, 1) for p in sorted(s.models_dir.glob("*.onnx"))
             if "preprocessed" not in p.name}
    return {"env": _env_info(), "model": s.tag, "vision": rows, "text": text_rows, "sizes_mb": sizes}


def to_markdown(res: dict) -> str:
    lines = [
        f"# Замеры — CLIP {res['model']} — CPU", "",
        f"Машина: {res['env']['machine']}  ",
        f"torch {res['env']['torch']} · onnxruntime {res['env']['onnxruntime']} · {res['env']['date']}", "",
        "## Визуальный энкодер", "",
        "| Движок | батч | среднее, мс | p50, мс | p95, мс | изображений/с |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in res["vision"]:
        lines.append(f"| {r['engine']} | {r['batch']} | {r['mean_ms']:.1f} | {r['p50_ms']:.1f} "
                     f"| {r['p95_ms']:.1f} | {r['imgs_per_sec']:.1f} |")
    lines += ["", "## Текстовый энкодер (батч 1, один запрос)", "",
              "| Движок | среднее, мс | p95, мс |", "|---|---:|---:|"]
    for r in res["text"]:
        lines.append(f"| {r['engine']} | {r['mean_ms']:.1f} | {r['p95_ms']:.1f} |")
    lines += ["", "## Размеры моделей", "", "| Файл | МБ |", "|---|---:|"]
    lines += [f"| {name} | {mb:.1f} |" for name, mb in res["sizes_mb"].items()]
    return "\n".join(lines) + "\n"


def plot(res: dict, out_png: Path) -> None:
    """Две панели: время на батч и пропускная способность."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batches = sorted({r["batch"] for r in res["vision"]})
    engines = [e for e in SERIES_COLORS if any(r["engine"] == e for r in res["vision"])]
    x = np.arange(len(batches), dtype=float)
    bar_w, gap = 0.24, 0.025

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=160)
    fig.set_facecolor(SURFACE)
    for ax, metric, ylabel, title in (
        (ax1, "mean_ms", "время на батч, мс (среднее)", "Время работы визуального энкодера"),
        (ax2, "imgs_per_sec", "изображений/с", "Пропускная способность (CPU)"),
    ):
        ax.set_facecolor(SURFACE)
        for i, eng in enumerate(engines):
            vals = [next(r[metric] for r in res["vision"] if r["engine"] == eng and r["batch"] == b)
                    for b in batches]
            offs = (i - (len(engines) - 1) / 2) * (bar_w + gap)
            bars = ax.bar(x + offs, vals, width=bar_w, color=SERIES_COLORS[eng], label=eng, zorder=3)
            for rect, v in zip(bars, vals):
                ax.annotate(f"{v:.0f}", (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                            xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=7.5, color=INK2)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_ylabel(ylabel, fontsize=9, color=INK2)
        ax.set_xticks(x, [f"батч {b}" for b in batches], fontsize=9, color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(BASELINE)
        ax.tick_params(colors=MUTED, labelsize=9)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(engines), frameon=False,
               fontsize=9, labelcolor=INK2, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def write_report(res: dict, settings: Settings | None = None) -> Path:
    s = settings or default_settings
    s.ensure_dirs()
    md = s.bench_dir / "bench.md"
    md.write_text(to_markdown(res), encoding="utf-8")
    (s.bench_dir / "bench.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    plot(res, s.bench_dir / "bench.png")
    print(f"Отчёт -> {md}")
    return md
