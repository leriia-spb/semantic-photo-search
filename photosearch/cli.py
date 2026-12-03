"""CLI: python -m photosearch <команда> (или консольная команда photosearch)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer

from .config import settings

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Семантический поиск по фототеке: CLIP -> ONNX -> INT8.")
log = logging.getLogger("photosearch")

ENGINE_HELP = "torch | onnx | onnx-int8"


@app.command()
def index(
    folder: Path = typer.Argument(..., help="Папка с фото (рекурсивно)"),
    engine: str = typer.Option("torch", help=ENGINE_HELP),
    batch_size: int = typer.Option(0, help="0 = из настроек (32)"),
    rebuild: bool = typer.Option(False, "--rebuild", help="Пересчитать всё"),
    limit: int = typer.Option(0, help="Только первые N файлов"),
) -> None:
    """Посчитать эмбеддинги всех фото и сохранить индекс (инкрементально)."""
    from .indexer import build_index

    build_index(folder, engine=engine, batch_size=batch_size or None, rebuild=rebuild, limit=limit)


@app.command()
def search(
    query: Optional[str] = typer.Argument(None, help='Текстовый запрос, напр. "sunset over the sea"'),
    image: Optional[Path] = typer.Option(None, "--image", help="Искать по картинке-примеру"),
    k: int = typer.Option(5, min=1, help="Сколько результатов"),
    engine: str = typer.Option("onnx-int8", help=ENGINE_HELP),
    html: Optional[Path] = typer.Option(None, help="Сохранить выдачу как HTML с превью"),
) -> None:
    """Поиск по индексу: текст или картинка -> топ-K по косинусной близости."""
    from .search import run_search

    if query is None and image is None:
        raise typer.BadParameter("Нужен текстовый запрос или --image ПУТЬ")
    run_search(query=query, image=image, k=k, engine=engine, html=html)


@app.command("export")
def export_cmd(opset: int = typer.Option(17, help="ONNX opset")) -> None:
    """Экспорт визуального и текстового энкодеров в ONNX (dynamic batch)."""
    from .export_onnx import export_encoders

    export_encoders(opset=opset)


@app.command()
def quantize() -> None:
    """INT8-квантизация визуального энкодера (dynamic, per-channel)."""
    from .quantize import quantize_vision

    quantize_vision()


@app.command()
def parity(
    int8: bool = typer.Option(False, "--int8", help="Добавить сравнение torch vs int8"),
    n: int = typer.Option(16, help="Размер батча для сравнения"),
) -> None:
    """Parity-тест: PyTorch vs ONNX (fp32 — строго; int8 — отчёт)."""
    from .parity import run_parity

    reports = run_parity(include_int8=int8)
    for r in reports:
        print(r.line())
    if any(r.strict and not r.ok for r in reports):
        raise typer.Exit(code=1)
    if any(not r.strict and not r.ok for r in reports):
        print("\nfp32 parity в порядке; int8 расходится сильнее контрольных порогов, качество проверяется "
              "командой photosearch eval <папка> --compare")
    else:
        print("\nParity в порядке")


@app.command()
def bench(
    batches: str = typer.Option("1,8,32", help="Размеры батчей через запятую"),
    runs: int = typer.Option(20, min=3, help="Итераций на замер"),
) -> None:
    """Замеры latency/throughput: torch vs onnx fp32 vs int8 -> benchmarks/."""
    from .bench import run_bench, write_report

    write_report(run_bench(batches=tuple(int(b) for b in batches.split(",") if b.strip()), runs=runs))


@app.command("eval")
def eval_cmd(
    folder: Path = typer.Argument(..., help="Папка с файлами вида метка_*.jpg"),
    engine: str = typer.Option("onnx", help=ENGINE_HELP),
    compare: bool = typer.Option(False, "--compare", help="Сравнить все движки"),
) -> None:
    """Качество: zero-shot точность (fp32 vs int8 после квантования)."""
    from .eval import compare_engines, zero_shot_accuracy

    results = compare_engines(folder) if compare else [zero_shot_accuracy(folder, engine)]
    for res in results:
        print(f"\n{res['engine']}: accuracy={res['accuracy']:.3f} (n={res['n']})")
        for cls, st in res["per_class"].items():
            print(f"  {cls:<8} {st['accuracy']:.2f}  (n={st['n']})")


@app.command()
def demo(
    out: Path = typer.Option(Path("demo_photos"), help="Каталог для демо-фототеки"),
    per_class: int = typer.Option(24, min=1),
) -> None:
    """Сгенерировать синтетическую фототеку (8 классов) для демо и замеров."""
    from .demo import generate

    generate(out, per_class=per_class)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    app()


if __name__ == "__main__":
    main()
