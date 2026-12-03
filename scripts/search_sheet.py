"""Результаты поиска одной картинкой:
    python scripts/search_sheet.py "sunset over the sea" docs/search.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from photosearch.search import run_search  # noqa: E402


def main(query: str, out: str, k: int = 8) -> None:
    import io
    import contextlib

    with contextlib.redirect_stdout(io.StringIO()):
        hits = run_search(query=query, k=k, engine="onnx-int8")

    fig, axes = plt.subplots(1, k, figsize=(1.75 * k, 2.6))
    for rank, (ax, (path, score)) in enumerate(zip(axes, hits), 1):
        with Image.open(path) as img:
            ax.imshow(img)
        ax.set_title(f"#{rank}  {score:.4f}", fontsize=9)
        ax.set_xlabel(path.name, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    fig.suptitle(f'photosearch search "{query}" — onnx-int8, топ-{k} из 192', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "search.png")
