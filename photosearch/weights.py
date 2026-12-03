"""Загрузка CLIP: веса с HuggingFace Hub, при недоступности — оригинальный
чекпоинт OpenAI с CDN (sha256 закреплён в URL)."""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

from .config import Settings, settings as default_settings

log = logging.getLogger(__name__)

OPENAI_CDN = {
    "ViT-B-32": "https://openaipublic.azureedge.net/clip/models/"
                "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
    "ViT-B-16": "https://openaipublic.azureedge.net/clip/models/"
                "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
}
_TS_CONSTANTS = {"input_resolution", "context_length", "vocab_size"}


def load_clip(settings: Settings | None = None):
    import open_clip

    s = settings or default_settings
    try:
        model, _, _ = open_clip.create_model_and_transforms(s.model_name, pretrained=s.pretrained)
        return model.eval()
    except Exception as exc:
        if s.pretrained != "openai" or s.model_name not in OPENAI_CDN:
            raise
        log.warning("HuggingFace Hub недоступен (%s); используется чекпоинт OpenAI с CDN", exc)
        model, _, _ = open_clip.create_model_and_transforms(
            f"{s.model_name}-quickgelu", pretrained=str(_openai_state_dict(s))
        )
        return model.eval()


def _openai_state_dict(s: Settings) -> Path:
    """Чекпоинт OpenAI — TorchScript-архив; один раз конвертируется в state_dict."""
    import torch

    url = OPENAI_CDN[s.model_name]
    raw = s.models_dir / "_weights" / f"{s.model_name}-openai-ts.pt"
    state = raw.with_name(f"{s.model_name}-openclip.pt")
    if not raw.exists():
        _download(url, raw, url.split("/")[-2])
    if not state.exists():
        archive = torch.jit.load(str(raw), map_location="cpu")
        weights = {k: v for k, v in archive.state_dict().items() if k not in _TS_CONSTANTS}
        torch.save(weights, state)
        log.info("TorchScript → state_dict: %s", state)
    return state


def _download(url: str, dst: Path, sha256: str) -> None:
    log.info("Загрузка %s", url)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"sha256 не сошёлся для {url}")
    tmp.rename(dst)
    log.info("Готово: %s (%.0f МБ)", dst, dst.stat().st_size / 1e6)
