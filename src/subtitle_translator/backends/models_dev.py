"""Shared models.dev catalog fetching, caching, filtering, and pricing helpers."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from subtitle_translator.core.backends import Choice

logger = logging.getLogger(__name__)

MODELS_DEV_URL = "https://models.dev/api.json"
MODELS_DEV_TTL = 6 * 3600.0

_MODELS_CACHE_LOCK = threading.Lock()
_MODELS_CACHE: dict[str, Any] = {"fetched_at": 0.0, "data": None}

_NON_CHAT_TYPES = frozenset(
    {"embedding", "audio", "image", "tts", "stt", "moderation", "rerank", "video"}
)
_NON_CHAT_PREFIXES = (
    "text-embedding-",
    "whisper-",
    "tts-",
    "dall-e-",
    "gpt-image-",
    "sora-",
    "omni-moderation-",
    "gpt-audio",
    "gpt-realtime",
    "gpt-4o-audio",
    "gpt-4o-realtime",
    "gpt-4o-transcribe",
    "gpt-4o-mini-tts",
    "gpt-4o-mini-audio",
)
_NON_CHAT_SUBSTRINGS = ("embed", "rerank", "moderation", "whisper", "tts-")


def is_chat_text_model(model_id: str, meta: Mapping[str, Any] | None = None) -> bool:
    """Return True if a model appears to be an active chat/text generation model."""
    low = model_id.lower()
    if any(low.startswith(prefix) for prefix in _NON_CHAT_PREFIXES):
        return False
    if any(tok in low for tok in _NON_CHAT_SUBSTRINGS):
        return False
    if isinstance(meta, Mapping):
        status = str(meta.get("status") or "").lower()
        if status in ("deprecated", "retired"):
            return False
        family = str(meta.get("family") or "").lower()
        if any(tok in family for tok in ("embed", "audio", "image", "tts", "whisper", "moderation")):
            return False
        modalities = meta.get("modalities")
        if isinstance(modalities, Mapping):
            outputs = modalities.get("output")
            if isinstance(outputs, list) and "text" not in outputs:
                return False
        model_type = str(meta.get("type") or "").lower()
        if model_type in _NON_CHAT_TYPES:
            return False
    return True


def context_length(meta: Mapping[str, Any]) -> int | None:
    limit = meta.get("limit")
    if isinstance(limit, Mapping):
        ctx = limit.get("context")
        if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
            return ctx
    return None


def output_length(meta: Mapping[str, Any]) -> int | None:
    limit = meta.get("limit")
    if isinstance(limit, Mapping):
        out = limit.get("output")
        if isinstance(out, int) and not isinstance(out, bool) and out > 0:
            return out
    return None


def _finite_nonneg(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval < 0:
        return None
    return fval


def model_prices(meta: Mapping[str, Any]) -> tuple[float | None, float | None]:
    """Return (prompt_price, completion_price) in USD per 1M tokens from a models.dev record."""
    cost = meta.get("cost")
    if not isinstance(cost, Mapping):
        return None, None
    return _finite_nonneg(cost.get("input")), _finite_nonneg(cost.get("output"))


def lookup_catalog_meta(
    catalog: Mapping[str, Any] | None, provider_id: str, model_id: str
) -> Mapping[str, Any] | None:
    if not isinstance(catalog, Mapping):
        return None
    prov_doc = catalog.get(provider_id)
    models_map = prov_doc.get("models") if isinstance(prov_doc, Mapping) else None
    meta = models_map.get(model_id) if isinstance(models_map, Mapping) else None
    return meta if isinstance(meta, Mapping) else None


async def lookup_model_pricing(
    provider_id: str,
    model_id: str,
    transport: httpx.AsyncBaseTransport | None,
    clock: Callable[[], float],
) -> tuple[float | None, float | None, int | None]:
    """Return (input_per_million, output_per_million, output_limit) from models.dev."""
    catalog = await fetch_models_dev(transport, clock)
    meta = lookup_catalog_meta(catalog, provider_id, model_id)
    if meta is None:
        return None, None, None
    inp, outp = model_prices(meta)
    return inp, outp, output_length(meta)


async def fetch_models_dev(
    transport: httpx.AsyncBaseTransport | None,
    clock: Callable[[], float],
) -> Mapping[str, Any] | None:
    now = clock()
    if transport is None:
        with _MODELS_CACHE_LOCK:
            cached = _MODELS_CACHE.get("data")
            fetched_at = float(_MODELS_CACHE.get("fetched_at") or 0.0)
            if isinstance(cached, Mapping) and (now - fetched_at) < MODELS_DEV_TTL:
                return cached
    try:
        async with httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(12.0),
            follow_redirects=False,
        ) as client:
            response = await client.get(
                MODELS_DEV_URL,
                headers={"Accept": "application/json", "User-Agent": "ai-subtitle-translator"},
            )
        if response.status_code == 200:
            parsed = response.json()
            if isinstance(parsed, Mapping):
                if transport is None:
                    with _MODELS_CACHE_LOCK:
                        _MODELS_CACHE["data"] = parsed
                        _MODELS_CACHE["fetched_at"] = now
                return parsed
    except (httpx.HTTPError, ValueError) as error:
        logger.debug("Could not fetch models.dev catalog: %s", type(error).__name__)
    if transport is None:
        with _MODELS_CACHE_LOCK:
            cached = _MODELS_CACHE.get("data")
            if isinstance(cached, Mapping):
                return cached
    return None


def _formatted_catalog_label(model_id: str, meta: Mapping[str, Any]) -> str:
    name = str(meta.get("name") or model_id).strip() or model_id
    return f"{name} ({model_id})" if name.lower() != model_id.lower() else name


def choices_for_provider(
    catalog: Mapping[str, Any] | None,
    provider_id: str,
    *,
    include_prices: bool = True,
) -> list[Choice]:
    if not isinstance(catalog, Mapping):
        return []
    provider = catalog.get(provider_id)
    models_map = provider.get("models") if isinstance(provider, Mapping) else None
    if not isinstance(models_map, Mapping):
        return []
    eligible = [
        (mid, meta)
        for mid, meta in models_map.items()
        if isinstance(mid, str)
        and isinstance(meta, Mapping)
        and is_chat_text_model(mid, meta)
    ]
    eligible.sort(
        key=lambda pair: (str(pair[1].get("release_date") or ""), pair[0]),
        reverse=True,
    )
    choices: list[Choice] = []
    for mid, meta in eligible:
        inp, outp = model_prices(meta) if include_prices else (None, None)
        choices.append(
            Choice(
                mid,
                _formatted_catalog_label(mid, meta),
                prompt_price=inp,
                completion_price=outp,
                context_length=context_length(meta),
            )
        )
    return choices


def enrich_live_models(
    models: list[dict[str, str]],
    catalog: Mapping[str, Any] | None,
    provider_id: str,
) -> list[Choice]:
    choices: list[Choice] = []
    seen: set[str] = set()
    for item in models:
        mid = str(item.get("id") or "").strip()
        if not mid or mid in seen:
            continue
        meta = lookup_catalog_meta(catalog, provider_id, mid)
        if not is_chat_text_model(mid, meta):
            continue
        seen.add(mid)
        raw_name = str(item.get("name") or "").strip()
        if raw_name and raw_name.lower() != mid.lower():
            label = raw_name
        elif meta is not None:
            label = _formatted_catalog_label(mid, meta)
        else:
            label = mid
        inp, outp = model_prices(meta) if meta is not None else (None, None)
        ctx = context_length(meta) if meta is not None else None
        choices.append(
            Choice(
                mid,
                label,
                prompt_price=inp,
                completion_price=outp,
                context_length=ctx,
            )
        )
    return choices
