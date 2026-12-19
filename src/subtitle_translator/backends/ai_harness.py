"""CLI AI harness back ends: Claude Code, Codex CLI, and OpenCode.

Each harness speaks OpenAI chat completions through the isolated ``bazarr-ai-harness`` HTTP shim
container (either leased automatically by Bazarr+ via the managed sentinel URL, or reached at a
user-supplied ``base_url`` in standalone ``ai-subtitle-translator`` deployments).

Model catalogs are fetched live from ``https://models.dev/api.json`` (cached for 6 hours with an
offline fallback). For OpenCode, the back end queries the harness's live ``GET /models/opencode``
endpoint first so the picker reflects the exact models unlocked on the active OpenCode account,
enriching display labels from ``models.dev``.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import httpx

from subtitle_translator.backends.models_dev import (
    _MODELS_CACHE as _MODELS_CACHE,
)
from subtitle_translator.backends.models_dev import (
    _MODELS_CACHE_LOCK as _MODELS_CACHE_LOCK,
)
from subtitle_translator.backends.models_dev import (
    _NON_CHAT_PREFIXES as _NON_CHAT_PREFIXES,
)
from subtitle_translator.backends.models_dev import (
    _NON_CHAT_TYPES as _NON_CHAT_TYPES,
)
from subtitle_translator.backends.models_dev import (
    MODELS_DEV_TTL as MODELS_DEV_TTL,
)
from subtitle_translator.backends.models_dev import (
    MODELS_DEV_URL as MODELS_DEV_URL,
)
from subtitle_translator.backends.models_dev import (
    context_length as _context_length,
)
from subtitle_translator.backends.models_dev import (
    fetch_models_dev as _fetch_models_dev,
)
from subtitle_translator.backends.models_dev import (
    is_chat_text_model as _is_chat_text_model,
)
from subtitle_translator.backends.models_dev import (
    lookup_catalog_meta as _lookup_catalog_meta,
)
from subtitle_translator.backends.openai_compatible import (
    DEFAULT_MAX_TOKENS,
    OpenAICompatibleServerProvider,
    Preset,
    _base_url,
)
from subtitle_translator.core.backends import (
    BackendContext,
    BackendType,
    Choice,
    Connection,
    FieldType,
    ModelOverride,
    OpenedBackend,
    SettingField,
    Validation,
    clean_model_override,
    request_timeout_of,
)
from subtitle_translator.core.errors import InvalidConfigError
from subtitle_translator.core.models import TranslationConfig
from subtitle_translator.core.settings import CoreSettings

logger = logging.getLogger(__name__)

DEFAULT_HARNESS_URL = "http://ai-harness.bazarr.internal:8080/v1"
DEFAULT_HARNESS_BATCH_SIZE = 60
DEFAULT_OPENCODE_BATCH_SIZE = 40

_SAFE_MODEL_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")

DEFAULT_MODELS: dict[str, tuple[tuple[str, str], ...]] = {
    "claude": (
        ("claude/sonnet", "Claude Sonnet (alias)"),
        ("claude/haiku", "Claude Haiku (alias)"),
        ("claude/opus", "Claude Opus (alias)"),
    ),
    "codex": (
        ("codex/gpt-5.4", "GPT-5.4 (Codex CLI)"),
        ("codex/gpt-5.3-codex", "GPT-5.3 Codex (Codex CLI)"),
        ("codex/o4-mini", "o4-mini (Codex CLI)"),
    ),
    "opencode": (
        ("opencode/big-pickle", "Big Pickle (OpenCode Free)"),
        ("opencode/minimax-m2.5-free", "MiniMax M2.5 Free (OpenCode)"),
        ("opencode/kimi-k2.5-free", "Kimi K2.5 Free (OpenCode)"),
        ("opencode/glm-4.7-free", "GLM 4.7 Free (OpenCode)"),
    ),
}


def _strip_v1(url: str) -> str:
    clean = url.strip().rstrip("/")
    if clean.lower().endswith("/v1"):
        return clean[:-3].rstrip("/")
    return clean


def _normalize_model(harness: str, raw: Any) -> tuple[str, str | None]:
    text = str(raw or "").strip()
    if not text:
        return "", "Pick or type a model"
    if ".." in text or any(ord(ch) < 32 for ch in text) or any(ch.isspace() for ch in text):
        return text, "Model id contains unsupported characters"
    prefix = f"{harness}/"
    if not text.startswith(prefix):
        text = f"{prefix}{text}"
    suffix = text[len(prefix) :]
    if not _SAFE_MODEL_RE.fullmatch(suffix):
        return text, "Model id must contain letters, digits, '.', '_', ':', '/' or '-'"
    return text, None


def _choices_from_models_dev(harness: str, catalog: Mapping[str, Any] | None) -> list[Choice]:
    if not isinstance(catalog, Mapping):
        return [Choice(mid, label) for mid, label in DEFAULT_MODELS[harness]]

    items: list[Choice] = []
    seen: set[str] = set()

    def add(full_id: str, label: str, context_length: int | None = None) -> None:
        if full_id not in seen:
            seen.add(full_id)
            items.append(Choice(full_id, label, context_length=context_length))

    if harness == "claude":
        for alias_id, alias_label in DEFAULT_MODELS["claude"]:
            add(alias_id, alias_label)
        provider = catalog.get("anthropic")
        models_map = provider.get("models") if isinstance(provider, Mapping) else {}
        if isinstance(models_map, Mapping):
            eligible = [
                (mid, meta)
                for mid, meta in models_map.items()
                if isinstance(mid, str)
                and isinstance(meta, Mapping)
                and _is_chat_text_model(mid, meta)
            ]
            eligible.sort(
                key=lambda pair: (str(pair[1].get("release_date") or ""), pair[0]),
                reverse=True,
            )
            for mid, meta in eligible:
                name = str(meta.get("name") or mid).strip()
                label = f"{name} ({mid})" if name.lower() != mid.lower() else name
                add(f"claude/{mid}", label, _context_length(meta))
    elif harness == "codex":
        provider = catalog.get("openai")
        models_map = provider.get("models") if isinstance(provider, Mapping) else {}
        if isinstance(models_map, Mapping):
            eligible = [
                (mid, meta)
                for mid, meta in models_map.items()
                if isinstance(mid, str)
                and isinstance(meta, Mapping)
                and _is_chat_text_model(mid, meta)
            ]
            eligible.sort(
                key=lambda pair: (
                    1
                    if ("codex" in pair[0].lower() or pair[0].lower().startswith(("gpt-5", "gpt-6")))
                    else 0,
                    str(pair[1].get("release_date") or ""),
                    pair[0],
                ),
                reverse=True,
            )
            for mid, meta in eligible:
                name = str(meta.get("name") or mid).strip()
                label = f"{name} ({mid})" if name.lower() != mid.lower() else name
                add(f"codex/{mid}", label, _context_length(meta))
        for fallback_id, fallback_label in DEFAULT_MODELS["codex"]:
            add(fallback_id, fallback_label)
    else:
        oc_prov = catalog.get("opencode")
        oc_models = oc_prov.get("models") if isinstance(oc_prov, Mapping) else {}
        if isinstance(oc_models, Mapping):
            eligible = [
                (mid, meta)
                for mid, meta in oc_models.items()
                if isinstance(mid, str)
                and isinstance(meta, Mapping)
                and _is_chat_text_model(mid, meta)
            ]
            eligible.sort(
                key=lambda pair: (
                    1
                    if (
                        pair[0].lower().endswith("-free")
                        or (
                            isinstance(pair[1].get("cost"), Mapping)
                            and pair[1]["cost"].get("input") == 0
                        )
                    )
                    else 0,
                    str(pair[1].get("release_date") or ""),
                    pair[0],
                ),
                reverse=True,
            )
            for mid, meta in eligible:
                name = str(meta.get("name") or mid).strip()
                raw_cost = meta.get("cost")
                is_free = mid.lower().endswith("-free") or (
                    isinstance(raw_cost, Mapping) and raw_cost.get("input") == 0
                )
                suffix = " [Free]" if is_free and "free" not in name.lower() else ""
                label = (
                    f"{name}{suffix} ({mid})"
                    if name.lower() != mid.lower()
                    else f"{name}{suffix}"
                )
                add(f"opencode/{mid}", label, _context_length(meta))
        go_prov = catalog.get("opencode-go")
        go_models = go_prov.get("models") if isinstance(go_prov, Mapping) else {}
        if isinstance(go_models, Mapping):
            eligible_go = [
                (mid, meta)
                for mid, meta in go_models.items()
                if isinstance(mid, str)
                and isinstance(meta, Mapping)
                and _is_chat_text_model(mid, meta)
            ]
            eligible_go.sort(
                key=lambda pair: (str(pair[1].get("release_date") or ""), pair[0]),
                reverse=True,
            )
            for mid, meta in eligible_go:
                name = str(meta.get("name") or mid).strip()
                add(
                    f"opencode/opencode-go/{mid}",
                    f"{name} [OpenCode Go] ({mid})",
                    _context_length(meta),
                )
        for fallback_id, fallback_label in DEFAULT_MODELS["opencode"]:
            add(fallback_id, fallback_label)

    return items or [Choice(mid, label) for mid, label in DEFAULT_MODELS[harness]]


async def _fetch_live_opencode_choices(
    base_url: str,
    api_key: str | None,
    catalog: Mapping[str, Any] | None,
    transport: httpx.AsyncBaseTransport | None,
) -> list[Choice] | None:
    root = _strip_v1(base_url)
    if not root or root.rstrip("/").lower() == _strip_v1(DEFAULT_HARNESS_URL).lower():
        return None
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        async with httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(30.0),
            follow_redirects=False,
        ) as client:
            response = await client.get(f"{root}/models/opencode", headers=headers)
        if response.status_code != 200:
            return None
        body = response.json()
    except (httpx.HTTPError, ValueError):
        return None
    raw_items = body.get("models") if isinstance(body, Mapping) else None
    if not isinstance(raw_items, list) or not raw_items:
        return None

    entries: list[tuple[int, str, Choice]] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        hid = str(item.get("id") or "").strip()
        prov = str(item.get("provider") or "").strip()
        mod = str(item.get("model") or "").strip()
        raw_id = str(item.get("raw_id") or "").strip()
        if not hid or hid in seen:
            continue
        seen.add(hid)
        meta = _lookup_catalog_meta(catalog, prov, mod)
        pretty = str(meta.get("name") or "").strip() if meta is not None else ""
        ctx_len = _context_length(meta) if meta is not None else None
        is_free = mod.lower().endswith("-free") or raw_id == "opencode/big-pickle"
        if prov == "opencode-go":
            label = f"{pretty} [OpenCode Go] ({mod})" if pretty else f"{raw_id} [OpenCode Go]"
            tier = 0
        elif prov == "opencode":
            suffix = " [Free]" if is_free and "free" not in pretty.lower() else ""
            label = (
                f"{pretty}{suffix} ({mod})"
                if pretty and pretty.lower() != mod.lower()
                else f"{mod}{suffix}"
            )
            tier = 2 if is_free else 1
        else:
            label = f"{pretty} ({raw_id})" if pretty else raw_id
            tier = 0
        entries.append((tier, raw_id.lower(), Choice(hid, label, context_length=ctx_len)))

    if not entries:
        return None
    entries.sort(key=lambda row: (row[0], row[1]))
    return [row[2] for row in entries]


class _HarnessBackendType(BackendType):
    harness_name: ClassVar[str]
    default_model: ClassVar[str]
    default_batch_size: ClassVar[int] = DEFAULT_HARNESS_BATCH_SIZE
    model_help: ClassVar[str]
    endpoints: ClassVar[tuple[str, ...]] = ("models.dev",)

    def __init__(
        self,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._transport = transport
        self._clock = clock

    def fields(self) -> list[SettingField]:
        return [
            SettingField(
                "model",
                FieldType.LIVE_CHOICE,
                "Model",
                default=self.default_model,
                required=True,
                help=self.model_help,
            ),
            SettingField(
                "base_url",
                FieldType.TEXT,
                "AI Harness address",
                default=DEFAULT_HARNESS_URL,
                required=True,
                destination=True,
                group="Harness server",
                help="Leave at the default in Bazarr+ to use the managed or configured AI Harness. "
                "In standalone mode, point to your bazarr-ai-harness container URL.",
            ),
            SettingField(
                "api_key",
                FieldType.SECRET,
                "Harness bearer token",
                group="Harness server",
                help="Optional. Filled automatically by Bazarr+ when using its managed or configured harness.",
            ),
            SettingField(
                "temperature",
                FieldType.NUMBER,
                "Temperature",
                default=0.3,
                minimum=0,
                maximum=2,
                group="Tuning",
            ),
            SettingField(
                "batch_size",
                FieldType.INTEGER,
                "Lines per request",
                default=self.default_batch_size,
                minimum=10,
                maximum=300,
                group="Tuning",
            ),
            SettingField(
                "parallel_batches",
                FieldType.INTEGER,
                "Requests in parallel",
                default=1,
                minimum=1,
                maximum=4,
                group="Tuning",
                help="CLI harnesses usually run best at 1 or 2 concurrent requests.",
            ),
        ]

    def validate(self, settings: Mapping[str, Any], secrets: Mapping[str, Any]) -> Validation:
        errors: dict[str, str] = {}
        base_url, url_problem = _base_url(settings.get("base_url") or DEFAULT_HARNESS_URL)
        if url_problem:
            errors["base_url"] = url_problem
        model, model_problem = _normalize_model(
            self.harness_name, settings.get("model") or self.default_model
        )
        if model_problem:
            errors["model"] = model_problem
        patch: dict[str, Any] = {"base_url": base_url, "model": model}
        try:
            raw_temp = settings.get("temperature", 0.3)
            if isinstance(raw_temp, bool):
                raise ValueError
            temperature = float(raw_temp)
            if not 0 <= temperature <= 2:
                raise ValueError
            patch["temperature"] = temperature
        except (TypeError, ValueError):
            errors["temperature"] = "Temperature is a number from 0 to 2"
        for key, label, default, low, high in (
            ("batch_size", "Lines per request", self.default_batch_size, 10, 300),
            ("parallel_batches", "Requests in parallel", 1, 1, 4),
        ):
            value = settings.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                errors[key] = f"{label} is a whole number from {low} to {high}"
            else:
                patch[key] = value
        return Validation(patch=patch, errors=errors)

    def _client(self, base: CoreSettings, base_url: str) -> httpx.AsyncClient | None:
        if self._transport is None:
            return None
        return httpx.AsyncClient(
            transport=self._transport,
            base_url=base_url + "/",
            timeout=httpx.Timeout(base.request_timeout),
            follow_redirects=False,
        )

    def open(
        self, connection: Connection, base: CoreSettings, context: BackendContext
    ) -> OpenedBackend:
        checked = self.validate(connection.settings, connection.secrets)
        if not checked.ok:
            raise InvalidConfigError(
                f"The {self.display_name} connection is not complete",
                provider=self.type_id,
                field_errors=checked.errors,
            )
        settings = checked.patch
        timeout = request_timeout_of(connection.settings)
        if timeout is not None:
            base = base.model_copy(update={"request_timeout": timeout})
        api_key = str(connection.secrets.get("api_key") or "").strip() or None
        preset = Preset(
            id=self.type_id,
            label=self.display_name,
            base_url=settings["base_url"],
            relaxable=("temperature",),
            response_format=None,
            parallel_batches=1,
        )
        provider = OpenAICompatibleServerProvider(
            settings["base_url"],
            api_key,
            preset=preset,
            model=settings["model"],
            max_output_tokens=DEFAULT_MAX_TOKENS,
            price_input=0.0,
            price_output=0.0,
            settings=base,
            client=self._client(base, settings["base_url"]),
            clock=self._clock,
            name=self.type_id,
        )
        config = TranslationConfig(
            model=settings["model"],
            temperature=settings["temperature"],
            parallelBatches=settings["parallel_batches"],
            requestTimeout=timeout,
        )
        return OpenedBackend(provider, base, config, settings["model"], settings["batch_size"])

    async def resolve_model_override(
        self,
        connection: Connection,
        opened: OpenedBackend,
        model_override: str,
        *,
        require_pricing: bool,
    ) -> ModelOverride:
        raw = clean_model_override(model_override, provider=self.type_id)
        normalized, problem = _normalize_model(self.harness_name, raw)
        if problem:
            raise InvalidConfigError(
                f"The {self.display_name} model override is not valid",
                provider=self.type_id,
                field_errors={"model_override": problem},
            )
        # CLI harnesses are subscription or local-shim backed and never carry per-token billing.
        return ModelOverride(
            model=normalized,
            changed=normalized != opened.model,
            price_input=0.0 if normalized != opened.model else None,
            price_output=0.0 if normalized != opened.model else None,
            pricing_known=True,
        )

    async def resolve_model_pricing(
        self,
        model: str,
        settings: Mapping[str, Any],
        context: BackendContext,
        *,
        default_price_input: float = 0.0,
        default_price_output: float = 0.0,
    ) -> tuple[float, float] | None:
        # CLI harnesses are subscription or local-shim backed and never carry per-token billing.
        return 0.0, 0.0

    async def options(
        self,
        field: str,
        settings: Mapping[str, Any],
        secrets: Mapping[str, Any],
        context: BackendContext,
    ) -> list[Choice]:
        if field != "model":
            return []
        catalog = await _fetch_models_dev(self._transport, self._clock)
        if self.harness_name == "opencode":
            base_url, problem = _base_url(settings.get("base_url") or DEFAULT_HARNESS_URL)
            api_key = str(secrets.get("api_key") or "").strip() or None
            if not problem:
                live = await _fetch_live_opencode_choices(
                    base_url, api_key, catalog, self._transport
                )
                if live:
                    return live
        return _choices_from_models_dev(self.harness_name, catalog)


class ClaudeCodeBackendType(_HarnessBackendType):
    type_id = "claude_code"
    display_name = "Claude Code"
    harness_name = "claude"
    default_model = "claude/sonnet"
    model_help = "Runs Claude Code (claude -p) inside the isolated AI Harness container."


class CodexCliBackendType(_HarnessBackendType):
    type_id = "codex_cli"
    display_name = "Codex CLI"
    harness_name = "codex"
    default_model = "codex/gpt-5.4"
    model_help = "Runs OpenAI Codex CLI (codex exec) inside the isolated AI Harness container."


class OpenCodeBackendType(_HarnessBackendType):
    type_id = "opencode"
    display_name = "OpenCode"
    harness_name = "opencode"
    default_model = "opencode/big-pickle"
    default_batch_size = DEFAULT_OPENCODE_BATCH_SIZE
    model_help = "Runs OpenCode (opencode run) inside the isolated AI Harness container."
