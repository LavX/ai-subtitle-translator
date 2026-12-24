"""The OpenAI-compatible back end: the OpenAI API, LM Studio, Ollama or any other server that
speaks chat completions.

One back-end type. A connection picks a preset, which fills its server address (the address
stays editable) and carries what that server expects: the name of the output limit, a
temperature that is dropped when a model refuses one, and how JSON mode is asked for. The
presets live here, so nothing they change reaches the Gemini back end on the shared client.
"""

import ipaddress
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from subtitle_translator.backends.chat_completions import retry_after_of
from subtitle_translator.backends.models_dev import (
    choices_for_provider,
    enrich_live_models,
    fetch_models_dev,
    lookup_model_pricing,
)
from subtitle_translator.backends.openai_compat import OpenAICompatProvider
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
from subtitle_translator.core.errors import (
    AuthenticationError,
    InvalidConfigError,
    QuotaExhaustedError,
    RateLimitError,
    TranslationProviderError,
)
from subtitle_translator.core.models import TranslationConfig
from subtitle_translator.core.settings import CoreSettings

# LM Studio documents structured output only through a JSON schema. The schema is the shape the
# prompt asks for; a server that refuses it has response_format dropped for that model.
TRANSLATIONS_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "translations",
        "schema": {
            "type": "object",
            "properties": {
                "translations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"index": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["index", "content"],
                    },
                }
            },
            "required": ["translations"],
        },
    },
}


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    base_url: str
    output_limit: str = "max_tokens"
    relaxable: tuple[str, ...] = ()
    response_format: Mapping[str, Any] | None = field(default=None, hash=False)
    parallel_batches: int = 1
    models_dev_id: str | None = None
    requires_price: bool = False


PRESETS = {
    # OpenAI wants max_completion_tokens, and its reasoning models accept only the default
    # temperature.
    "openai": Preset(
        "openai",
        "OpenAI",
        "https://api.openai.com/v1",
        output_limit="max_completion_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="openai",
        requires_price=True,
    ),
    "deepseek": Preset(
        "deepseek",
        "DeepSeek",
        "https://api.deepseek.com",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="deepseek",
    ),
    "groq": Preset(
        "groq",
        "Groq",
        "https://api.groq.com/openai/v1",
        output_limit="max_completion_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="groq",
    ),
    "mistral": Preset(
        "mistral",
        "Mistral",
        "https://api.mistral.ai/v1",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="mistral",
    ),
    "xai": Preset(
        "xai",
        "xAI (Grok)",
        "https://api.x.ai/v1",
        output_limit="max_completion_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="xai",
    ),
    "together": Preset(
        "together",
        "Together AI",
        "https://api.together.ai/v1",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="togetherai",
    ),
    "fireworks": Preset(
        "fireworks",
        "Fireworks AI",
        "https://api.fireworks.ai/inference/v1",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="fireworks-ai",
    ),
    "cerebras": Preset(
        "cerebras",
        "Cerebras",
        "https://api.cerebras.ai/v1",
        output_limit="max_completion_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="cerebras",
    ),
    "moonshot": Preset(
        "moonshot",
        "Moonshot AI (Kimi)",
        "https://api.moonshot.ai/v1",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="moonshotai",
    ),
    "alibaba": Preset(
        "alibaba",
        "Alibaba Cloud (Qwen)",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="alibaba",
    ),
    "zai": Preset(
        "zai",
        "Z.ai (GLM)",
        "https://api.z.ai/api/paas/v4",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="zai",
    ),
    "deepinfra": Preset(
        "deepinfra",
        "DeepInfra",
        "https://api.deepinfra.com/v1/openai",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="deepinfra",
    ),
    "sambanova": Preset(
        "sambanova",
        "SambaNova",
        "https://api.sambanova.ai/v1",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="sambanova",
    ),
    "nvidia": Preset(
        "nvidia",
        "NVIDIA NIM",
        "https://integrate.api.nvidia.com/v1",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="nvidia",
    ),
    "huggingface": Preset(
        "huggingface",
        "Hugging Face",
        "https://router.huggingface.co/v1",
        output_limit="max_tokens",
        relaxable=("temperature",),
        parallel_batches=4,
        models_dev_id="huggingface",
    ),
    "lmstudio": Preset(
        "lmstudio", "LM Studio", "http://localhost:1234/v1", response_format=TRANSLATIONS_SCHEMA
    ),
    "ollama": Preset("ollama", "Ollama", "http://localhost:11434/v1"),
    "llamacpp": Preset("llamacpp", "llama.cpp", "http://localhost:8080/v1"),
    "vllm": Preset("vllm", "vLLM", "http://localhost:8000/v1"),
    "custom": Preset("custom", "OpenAI-compatible server", ""),
}
DEFAULT_PRESET = "custom"
DEFAULT_BATCH_SIZE = 100
DEFAULT_MAX_TOKENS = 8000
_LOCAL_PRESETS = frozenset({"lmstudio", "ollama", "llamacpp", "vllm"})
_LOCAL_IP_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)
_DNS_LABEL_RE = re.compile(r"\A[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z", re.ASCII)


def _is_local_base_url(url: str) -> bool:
    """True only when url is a valid http(s) endpoint on RFC 6761 localhost, loopback, link-local,
    RFC 1918, or RFC 4193 ULA space."""
    if not isinstance(url, str) or not url:
        return False
    if any(ord(ch) <= 0x20 or 0x7F <= ord(ch) <= 0x9F or ch.isspace() for ch in url):
        return False
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        return False
    raw_host = parts.hostname.lower()
    host = raw_host[:-1] if raw_host.endswith(".") else raw_host
    if not host:
        return False
    if host == "localhost":
        return True
    if host.endswith(".localhost"):
        labels = host.split(".")
        if "" in labels or len(host) > 253:
            return False
        return all(_DNS_LABEL_RE.match(label) is not None for label in labels)
    if raw_host.endswith("."):
        return False
    try:
        address = ipaddress.ip_address(raw_host)
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    if mapped is not None:
        address = mapped
    return (
        address.is_loopback
        or address.is_link_local
        or any(address in network for network in _LOCAL_IP_NETWORKS)
    )


def _base_url(value: Any) -> tuple[str, str | None]:
    """The address normalized, and what is wrong with it, if anything."""
    text = str(value or "").strip().rstrip("/")
    if not text:
        return "", "Enter the server's address, such as http://192.168.1.10:1234/v1"
    try:
        parts = urlsplit(text)
        parts.port  # noqa: B018 - raises ValueError for a port that is not a number
    except ValueError:
        return text, "This is not a valid address"
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return text, "Use an http:// or https:// address"
    if parts.username or parts.password or parts.query or parts.fragment:
        return text, "The address takes no user name, password or query; put a key in the API key field"
    return text, None


def _error_object(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else {}


def _insufficient_quota(response: httpx.Response) -> bool:
    error = _error_object(response)
    return "insufficient_quota" in (str(error.get("code")), str(error.get("type")))


def _rate_limited(response: httpx.Response) -> bool:
    error = _error_object(response)
    text = " ".join(str(error.get(key) or "") for key in ("code", "type", "message")).lower()
    return "rate_limit" in text or "rate limit" in text


class OpenAICompatibleServerProvider(OpenAICompatProvider):
    """The client with one preset's request details."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        *,
        preset: Preset,
        model: str,
        max_output_tokens: int = DEFAULT_MAX_TOKENS,
        price_input: float = 0.0,
        price_output: float = 0.0,
        settings: CoreSettings | None = None,
        client: httpx.AsyncClient | None = None,
        catalog_transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
        name: str = "openai_compatible",
    ) -> None:
        super().__init__(
            base_url,
            [api_key] if api_key else [],
            default_model=model,
            settings=settings,
            client=client,
            name=name,
            clock=clock,
            price_input=price_input,
            price_output=price_output,
        )
        self.preset = preset
        self.error_label = preset.label
        self.OPTIONAL_FIELDS = {
            **OpenAICompatProvider.OPTIONAL_FIELDS,
            **{name: (name,) for name in preset.relaxable},
        }
        self.max_output_tokens = max_output_tokens
        if catalog_transport is None and client is not None:
            client_transport = getattr(client, "_transport", None)
            if client_transport is not None and not isinstance(
                client_transport, httpx.AsyncHTTPTransport
            ):
                catalog_transport = client_transport
        self._catalog_transport = catalog_transport
        self._rejected: dict[str, set[str]] = {}

    def adopt_state(self, earlier) -> None:
        super().adopt_state(earlier)
        if isinstance(earlier, OpenAICompatibleServerProvider):
            self._rejected = earlier._rejected

    async def _resolve_output_ceiling(self, model: str) -> int | None:
        if self.preset.models_dev_id is None:
            return None
        _, _, out_limit = await lookup_model_pricing(
            self.preset.models_dev_id, model, self._catalog_transport, self._clock
        )
        return out_limit

    def _extra_payload(self, model: str, config) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self.preset.response_format is not None:
            extra["response_format"] = dict(self.preset.response_format)
        cap = getattr(config, "_max_output_tokens_cap", None) if config is not None else None
        if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0:
            limit = min(self.max_output_tokens, cap) if self.max_output_tokens > 0 else cap
        else:
            limit = self.max_output_tokens
        if limit > 0:
            override_ceiling = (
                getattr(config, "_output_ceiling_override", None) if config is not None else None
            )
            if (
                isinstance(override_ceiling, int)
                and not isinstance(override_ceiling, bool)
                and override_ceiling > 0
            ):
                limit = min(limit, override_ceiling)
            extra[self.preset.output_limit] = limit
        return extra

    def _payload(self, batch, model, temperature, config) -> dict[str, Any]:
        payload = super()._payload(batch, model, temperature, config)
        for name in self._rejected.get(model, ()):
            payload.pop(name, None)
        return payload

    def _note_rejected(self, model: str, field: str) -> None:
        # Remembered per model, so a server that refuses a field costs one extra request per
        # model, not one per batch.
        self._rejected.setdefault(model, set()).add(field)

    def classify(self, response: httpx.Response, model: str) -> TranslationProviderError | None:
        code = response.status_code
        # A 403 can also mean a limit, which passes; a refusal of the key is a rejection, and a
        # rejected key is not tried again for a while.
        if code == 403 and not _insufficient_quota(response) and not _rate_limited(response):
            return AuthenticationError(
                f"{self.error_label} refused the request (403)", provider=self._name
            )
        if code == 403 and _rate_limited(response) and not _insufficient_quota(response):
            return RateLimitError(
                f"{self.error_label} says the rate limit was reached",
                provider=self._name,
                retry_after=retry_after_of(response),
            )
        if code in (403, 429) and _insufficient_quota(response):
            return QuotaExhaustedError(
                f"{self.error_label} says the account has no quota left",
                provider=self._name,
                status_code=code,
            )
        return None


class OpenAICompatibleBackendType(BackendType):
    type_id = "openai_compatible"
    display_name = "OpenAI-compatible server"
    # The user chooses or edits the server address per connection; only the model catalog host is fixed.
    endpoints = ("models.dev",)

    def __init__(
        self, transport: httpx.AsyncBaseTransport | None = None, clock: Callable[[], float] = time.time
    ):
        self._transport = transport
        self._clock = clock

    def fields(self) -> list[SettingField]:
        return [
            SettingField(
                "preset",
                FieldType.CHOICE,
                "Server",
                default=DEFAULT_PRESET,
                choices=tuple(
                    Choice(
                        p.id,
                        p.label if p.id != "custom" else "Custom",
                        fills={"base_url": p.base_url, "parallel_batches": p.parallel_batches},
                    )
                    for p in PRESETS.values()
                ),
                help="Fills in the address and the request details that server expects.",
            ),
            SettingField(
                "base_url",
                FieldType.TEXT,
                "Server address",
                required=True,
                destination=True,
                help="Inside a container, localhost is the container itself: for a server on your "
                "machine use its LAN address or host.docker.internal. Under a spend cap, local "
                "presets reached via Docker Compose or LAN hostnames require localhost or an "
                "explicit local IP literal for automatic zero-cost model overrides; otherwise "
                "use the configured model with explicit prices.",
            ),
            SettingField(
                "api_key",
                FieldType.SECRET,
                "API key",
                help="Required for cloud providers. Local servers such as LM Studio, Ollama, llama.cpp and vLLM usually need none.",
            ),
            SettingField(
                "model",
                FieldType.LIVE_CHOICE,
                "Model",
                required=True,
                help="Pick a model from the list, or type its id.",
            ),
            SettingField(
                "temperature", FieldType.NUMBER, "Temperature", default=0.3, minimum=0, maximum=2
            ),
            SettingField(
                "batch_size",
                FieldType.INTEGER,
                "Lines per request",
                default=DEFAULT_BATCH_SIZE,
                minimum=10,
                maximum=500,
                help="Local models often have a small context window: lower this if replies come back cut short.",
            ),
            SettingField(
                "parallel_batches",
                FieldType.INTEGER,
                "Requests in parallel",
                default=1,
                minimum=1,
                maximum=10,
                help="Cloud providers handle several requests at once; local servers usually answer one at a time.",
            ),
            SettingField(
                "max_tokens",
                FieldType.INTEGER,
                "Output budget per request",
                default=DEFAULT_MAX_TOKENS,
                minimum=0,
                maximum=200000,
                help="0 sends no budget.",
            ),
            SettingField(
                "price_input_per_million",
                FieldType.NUMBER,
                "Input price (USD per 1M tokens)",
                default=0.0,
                minimum=0,
                maximum=100000,
                help="0 for a free or local server. A set price makes the budget hold each request's worst case.",
            ),
            SettingField(
                "price_output_per_million",
                FieldType.NUMBER,
                "Output price (USD per 1M tokens)",
                default=0.0,
                minimum=0,
                maximum=100000,
            ),
        ]

    def validate(self, settings: Mapping[str, Any], secrets: Mapping[str, Any]) -> Validation:
        errors: dict[str, str] = {}
        preset = PRESETS.get(str(settings.get("preset") or DEFAULT_PRESET))
        if preset is None:
            errors["preset"] = f"Choose one of {', '.join(PRESETS)}"
            preset = PRESETS[DEFAULT_PRESET]
        base_url, problem = _base_url(settings.get("base_url") or preset.base_url)
        if problem:
            errors["base_url"] = problem
        model = str(settings.get("model") or "").strip()
        if not model:
            errors["model"] = "Pick or type a model"
        patch: dict[str, Any] = {"preset": preset.id, "base_url": base_url, "model": model}
        try:
            temperature = float(settings.get("temperature", 0.3))
            if not 0 <= temperature <= 2:
                raise ValueError
            patch["temperature"] = temperature
        except (TypeError, ValueError):
            errors["temperature"] = "Temperature is a number from 0 to 2"
        for key, label, default, low, high in (
            ("batch_size", "Lines per request", DEFAULT_BATCH_SIZE, 10, 500),
            ("parallel_batches", "Requests in parallel", preset.parallel_batches, 1, 10),
            ("max_tokens", "Output budget", DEFAULT_MAX_TOKENS, 0, 200000),
        ):
            value = settings.get(key, default)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                errors[key] = f"{label} is a whole number from {low} to {high}"
            else:
                patch[key] = value
        for key, label in (("price_input_per_million", "Input price"), ("price_output_per_million", "Output price")):
            value = settings.get(key, 0.0)
            try:
                price = float(value)
                if isinstance(value, bool) or not 0 <= price <= 100000:
                    raise ValueError
                patch[key] = price
            except (TypeError, ValueError):
                errors[key] = f"{label} is a number from 0 to 100000"
        if preset.requires_price and not (
            patch.get("price_input_per_million") or patch.get("price_output_per_million")
        ):
            errors["price_input_per_million"] = "The OpenAI preset needs its prices so the budget can hold each call"
        return Validation(patch=patch, errors=errors)

    def _client(self, base: CoreSettings, base_url: str) -> httpx.AsyncClient | None:
        if self._transport is None:
            return None
        return httpx.AsyncClient(
            transport=self._transport,
            base_url=base_url + "/",
            timeout=httpx.Timeout(base.request_timeout),
        )

    def _provider(
        self, settings: Mapping[str, Any], api_key: str | None, base: CoreSettings
    ) -> OpenAICompatibleServerProvider:
        return OpenAICompatibleServerProvider(
            settings["base_url"],
            api_key,
            preset=PRESETS[settings["preset"]],
            model=settings.get("model", ""),
            max_output_tokens=settings.get("max_tokens", DEFAULT_MAX_TOKENS),
            price_input=float(settings.get("price_input_per_million", 0.0)),
            price_output=float(settings.get("price_output_per_million", 0.0)),
            settings=base,
            client=self._client(base, settings["base_url"]),
            catalog_transport=self._transport,
            clock=self._clock,
        )

    def open(
        self, connection: Connection, base: CoreSettings, context: BackendContext
    ) -> OpenedBackend:
        checked = self.validate(connection.settings, connection.secrets)
        if not checked.ok:
            raise InvalidConfigError(
                "The OpenAI-compatible connection is not complete",
                provider=self.type_id,
                field_errors=checked.errors,
            )
        settings = checked.patch
        timeout = request_timeout_of(connection.settings)
        if timeout is not None:
            # The request's own timeout bounds the HTTP call and the batch alike.
            base = base.model_copy(update={"request_timeout": timeout})
        api_key = str(connection.secrets.get("api_key") or "").strip() or None
        config = TranslationConfig(
            model=settings["model"],
            temperature=settings["temperature"],
            parallelBatches=settings["parallel_batches"],
            requestTimeout=timeout,
        )
        return OpenedBackend(
            self._provider(settings, api_key, base),
            base,
            config,
            settings["model"],
            settings["batch_size"],
        )

    async def resolve_model_override(
        self,
        connection: Connection,
        opened: OpenedBackend,
        model_override: str,
        *,
        require_pricing: bool,
    ) -> ModelOverride:
        normalized = clean_model_override(model_override, provider=self.type_id)
        if normalized == opened.model:
            return ModelOverride(model=normalized, changed=False, pricing_known=True)
        preset = PRESETS.get(
            str(connection.settings.get("preset") or DEFAULT_PRESET), PRESETS[DEFAULT_PRESET]
        )
        if preset.models_dev_id is not None:
            inp, outp, out_limit = await lookup_model_pricing(
                preset.models_dev_id, normalized, self._transport, self._clock
            )
            if inp is not None and outp is not None:
                return ModelOverride(
                    model=normalized,
                    changed=True,
                    price_input=inp,
                    price_output=outp,
                    output_ceiling=out_limit,
                    pricing_known=True,
                )
            return ModelOverride(
                model=normalized,
                changed=True,
                price_input=0.0,
                price_output=0.0,
                pricing_known=False,
            )
        raw_base_url = connection.settings.get("base_url")
        base_url = preset.base_url if raw_base_url in (None, "") else raw_base_url
        price_in = float(getattr(opened.provider, "price_input", 0.0) or 0.0)
        price_out = float(getattr(opened.provider, "price_output", 0.0) or 0.0)
        if (
            preset.id in _LOCAL_PRESETS
            and price_in == 0.0
            and price_out == 0.0
            and _is_local_base_url(base_url)
        ):
            return ModelOverride(
                model=normalized,
                changed=True,
                price_input=0.0,
                price_output=0.0,
                pricing_known=True,
            )
        return ModelOverride(
            model=normalized,
            changed=True,
            price_input=0.0,
            price_output=0.0,
            pricing_known=False,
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
        preset_key = str(settings.get("preset") or DEFAULT_PRESET).strip().lower()
        preset = PRESETS.get(preset_key, PRESETS[DEFAULT_PRESET])
        if preset.models_dev_id is not None:
            inp, outp, _ = await lookup_model_pricing(
                preset.models_dev_id, model, self._transport, self._clock
            )
            if inp is not None and outp is not None:
                return inp, outp
            return None
        raw_base_url = settings.get("base_url")
        base_url = preset.base_url if raw_base_url in (None, "") else raw_base_url
        if (
            preset.id in _LOCAL_PRESETS
            and default_price_input == 0.0
            and default_price_output == 0.0
            and _is_local_base_url(base_url)
        ):
            return 0.0, 0.0
        return None

    async def options(self, field, settings, secrets, context) -> list[Choice]:
        """The models the server lists, or the models.dev catalog for cloud presets."""
        if field != "model":
            return []
        preset = PRESETS.get(str(settings.get("preset") or DEFAULT_PRESET), PRESETS[DEFAULT_PRESET])
        base_url, problem = _base_url(settings.get("base_url") or preset.base_url)
        if problem:
            return []
        api_key = str(secrets.get("api_key") or "").strip() or None
        catalog = (
            await fetch_models_dev(self._transport, self._clock)
            if preset.models_dev_id is not None
            else None
        )
        should_query_live = (
            preset.models_dev_id is None
            or api_key is not None
            or base_url.rstrip("/") != preset.base_url.rstrip("/")
        )
        models: list[dict[str, Any]] = []
        if should_query_live:
            base = CoreSettings(request_timeout=15.0)
            provider = self._provider(
                {"preset": preset.id, "base_url": base_url}, api_key, base
            )
            try:
                models = await provider.get_available_models()
            except (TranslationProviderError, httpx.HTTPError, ValueError):
                models = []
            finally:
                await provider.close()
        if preset.models_dev_id is not None:
            if models:
                return enrich_live_models(models, catalog, preset.models_dev_id)
            return choices_for_provider(catalog, preset.models_dev_id)
        return [Choice(item["id"], item["name"]) for item in models]
