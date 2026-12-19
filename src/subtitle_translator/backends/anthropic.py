"""Anthropic Claude direct API back end via the Messages API."""

import logging
import time
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Optional

import httpx

from subtitle_translator.backends.chat_completions import (
    ChatCompletionsProvider,
    priced_cost,
    retry_after_of,
)
from subtitle_translator.backends.models_dev import (
    choices_for_provider,
    context_length,
    fetch_models_dev,
    lookup_catalog_meta,
    lookup_model_pricing,
    model_prices,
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
from subtitle_translator.core.errors import (
    AuthenticationError,
    DependencyUnavailableError,
    InvalidConfigError,
    InvalidResponseError,
    ProviderTimeoutError,
    QuotaExhaustedError,
    RateLimitError,
    TranslationProviderError,
)
from subtitle_translator.core.models import TranslationConfig
from subtitle_translator.core.provider import TranslationBatch, TranslationResult
from subtitle_translator.core.settings import CoreSettings
from subtitle_translator.core.usage import reserve_request, settle_request

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_API_VERSION = "2023-06-01"
ANTHROPIC_DEFAULT_MODEL = "claude-haiku-5-5"
ANTHROPIC_DEFAULT_BATCH_SIZE = 100
ANTHROPIC_DEFAULT_PARALLEL_BATCHES = 2
ANTHROPIC_DEFAULT_MAX_TOKENS = 8192
ANTHROPIC_FALLBACK_MODELS: tuple[tuple[str, str], ...] = (
    ("claude-haiku-5-5", "Claude Haiku 5.5"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
    ("claude-opus-5-5", "Claude Opus 5.5"),
    ("claude-fable-5-2", "Claude Fable 5.2"),
)

_CREDIT_MARKERS = ("credit balance", "billing", "quota", "spend limit")


def _nonneg_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _parse_anthropic_error(response: httpx.Response) -> tuple[str | None, str]:
    try:
        body = response.json()
    except ValueError:
        body = None
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        err_type = error.get("type") if isinstance(error.get("type"), str) else None
        message = str(error.get("message") or f"HTTP {response.status_code}")[:500]
        return err_type, message
    return None, f"HTTP {response.status_code}"


def _reported_usage(data: Any) -> tuple[int | None, int | None, int | None]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from an Anthropic JSON body."""
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None, None, None
    input_tokens = _nonneg_int(usage.get("input_tokens"))
    cache_create = _nonneg_int(usage.get("cache_creation_input_tokens"))
    cache_read = _nonneg_int(usage.get("cache_read_input_tokens"))
    if input_tokens is not None or cache_create is not None or cache_read is not None:
        prompt_tokens: int | None = (input_tokens or 0) + (cache_create or 0) + (cache_read or 0)
    else:
        prompt_tokens = None
    completion_tokens = _nonneg_int(usage.get("output_tokens"))
    if prompt_tokens is None and completion_tokens is None:
        total_tokens: int | None = None
    else:
        total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
    return prompt_tokens, completion_tokens, total_tokens


class AnthropicProvider(ChatCompletionsProvider):
    """Direct Anthropic Messages API translation provider (no SDK dependency)."""

    error_label = "Claude (Anthropic)"
    debug_logger = logging.getLogger(f"{__name__}.debug")

    def __init__(
        self,
        api_key: str,
        *,
        model: str = ANTHROPIC_DEFAULT_MODEL,
        max_tokens: int = ANTHROPIC_DEFAULT_MAX_TOKENS,
        price_input: float = 0.0,
        price_output: float = 0.0,
        settings: CoreSettings | None = None,
        client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.api_key = api_key.strip()
        self.default_model = model
        self.max_output_tokens = max_tokens
        self.price_input = price_input
        self.price_output = price_output
        self.prices_requests = price_input > 0 or price_output > 0
        self.settings = settings or CoreSettings()
        self._client = client
        self._clock = clock
        self._rejected: dict[str, set[str]] = {}

    def adopt_state(self, earlier: Any) -> None:
        if isinstance(earlier, AnthropicProvider):
            self._rejected = earlier._rejected

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=ANTHROPIC_BASE_URL + "/",
                timeout=httpx.Timeout(self.settings.request_timeout),
                follow_redirects=False,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    def _headers(self, api_key: str) -> dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
            "content-type": "application/json",
        }

    def _model(self, model: str | None, config: Optional["TranslationConfig"]) -> str:
        chosen = (config.model if config and config.model else None) or model or self.default_model
        if not chosen:
            raise InvalidConfigError(
                "No model is configured",
                provider=self.provider_name,
                field_errors={"model": "required"},
            )
        return chosen

    def _payload(
        self,
        batch: TranslationBatch,
        model_id: str,
        temperature: float | None,
        config: Optional["TranslationConfig"],
    ) -> dict[str, Any]:
        system = self.build_batch_system_prompt(batch)
        raw_temp = (
            config.temperature
            if config is not None and config.temperature is not None
            else temperature
            if temperature is not None
            else self.settings.openrouter_temperature
        )
        clamped_temp = max(0.0, min(1.0, float(raw_temp)))
        max_tokens = self._effective_max_tokens(config)
        payload: dict[str, Any] = {
            "model": model_id,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [
                {"role": "user", "content": self.format_batch_input(batch)}
            ],
        }
        if "temperature" not in self._rejected.get(model_id, ()):
            payload["temperature"] = clamped_temp
        return payload

    def _effective_max_tokens(self, config: Optional["TranslationConfig"]) -> int:
        max_tokens = self.max_output_tokens
        if config is None:
            return max_tokens
        for attr in ("_max_output_tokens_cap", "_output_ceiling_override"):
            bound = getattr(config, attr, None)
            if isinstance(bound, int) and not isinstance(bound, bool) and bound > 0:
                max_tokens = min(max_tokens, bound)
        return max_tokens

    def _effective_prices(self, config: Optional["TranslationConfig"]) -> tuple[float, float]:
        override = getattr(config, "_price_override", None) if config is not None else None
        if isinstance(override, tuple) and len(override) == 2:
            return float(override[0]), float(override[1])
        return self.price_input, self.price_output

    def _worst_case(
        self, payload: dict[str, Any], config: Optional["TranslationConfig"] = None
    ) -> float:
        price_in, price_out = self._effective_prices(config)
        system_bytes = len(str(payload.get("system", "")).encode("utf-8"))
        msg_bytes = sum(
            len(str(msg.get("content", "")).encode("utf-8"))
            for msg in (payload.get("messages") or [])
            if isinstance(msg, dict)
        )
        input_cost = (system_bytes + msg_bytes + 16) * price_in / 1_000_000
        output_tokens = int(payload.get("max_tokens") or self._effective_max_tokens(config))
        output_cost = output_tokens * price_out / 1_000_000
        return input_cost + output_cost

    def _priced_cost(
        self,
        prompt: int | None,
        completion: int | None,
        total: int | None,
        config: Optional["TranslationConfig"] = None,
    ) -> float | None:
        price_in, price_out = self._effective_prices(config)
        return priced_cost(price_in, price_out, prompt, completion, total)

    def _attach_error_usage(
        self,
        error: TranslationProviderError,
        response: httpx.Response,
        config: Optional["TranslationConfig"] = None,
    ) -> None:
        try:
            body = response.json()
        except ValueError:
            return
        prompt_tokens, completion_tokens, total_tokens = _reported_usage(body)
        if total_tokens:
            error.tokens_used = total_tokens
        price_in, price_out = self._effective_prices(config)
        if (price_in > 0 or price_out > 0) and total_tokens is not None:
            cost = priced_cost(price_in, price_out, prompt_tokens, completion_tokens, total_tokens)
            if cost is not None:
                error.cost = cost
                error.billing_unknown = False

    def _classify_response(
        self,
        response: httpx.Response,
        model: str,
        config: Optional["TranslationConfig"] = None,
    ) -> TranslationProviderError:
        code = response.status_code
        err_type, message = _parse_anthropic_error(response)
        lowered = message.lower()

        if code in (401, 403) or err_type in ("authentication_error", "permission_error"):
            error: TranslationProviderError = AuthenticationError(
                f"Claude rejected the API key: {message}", provider=self.provider_name
            )
        elif code == 429 or err_type == "rate_limit_error":
            delay = retry_after_of(response)
            error = RateLimitError(
                f"Claude rate limit: {message}",
                provider=self.provider_name,
                retry_after=delay if delay is not None else 60.0,
            )
        elif code == 529 or err_type == "overloaded_error":
            delay = retry_after_of(response)
            error = DependencyUnavailableError(
                f"Claude API is overloaded: {message}",
                provider=self.provider_name,
                retry_after=delay if delay is not None else 30.0,
                status_code=529,
            )
        elif code >= 500 or err_type == "api_error":
            error = DependencyUnavailableError(
                f"Claude server error {code}: {message}",
                provider=self.provider_name,
                status_code=code,
            )
        elif code == 402 or err_type == "billing_error" or any(
            marker in lowered for marker in _CREDIT_MARKERS
        ):
            error = QuotaExhaustedError(
                f"Claude account has no credit remaining: {message}",
                provider=self.provider_name,
                status_code=code,
            )
        elif code == 404 or err_type == "not_found_error":
            error = InvalidConfigError(
                f"Claude model or endpoint not found ({model}): {message}",
                provider=self.provider_name,
                field_errors={"model": "not found"},
                status_code=404,
            )
        else:
            error = InvalidConfigError(
                f"Claude rejected the request ({code}): {message}",
                provider=self.provider_name,
                status_code=code,
            )
        self._attach_error_usage(error, response, config)
        return error

    async def translate_batch(
        self,
        batch: TranslationBatch,
        model: str | None = None,
        temperature: float | None = None,
        config_override: Optional["TranslationConfig"] = None,
    ) -> TranslationResult:
        api_key = (
            config_override.api_key.strip()
            if config_override and config_override.api_key
            else self.api_key
        )
        if not api_key:
            raise AuthenticationError("An Anthropic API key is required", provider=self.provider_name)

        model_id = self._model(model, config_override)
        payload = self._payload(batch, model_id, temperature, config_override)
        price_in, price_out = self._effective_prices(config_override)
        is_priced = price_in > 0 or price_out > 0
        for _ in range(2):
            reservation = None
            if is_priced:
                reservation = await reserve_request(
                    config_override,
                    self._worst_case(payload, config_override),
                    self.provider_name,
                    model_id,
                )

            try:
                response = await self.client.post(
                    "messages", json=payload, headers=self._headers(api_key)
                )
            except httpx.TimeoutException:
                raise ProviderTimeoutError(
                    "Claude did not answer in time", provider=self.provider_name
                ) from None
            except httpx.RequestError as error:
                raise DependencyUnavailableError(
                    f"Claude could not be reached ({type(error).__name__})",
                    provider=self.provider_name,
                    billing_unknown=not isinstance(error, httpx.ConnectError),
                ) from None

            if response.status_code == 400 and "temperature" in payload:
                _err_type, msg = _parse_anthropic_error(response)
                if "temperature" in msg.lower() or "temperature" in response.text.lower():
                    refusal = TranslationProviderError(
                        "optional field refused", provider=self.provider_name
                    )
                    self._attach_error_usage(refusal, response, config_override)
                    await settle_request(
                        config_override, reservation, refusal.tokens_used, refusal.cost
                    )
                    self._rejected.setdefault(model_id, set()).add("temperature")
                    payload.pop("temperature", None)
                    logger.info(
                        "Claude rejected temperature for %s; retrying without it", model_id
                    )
                    continue

            if response.status_code >= 400:
                raise self._classify_response(response, model_id, config_override)
            break

        try:
            data = response.json()
        except ValueError as error:
            raise InvalidResponseError(
                "Claude returned invalid JSON",
                provider=self.provider_name,
                raw_response=response.text[:1000],
                billing_unknown=is_priced,
            ) from error

        if not isinstance(data, dict):
            raise InvalidResponseError(
                f"Expected JSON object from Claude, got {type(data).__name__}",
                provider=self.provider_name,
                raw_response=str(data)[:1000],
                billing_unknown=is_priced,
            )

        prompt_tokens, completion_tokens, total_tokens = _reported_usage(data)
        cost = (
            priced_cost(price_in, price_out, prompt_tokens, completion_tokens, total_tokens)
            if is_priced
            else None
        )
        billing_unknown = is_priced and cost is None

        stop_reason = data.get("stop_reason")
        if stop_reason == "refusal":
            raise InvalidResponseError(
                "Claude refused to translate this batch",
                provider=self.provider_name,
                raw_response=str(data)[:1000],
                tokens_used=total_tokens or 0,
                cost=cost or 0.0,
                billing_unknown=billing_unknown,
            )
        if stop_reason == "max_tokens":
            logger.warning(
                "%s stopped at its %s-token output budget and the reply may be cut short. "
                "Lower the batch size or raise the output budget.",
                model_id,
                payload.get("max_tokens") or self.max_output_tokens,
            )

        blocks = data.get("content")
        text_parts = [
            block["text"]
            for block in (blocks if isinstance(blocks, list) else [])
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        content = "".join(text_parts)
        if not content.strip():
            raise InvalidResponseError(
                "Empty content in Claude response",
                provider=self.provider_name,
                raw_response=str(data)[:1000],
                tokens_used=total_tokens or 0,
                cost=cost or 0.0,
                billing_unknown=billing_unknown,
            )

        try:
            translations, note = self._parse_translations_with_note(content)
        except InvalidResponseError as error:
            error.tokens_used = total_tokens or 0
            error.cost = cost or 0.0
            error.billing_unknown = billing_unknown
            raise

        if batch.task_mode != "transform":
            self._validate_and_warn_unchanged(batch.lines, translations)
        actual_model = data.get("model") if isinstance(data.get("model"), str) else model_id
        return TranslationResult(
            translations=translations,
            model_used=actual_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost=cost,
            note=note,
            raw_response=data,
            billing_unknown=billing_unknown,
        )

    async def health_check(self) -> bool:
        if not self.api_key:
            return False
        try:
            response = await self.client.get("models", headers=self._headers(self.api_key))
            return response.status_code // 100 == 2
        except httpx.HTTPError:
            return False

    async def get_available_models(self) -> list[dict[str, str]]:
        if not self.api_key:
            raise AuthenticationError(
                "Add an Anthropic API key to list models", provider=self.provider_name
            )
        response = await self.client.get("models", headers=self._headers(self.api_key))
        if response.status_code >= 400:
            raise self._classify_response(response, "")
        try:
            body = response.json()
        except ValueError:
            body = None
        items = body.get("data") if isinstance(body, dict) else None
        models: list[dict[str, str]] = []
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                models.append(
                    {"id": item["id"], "name": str(item.get("display_name") or item["id"])}
                )
        return models


def _int_field(
    settings: Mapping[str, Any],
    key: str,
    label: str,
    default: int,
    low: int,
    high: int,
    errors: dict[str, str],
) -> int | None:
    value = settings.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        errors[key] = f"{label} is a whole number from {low} to {high}"
        return None
    return value


def _price_field(
    settings: Mapping[str, Any], key: str, label: str, errors: dict[str, str]
) -> float | None:
    value = settings.get(key, 0.0)
    try:
        price = float(value)
        if isinstance(value, bool) or not 0 <= price <= 100000:
            raise ValueError
        return price
    except (TypeError, ValueError):
        errors[key] = f"{label} is a number from 0 to 100000"
        return None


class AnthropicBackendType(BackendType):
    """Configuration, validation, and connection factory for direct Anthropic Claude usage."""

    type_id = "anthropic"
    display_name = "Claude (Anthropic)"
    endpoints = ("api.anthropic.com", "models.dev")

    def __init__(
        self, transport: httpx.AsyncBaseTransport | None = None, clock: Callable[[], float] = time.time
    ) -> None:
        self._transport = transport
        self._clock = clock

    def fields(self) -> list[SettingField]:
        return [
            SettingField(
                "api_key",
                FieldType.SECRET,
                "API key",
                required=True,
                help_url="https://console.anthropic.com/settings/keys",
            ),
            SettingField(
                "model",
                FieldType.LIVE_CHOICE,
                "Model",
                default=ANTHROPIC_DEFAULT_MODEL,
            ),
            SettingField(
                "temperature",
                FieldType.NUMBER,
                "Temperature",
                default=0.3,
                minimum=0,
                maximum=1,
            ),
            SettingField(
                "batch_size",
                FieldType.INTEGER,
                "Lines per request",
                default=ANTHROPIC_DEFAULT_BATCH_SIZE,
                minimum=10,
                maximum=300,
            ),
            SettingField(
                "parallel_batches",
                FieldType.INTEGER,
                "Requests in parallel",
                default=ANTHROPIC_DEFAULT_PARALLEL_BATCHES,
                minimum=1,
                maximum=10,
            ),
            SettingField(
                "max_tokens",
                FieldType.INTEGER,
                "Output budget per request",
                default=ANTHROPIC_DEFAULT_MAX_TOKENS,
                minimum=256,
                maximum=128000,
            ),
            SettingField(
                "price_input_per_million",
                FieldType.NUMBER,
                "Input price (USD per 1M tokens)",
                default=0.0,
                minimum=0,
                maximum=100000,
                help="Optional. Set input and output prices so the budget tracks each call.",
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
        api_key = str(secrets.get("api_key") or "").strip()
        if not api_key:
            errors["api_key"] = "API key is required"

        model = str(settings.get("model") or ANTHROPIC_DEFAULT_MODEL).strip()
        if not model:
            errors["model"] = "Pick or type a Claude model"
        patch: dict[str, Any] = {"model": model}

        raw_temp = settings.get("temperature", 0.3)
        try:
            temperature = float(raw_temp)
            if isinstance(raw_temp, bool) or not 0 <= temperature <= 1:
                raise ValueError
            patch["temperature"] = temperature
        except (TypeError, ValueError):
            errors["temperature"] = "Temperature is a number from 0 to 1"

        for key, label, default, low, high in (
            ("batch_size", "Lines per request", ANTHROPIC_DEFAULT_BATCH_SIZE, 10, 300),
            ("parallel_batches", "Requests in parallel", ANTHROPIC_DEFAULT_PARALLEL_BATCHES, 1, 10),
            ("max_tokens", "Output budget per request", ANTHROPIC_DEFAULT_MAX_TOKENS, 256, 128000),
        ):
            parsed_int = _int_field(settings, key, label, default, low, high, errors)
            if parsed_int is not None:
                patch[key] = parsed_int

        for key, label in (
            ("price_input_per_million", "Input price"),
            ("price_output_per_million", "Output price"),
        ):
            parsed_price = _price_field(settings, key, label, errors)
            if parsed_price is not None:
                patch[key] = parsed_price

        return Validation(patch=patch, errors=errors)

    def _client(self, base: CoreSettings) -> httpx.AsyncClient | None:
        if self._transport is None:
            return None
        return httpx.AsyncClient(
            transport=self._transport,
            base_url=ANTHROPIC_BASE_URL + "/",
            timeout=httpx.Timeout(base.request_timeout),
        )

    def _provider(
        self, api_key: str, settings: Mapping[str, Any], base: CoreSettings
    ) -> AnthropicProvider:
        return AnthropicProvider(
            api_key,
            model=str(settings.get("model") or ANTHROPIC_DEFAULT_MODEL),
            max_tokens=int(settings.get("max_tokens", ANTHROPIC_DEFAULT_MAX_TOKENS)),
            price_input=float(settings.get("price_input_per_million", 0.0)),
            price_output=float(settings.get("price_output_per_million", 0.0)),
            settings=base,
            client=self._client(base),
            clock=self._clock,
        )

    def open(
        self, connection: Connection, base: CoreSettings, context: BackendContext
    ) -> OpenedBackend:
        checked = self.validate(connection.settings, connection.secrets)
        if not checked.ok:
            raise InvalidConfigError(
                "The Claude connection is not complete",
                provider=self.type_id,
                field_errors=checked.errors,
            )
        settings = checked.patch
        timeout = request_timeout_of(connection.settings)
        if timeout is not None:
            base = base.model_copy(update={"request_timeout": timeout})
        api_key = str(connection.secrets.get("api_key") or "").strip()
        config = TranslationConfig(
            model=settings["model"],
            temperature=settings["temperature"],
            parallelBatches=settings["parallel_batches"],
            requestTimeout=timeout,
        )
        return OpenedBackend(
            self._provider(api_key, settings, base),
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
        inp, outp, out_limit = await lookup_model_pricing(
            "anthropic", normalized, self._transport, self._clock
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

    async def resolve_model_pricing(
        self,
        model: str,
        settings: Mapping[str, Any],
        context: BackendContext,
        *,
        default_price_input: float = 0.0,
        default_price_output: float = 0.0,
    ) -> tuple[float, float] | None:
        inp, outp, _ = await lookup_model_pricing(
            "anthropic", model, self._transport, self._clock
        )
        if inp is not None and outp is not None:
            return inp, outp
        return None

    async def options(
        self,
        field: str,
        settings: Mapping[str, Any],
        secrets: Mapping[str, Any],
        context: BackendContext,
    ) -> list[Choice]:
        if field != "model":
            return []
        catalog = await fetch_models_dev(self._transport, self._clock)
        api_key = str(secrets.get("api_key") or "").strip()
        if not api_key:
            choices = choices_for_provider(catalog, "anthropic")
            return choices or [Choice(mid, label) for mid, label in ANTHROPIC_FALLBACK_MODELS]
        base = CoreSettings(request_timeout=15.0)
        provider = self._provider(api_key, settings, base)
        try:
            models = await provider.get_available_models()
        finally:
            await provider.close()
        choices = []
        for item in models:
            mid = item["id"]
            meta = lookup_catalog_meta(catalog, "anthropic", mid)
            inp, outp = model_prices(meta) if meta is not None else (None, None)
            ctx = context_length(meta) if meta is not None else None
            choices.append(
                Choice(
                    mid,
                    item["name"],
                    prompt_price=inp,
                    completion_price=outp,
                    context_length=ctx,
                )
            )
        return choices
