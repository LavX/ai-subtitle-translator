"""Any endpoint that speaks OpenAI chat completions. The Gemini back end (on Gemini's OpenAI
surface) and the OpenAI-compatible back end for OpenAI, LM Studio, Ollama and any other server
are both built on it; neither one's request details reach the other."""

import logging
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Optional

import httpx

from subtitle_translator.backends.chat_completions import ChatCompletionsProvider, priced_cost
from subtitle_translator.backends.keyring import KeyRing, KeyState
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
from subtitle_translator.core.provider import TranslationBatch, TranslationResult
from subtitle_translator.core.settings import CoreSettings
from subtitle_translator.core.usage import reserve_request, settle_request

if TYPE_CHECKING:
    from subtitle_translator.core.models import TranslationConfig

logger = logging.getLogger(__name__)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


class OpenAICompatProvider(ChatCompletionsProvider):
    error_label = "Endpoint"
    debug_logger = logging.getLogger(f"{__name__}.debug")
    OPTIONAL_FIELDS: dict[str, tuple[str, ...]] = {"response_format": ("response_format", "json")}

    def __init__(
        self,
        base_url: str,
        api_keys: Sequence[str] = (),
        *,
        key_groups: Sequence[str | None] = (),
        default_model: str | None = None,
        settings: CoreSettings | None = None,
        key_cooldown_seconds: float = 60.0,
        client: httpx.AsyncClient | None = None,
        name: str = "openai_compat",
        clock: Callable[[], float] = time.time,
        price_input: float = 0.0,
        price_output: float = 0.0,
    ) -> None:
        self.settings = settings or CoreSettings()
        self.base_url = base_url.rstrip("/")
        self.keys = KeyRing(api_keys, key_groups, clock=clock)
        self.default_model = default_model
        self._cooldown = key_cooldown_seconds
        self._client = client
        self._name = name
        self._clock = clock
        self.price_input = price_input
        self.price_output = price_output
        self.prices_requests = price_input > 0 or price_output > 0
        self._resolved_output_ceilings: dict[str, int] = {}

    def adopt_state(self, earlier) -> None:
        if isinstance(earlier, OpenAICompatProvider):
            if len(earlier.keys) == len(self.keys):
                self.keys = earlier.keys
            self._resolved_output_ceilings = dict(earlier._resolved_output_ceilings)
    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url + "/",
                timeout=httpx.Timeout(self.settings.request_timeout),
                follow_redirects=False,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    def _model(self, model: str | None, config: Optional["TranslationConfig"]) -> str:
        chosen = (config.model if config and config.model else None) or model or self.default_model
        if not chosen:
            raise InvalidConfigError(
                "No model is configured", provider=self._name, field_errors={"model": "required"}
            )
        return chosen

    def _extra_payload(self, model: str, config: Optional["TranslationConfig"]) -> dict[str, Any]:
        return {}

    def classify(self, response: httpx.Response, model: str) -> TranslationProviderError | None:
        return None

    def _note_rejected(self, model: str, field: str) -> None:
        """A server refused an optional field for this model. The client drops it for the rest of
        this request only; a subclass may remember it for later requests of the model."""

    def _payload(self, batch, model, temperature, config) -> dict[str, Any]:
        system = self.build_batch_system_prompt(batch)
        temp = (
            config.temperature
            if config is not None and config.temperature is not None
            else temperature
            if temperature is not None
            else self.settings.openrouter_temperature
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": self.format_batch_input(batch)},
            ],
            "temperature": temp,
            "response_format": {"type": "json_object"},
        }
        payload.update(self._extra_payload(model, config))
        return payload

    def _effective_prices(self, config: Optional["TranslationConfig"]) -> tuple[float, float]:
        override = getattr(config, "_price_override", None) if config is not None else None
        if isinstance(override, tuple) and len(override) == 2:
            return float(override[0]), float(override[1])
        return self.price_input, self.price_output

    async def _resolve_output_ceiling(self, model: str) -> int | None:
        """Resolve an output ceiling asynchronously when no request limit or static ceiling applies."""
        return None

    def _effective_output_limit(
        self, configured_limit: int, config: Optional["TranslationConfig"]
    ) -> int | None:
        cap = (
            _positive_int(getattr(config, "_max_output_tokens_cap", None))
            if config is not None
            else None
        )
        if cap is not None:
            limit = min(configured_limit, cap) if configured_limit > 0 else cap
        else:
            limit = configured_limit
        if limit <= 0:
            return None
        override_ceiling = (
            _positive_int(getattr(config, "_output_ceiling_override", None))
            if config is not None
            else None
        )
        if override_ceiling is not None:
            limit = min(limit, override_ceiling)
        return limit

    def _output_limit(self, model: str, payload: dict[str, Any]) -> int | None:
        """The request's own output limit, or the model's ceiling when it carries none."""
        for key in ("max_tokens", "max_completion_tokens"):
            value = _positive_int(payload.get(key))
            if value is not None:
                return value
        ceiling = _positive_int(self._output_ceiling(model))
        if ceiling is not None:
            return ceiling
        return self._resolved_output_ceilings.get(model)

    def _worst_case(
        self, model: str, payload: dict[str, Any], config: Optional["TranslationConfig"]
    ) -> float:
        """What this request may cost at most, from the configured prices.

        An output price with no output limit leaves the bound unknown. A request with a budget
        is refused rather than sent unbounded; without a budget it goes out as before.
        """
        price_in, price_out = self._effective_prices(config)
        request_limit = next(
            (
                v
                for key in ("max_tokens", "max_completion_tokens")
                if (v := _positive_int(payload.get(key))) is not None
            ),
            None,
        )
        override_ceiling = (
            _positive_int(getattr(config, "_output_ceiling_override", None))
            if config is not None
            else None
        )
        if request_limit is None and override_ceiling is not None:
            limit: int | None = override_ceiling
        else:
            limit = self._output_limit(model, payload)
        meter = getattr(config, "_usage_meter", None)
        if limit is None and price_out > 0 and meter is not None and meter.budget is not None:
            is_override = bool(
                getattr(config, "_require_known_price", False)
                or getattr(config, "_price_override", None) is not None
            )
            raise InvalidConfigError(
                "This connection prices output tokens but the request carries no output limit",
                provider=self._name,
                field_errors={
                    "max_tokens": "Set an output budget, or pick a model with a known output ceiling"
                },
                reason="unknown_model_pricing" if is_override else None,
            )
        messages = payload.get("messages") or []
        input_tokens = sum(
            len(str(message.get("content", "")).encode("utf-8"))
            for message in messages
            if isinstance(message, dict)
        )
        worst_case = (input_tokens + 16) * price_in / 1e6
        if limit is not None:
            worst_case += limit * price_out / 1e6
        return worst_case

    def _priced_cost(
        self,
        prompt: int | None,
        completion: int | None,
        total: int | None,
        config: Optional["TranslationConfig"] = None,
    ) -> float | None:
        price_in, price_out = self._effective_prices(config)
        return priced_cost(price_in, price_out, prompt, completion, total)

    def _attach_usage(
        self,
        error: TranslationProviderError,
        response: httpx.Response,
        config: Optional["TranslationConfig"] = None,
    ) -> None:
        """Put the usage a reply reports on the error made from it, priced like any other."""
        tokens, cost = self._reported_usage(response)
        if tokens and not error.tokens_used:
            error.tokens_used = tokens
        if cost and not error.cost:
            error.cost = cost
        self._price_error(error, config)

    def _price_error(
        self,
        error: TranslationProviderError,
        config: Optional["TranslationConfig"] = None,
    ) -> None:
        price_in, price_out = self._effective_prices(config)
        if not (price_in > 0 or price_out > 0):
            return
        cost = priced_cost(price_in, price_out, None, None, error.tokens_used)
        if cost is not None:
            error.cost = cost
            # The reported tokens put a charge on the call, so its hold is settled with it.
            error.billing_unknown = False

    def _no_key_left(self, model: str) -> TranslationProviderError:
        if self.keys.all_invalid():
            return AuthenticationError(
                f"Every {self.error_label} key was rejected", provider=self._name
            )
        wait = self.keys.wait(model)
        if wait is not None and wait[0] is KeyState.EXHAUSTED:
            return QuotaExhaustedError(
                f"Every {self.error_label} key has used its quota for {model}",
                provider=self._name,
                retry_after=max(0.0, wait[1]),
            )
        return RateLimitError(
            f"Every {self.error_label} key is rate limited for {model}",
            provider=self._name,
            retry_after=max(0.0, wait[1]) if wait is not None else self._cooldown,
        )

    @staticmethod
    async def _release_unbilled(config, reservation, error: TranslationProviderError) -> None:
        """Close the hold of a request the next key replaces, so two are never held at once.
        What the rejection reported as charged is settled with it; one that may have been
        billed without saying so keeps its hold."""
        if not error.billing_unknown:
            await settle_request(config, reservation, error.tokens_used, error.cost)

    async def translate_batch(
        self,
        batch: TranslationBatch,
        model: str | None = None,
        temperature: float | None = None,
        config_override: Optional["TranslationConfig"] = None,
    ) -> TranslationResult:
        model_id = self._model(model, config_override)
        payload = self._payload(batch, model_id, temperature, config_override)
        price_in, price_out = self._effective_prices(config_override)
        is_priced = price_in > 0 or price_out > 0
        meter = getattr(config_override, "_usage_meter", None)
        if (
            price_out > 0
            and meter is not None
            and meter.budget is not None
            and _positive_int(getattr(config_override, "_output_ceiling_override", None)) is None
            and self._output_limit(model_id, payload) is None
        ):
            resolved_ceiling = _positive_int(await self._resolve_output_ceiling(model_id))
            if resolved_ceiling is not None:
                self._resolved_output_ceilings[model_id] = resolved_ceiling
        pinned_key = (
            config_override.api_key if config_override and config_override.api_key else None
        )
        dropped: set[str] = set()
        for _ in range(len(self.keys) + len(self.OPTIONAL_FIELDS) + 1):
            key = pinned_key or (self.keys.acquire(model_id) if len(self.keys) else None)
            ticket = self.keys.ticket()
            if key is None and len(self.keys):
                raise self._no_key_left(model_id)
            reservation = None
            if is_priced:
                reservation = await reserve_request(
                    config_override,
                    self._worst_case(model_id, payload, config_override),
                    self._name,
                    model_id,
                )
            headers = {"Content-Type": "application/json"}
            if key:
                headers["Authorization"] = f"Bearer {key}"
            try:
                response = await self.client.post(
                    "chat/completions", json=payload, headers=headers
                )
            except httpx.TimeoutException:
                raise ProviderTimeoutError(
                    f"{self.error_label} did not answer in time", provider=self._name
                ) from None
            except httpx.RequestError as error:
                # Only a failed connect proves the request never left; after it, the server may
                # have answered and billed it.
                raise DependencyUnavailableError(
                    f"{self.error_label} could not be reached ({type(error).__name__})",
                    provider=self._name,
                    billing_unknown=not isinstance(error, httpx.ConnectError),
                ) from None
            if response.status_code == 400:
                text = response.text.lower()
                relaxed = next(
                    (
                        field
                        for field, words in self.OPTIONAL_FIELDS.items()
                        if field in payload and field not in dropped and any(w in text for w in words)
                    ),
                    None,
                )
                if relaxed is not None:
                    # The server turned the request down before doing any work, so the hold is
                    # given back; any usage it nevertheless reported is charged with it.
                    refusal = TranslationProviderError("optional field refused", provider=self._name)
                    self._attach_usage(refusal, response, config_override)
                    await settle_request(
                        config_override, reservation, refusal.tokens_used, refusal.cost
                    )
                    payload.pop(relaxed)
                    dropped.add(relaxed)
                    self._note_rejected(model_id, relaxed)
                    logger.info(f"{self.error_label} rejected {relaxed}; retrying without it")
                    continue
            try:
                special = self.classify(response, model_id)
                if special is not None:
                    # Whatever the classifier decides, the reply may state what the request cost.
                    self._attach_usage(special, response, config_override)
                    raise special
                result = await self._process_response(
                    response,
                    model_id,
                    payload.get("max_tokens") or payload.get("max_completion_tokens"),
                )
            except AuthenticationError as error:
                self._price_error(error, config_override)
                if pinned_key or not key:
                    raise
                await self._release_unbilled(config_override, reservation, error)
                self.keys.mark_invalid(key)
                continue
            except QuotaExhaustedError as error:
                self._price_error(error, config_override)
                if pinned_key or not key:
                    raise
                await self._release_unbilled(config_override, reservation, error)
                self.keys.mark_exhausted(
                    key, self._clock() + (error.retry_after or 3600.0), model_id
                )
                continue
            except RateLimitError as error:
                self._price_error(error, config_override)
                if pinned_key or not key:
                    raise
                await self._release_unbilled(config_override, reservation, error)
                self.keys.mark_rate_limited(key, error.retry_after or self._cooldown, model_id)
                continue
            except TranslationProviderError as error:
                # A reply the server billed but this side could not use, such as content that
                # is not a translation. Its tokens are charged at the configured prices; when
                # it reported none, the hold stays because the call may have been billed.
                self._price_error(error, config_override)
                if (
                    is_priced
                    and isinstance(error, InvalidResponseError)
                    and not error.tokens_used
                ):
                    error.billing_unknown = True
                raise
            if key and not pinned_key:
                # An override key is not in the ring, and the ring never sees it.
                self.keys.mark_success(key, model_id, since=ticket)
            if is_priced:
                cost = priced_cost(
                    price_in,
                    price_out,
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.total_tokens,
                )
                if cost is None:
                    # Nothing says what the call used, so its hold stays: it may have been billed.
                    result.billing_unknown = True
                else:
                    result.cost = cost
            if batch.task_mode != "transform":
                self._validate_and_warn_unchanged(batch.lines, result.translations)
            return result
        raise self._no_key_left(model_id)

    async def health_check(self) -> bool:
        try:
            return (await self._get_models()).status_code // 100 == 2
        except httpx.HTTPError:
            return False

    async def _get_models(self) -> httpx.Response:
        key = self.keys.acquire("models") if len(self.keys) else None
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return await self.client.get("models", headers=headers)

    async def get_available_models(self) -> list[dict]:
        response = await self._get_models()
        special = self.classify(response, "")
        if special is not None:
            raise special
        data = None
        if response.status_code == 200:
            try:
                body = response.json()
            except ValueError:
                body = None
            # A body that is not an object (null, an array, text) lists nothing: the caller then
            # falls back to a free-text model field.
            data = body.get("data") if isinstance(body, dict) else None
        models = []
        for item in data if isinstance(data, list) else []:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                models.append({"id": item["id"], "name": item.get("name") or item["id"]})
        return models
