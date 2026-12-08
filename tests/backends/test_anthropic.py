"""Anthropic Claude Messages API back end: settings, messages protocol, pricing, and errors."""

import json

import httpx
import pytest

from subtitle_translator.backends.anthropic import (
    ANTHROPIC_API_VERSION,
    ANTHROPIC_BASE_URL,
    ANTHROPIC_DEFAULT_BATCH_SIZE,
    ANTHROPIC_DEFAULT_MAX_TOKENS,
    ANTHROPIC_DEFAULT_MODEL,
    ANTHROPIC_FALLBACK_MODELS,
    AnthropicBackendType,
    AnthropicProvider,
)
from subtitle_translator.core.backends import BackendContext, Connection
from subtitle_translator.core.batch_processor import BatchProcessor
from subtitle_translator.core.errors import (
    AuthenticationError,
    DependencyUnavailableError,
    InvalidConfigError,
    InvalidResponseError,
    ProviderTimeoutError,
    QuotaExhaustedError,
    RateLimitError,
)
from subtitle_translator.core.models import TranslationConfig
from subtitle_translator.core.provider import TranslationBatch
from subtitle_translator.core.settings import CoreSettings
from subtitle_translator.core.usage import BudgetExhaustedError, UsageMeter

BATCH = TranslationBatch(
    lines=[{"index": "0", "content": "Hello"}, {"index": "1", "content": "World"}],
    source_language="en",
    target_language="hu",
)


def _ok_body(text: str | None = None, *, model: str = ANTHROPIC_DEFAULT_MODEL, stop_reason: str = "end_turn"):
    content = text or json.dumps(
        {
            "translations": [
                {"index": "0", "content": "Szia<br>Line2"},
                {"index": "1", "content": "Vilag"},
            ]
        }
    )
    return {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "model": model,
        "stop_reason": stop_reason,
        "content": [{"type": "text", "text": content}],
        "usage": {
            "input_tokens": 100,
            "cache_creation_input_tokens": 20,
            "cache_read_input_tokens": 30,
            "output_tokens": 50,
        },
    }


def opened(handler, *, secrets=None, **settings):
    backend = AnthropicBackendType(transport=httpx.MockTransport(handler))
    resolved_secrets = {"api_key": "sk-ant-test"} if secrets is None else secrets
    return backend.open(
        Connection("ant", "anthropic", settings=settings, secrets=resolved_secrets),
        CoreSettings(request_timeout=5.0),
        BackendContext(),
    )


def test_validate_defaults_and_rejects_bad_inputs():
    backend = AnthropicBackendType()

    ok = backend.validate({}, {"api_key": "sk-ant-valid"})
    assert ok.ok
    assert ok.patch["model"] == ANTHROPIC_DEFAULT_MODEL
    assert ok.patch["batch_size"] == ANTHROPIC_DEFAULT_BATCH_SIZE
    assert ok.patch["max_tokens"] == ANTHROPIC_DEFAULT_MAX_TOKENS
    assert ok.patch["temperature"] == 0.3

    maxed = backend.validate({"max_tokens": 128000}, {"api_key": "sk-ant-valid"})
    assert maxed.ok and maxed.patch["max_tokens"] == 128000

    missing_key = backend.validate({}, {})
    assert not missing_key.ok and "api_key" in missing_key.errors

    bad = backend.validate(
        {
            "model": "   ",
            "temperature": 1.5,
            "batch_size": 5,
            "parallel_batches": 0,
            "max_tokens": 64,
            "price_input_per_million": -1,
            "price_output_per_million": "abc",
        },
        {"api_key": "sk-ant-valid"},
    )
    assert set(bad.errors) == {
        "model",
        "temperature",
        "batch_size",
        "parallel_batches",
        "max_tokens",
        "price_input_per_million",
        "price_output_per_million",
    }


async def test_translate_batch_sends_messages_request_and_prices_tokens():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_ok_body())

    ob = opened(
        handler,
        model="claude-sonnet-4-5",
        temperature=0.2,
        max_tokens=4096,
        price_input_per_million=3.0,
        price_output_per_million=15.0,
    )
    meter = UsageMeter(budget=1.0)
    cfg = ob.config.for_operation()
    cfg._usage_meter = meter

    result = await ob.provider.translate_batch(BATCH, config_override=cfg)
    assert len(seen) == 1
    req = seen[0]
    assert str(req.url) == f"{ANTHROPIC_BASE_URL}/messages"
    assert req.headers["x-api-key"] == "sk-ant-test"
    assert req.headers["anthropic-version"] == ANTHROPIC_API_VERSION
    body = json.loads(req.content)
    assert body["model"] == "claude-sonnet-4-5"
    assert body["max_tokens"] == 4096
    assert body["temperature"] == 0.2
    assert isinstance(body["system"], str) and body["system"]
    assert body["messages"][0]["role"] == "user"

    # <br> normalized to \n via ChatCompletionsProvider
    assert result.translations == [
        {"index": "0", "content": "Szia\nLine2"},
        {"index": "1", "content": "Vilag"},
    ]
    # 100 + 20 + 30 prompt tokens * $3/M + 50 output tokens * $15/M = 0.00045 + 0.00075 = 0.0012
    assert result.prompt_tokens == 150
    assert result.completion_tokens == 50
    assert result.total_tokens == 200
    assert result.cost == pytest.approx(0.0012)
    assert not result.billing_unknown


async def test_translate_batch_clamps_temperature_and_respects_budget_exhaustion():
    seen_temps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_temps.append(json.loads(request.content)["temperature"])
        return httpx.Response(200, json=_ok_body())

    ob = opened(
        handler,
        price_input_per_million=1.0,
        price_output_per_million=100.0,
        max_tokens=10000,
    )
    tight_meter = UsageMeter(budget=0.01)
    tight_cfg = ob.config.for_operation()
    tight_cfg._usage_meter = tight_meter
    with pytest.raises(BudgetExhaustedError):
        await ob.provider.translate_batch(BATCH, config_override=tight_cfg)

    loose_cfg = TranslationConfig(temperature=1.8)
    await ob.provider.translate_batch(BATCH, config_override=loose_cfg)
    assert seen_temps == [1.0]


async def test_stop_reason_refusal_and_max_tokens(caplog):
    def refusal_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "msg_ref",
                "model": ANTHROPIC_DEFAULT_MODEL,
                "stop_reason": "refusal",
                "content": [],
                "usage": {"input_tokens": 40, "output_tokens": 10},
            },
        )

    ob_ref = opened(
        refusal_handler, price_input_per_million=1.0, price_output_per_million=5.0
    )
    with pytest.raises(InvalidResponseError) as exc_info:
        await ob_ref.provider.translate_batch(BATCH)
    assert exc_info.value.tokens_used == 50
    assert exc_info.value.cost == pytest.approx(0.00009)

    def max_tok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_body(stop_reason="max_tokens"))

    ob_max = opened(max_tok_handler)
    res = await ob_max.provider.translate_batch(BATCH)
    assert len(res.translations) == 2
    assert "output budget" in caplog.text


@pytest.mark.parametrize(
    ("status", "body", "headers", "expected_cls"),
    [
        (
            401,
            {"error": {"type": "authentication_error", "message": "invalid x-api-key"}},
            {},
            AuthenticationError,
        ),
        (
            429,
            {"error": {"type": "rate_limit_error", "message": "slow down"}},
            {"Retry-After": "12"},
            RateLimitError,
        ),
        (
            529,
            {"error": {"type": "overloaded_error", "message": "overloaded"}},
            {"Retry-After": "5"},
            DependencyUnavailableError,
        ),
        (
            400,
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": "Your credit balance is too low to access the Anthropic API.",
                }
            },
            {},
            QuotaExhaustedError,
        ),
        (
            404,
            {"error": {"type": "not_found_error", "message": "model not found"}},
            {},
            InvalidConfigError,
        ),
    ],
)
async def test_error_classification(status, body, headers, expected_cls):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body, headers=headers)

    ob = opened(handler)
    with pytest.raises(expected_cls) as exc_info:
        await ob.provider.translate_batch(BATCH)
    if expected_cls is RateLimitError:
        assert exc_info.value.retry_after == 12.0


async def test_transport_errors_and_timeout():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ProviderTimeoutError) as timeout_err:
        await opened(timeout_handler).provider.translate_batch(BATCH)
    assert timeout_err.value.billing_unknown is True

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dns fail", request=request)

    with pytest.raises(DependencyUnavailableError) as conn_err:
        await opened(connect_handler).provider.translate_batch(BATCH)
    assert conn_err.value.billing_unknown is False


async def test_options_health_check_and_backend_test():
    catalog = {
        "anthropic": {
            "models": {
                "claude-haiku-5-5": {
                    "name": "Claude Haiku 5.5",
                    "release_date": "2026-10-07",
                    "cost": {"input": 0.1, "output": 0.5},
                    "limit": {"context": 1000000},
                },
                "claude-sonnet-5-5": {
                    "name": "Claude Sonnet 5.5",
                    "release_date": "2026-09-28",
                    "cost": {"input": 2.0, "output": 10.0},
                    "limit": {"context": 1000000},
                },
            }
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://models.dev/api.json":
            return httpx.Response(200, json=catalog)
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "claude-haiku-5-5", "display_name": "Claude Haiku 5.5"},
                        {"id": "claude-sonnet-5-5", "display_name": "Claude Sonnet 5.5"},
                    ]
                },
            )
        return httpx.Response(
            200,
            json=_ok_body(
                json.dumps({"translations": [{"index": "0", "content": "Hola"}]})
            ),
        )

    backend = AnthropicBackendType(transport=httpx.MockTransport(handler))
    choices = await backend.options("model", {}, {"api_key": "sk-ant-test"}, BackendContext())
    assert [
        (c.value, c.label, c.prompt_price, c.completion_price, c.context_length)
        for c in choices
    ] == [
        ("claude-haiku-5-5", "Claude Haiku 5.5", 0.1, 0.5, 1000000),
        ("claude-sonnet-5-5", "Claude Sonnet 5.5", 2.0, 10.0, 1000000),
    ]

    # Unkeyed options (e.g. unsaved draft form) use models.dev catalog with prices.
    unkeyed = await backend.options("model", {}, {}, BackendContext())
    assert [(c.value, c.prompt_price, c.completion_price) for c in unkeyed] == [
        ("claude-haiku-5-5", 0.1, 0.5),
        ("claude-sonnet-5-5", 2.0, 10.0),
    ]

    # Offline fallback returns ANTHROPIC_FALLBACK_MODELS when models.dev is unreachable.
    offline = AnthropicBackendType(
        transport=httpx.MockTransport(lambda _r: httpx.Response(503))
    )
    fallback = await offline.options("model", {}, {}, BackendContext())
    assert [(c.value, c.label) for c in fallback] == list(ANTHROPIC_FALLBACK_MODELS)

    # AnthropicProvider.get_available_models() itself still requires an API key.
    with pytest.raises(AuthenticationError):
        await AnthropicProvider("").get_available_models()

    conn = Connection("ant", "anthropic", settings={"model": "claude-haiku-5-5"}, secrets={"api_key": "sk-ant-test"})
    ob = backend.open(conn, CoreSettings(request_timeout=5.0), BackendContext())
    assert await ob.provider.health_check() is True

    outcome = await backend.test(conn, CoreSettings(request_timeout=5.0), BackendContext())
    assert outcome.ok is True


async def test_temperature_refusal_relaxes_and_remembers_without_double_hold():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        if "temperature" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "temperature is not supported for claude-opus-5-5",
                    }
                },
            )
        return httpx.Response(200, json=_ok_body(model="claude-opus-5-5"))

    ob = opened(
        handler,
        model="claude-opus-5-5",
        max_tokens=1000,
        price_input_per_million=4.0,
        price_output_per_million=20.0,
    )
    probe_meter = UsageMeter(budget=10.0)
    probe_cfg = ob.config.for_operation()
    probe_cfg._usage_meter = probe_meter
    await ob.provider.translate_batch(BATCH, config_override=probe_cfg)
    one_call_budget = probe_meter.reserved * 1.1

    fresh = opened(
        handler,
        model="claude-opus-5-5",
        max_tokens=1000,
        price_input_per_million=4.0,
        price_output_per_million=20.0,
    )
    meter = UsageMeter(budget=one_call_budget)
    processor = BatchProcessor(fresh.provider, CoreSettings(max_retries=0), meter=meter)
    result = await processor.process_all_batches(
        BATCH.lines, "en", "hu", batch_size=10, model="claude-opus-5-5"
    )
    assert result.success
    assert meter.reserved == pytest.approx(0.0)
    assert meter.cost == pytest.approx(150 * 4.0 / 1e6 + 50 * 20.0 / 1e6)

    # A subsequent batch on the same provider omits temperature immediately.
    await fresh.provider.translate_batch(BATCH, config_override=fresh.config)
    assert "temperature" not in seen_bodies[-1]
