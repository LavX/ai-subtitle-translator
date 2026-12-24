"""The OpenAI-compatible back end: presets, their request details, failures, and live models."""

import json

import httpx
import pytest

from subtitle_translator.backends.openai_compatible import PRESETS, OpenAICompatibleBackendType
from subtitle_translator.core.backends import BackendContext, Connection
from subtitle_translator.core.batch_processor import BatchProcessor
from subtitle_translator.core.errors import (
    AuthenticationError,
    DependencyUnavailableError,
    ErrorKind,
    InvalidConfigError,
    ProviderTimeoutError,
    QuotaExhaustedError,
    RateLimitError,
    error_kind,
)
from subtitle_translator.core.provider import TranslationBatch
from subtitle_translator.core.settings import CoreSettings
from subtitle_translator.core.usage import UsageMeter

BATCH = TranslationBatch(lines=[{"index": "0", "content": "Hello"}], source_language="en", target_language="hu")
OK = {
    "choices": [{"message": {"content": json.dumps({"translations": [{"index": "0", "content": "Szia"}]})}}],
    "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
}


def opened(handler, *, secrets=None, **settings):
    backend = OpenAICompatibleBackendType(transport=httpx.MockTransport(handler))
    settings.setdefault("model", "qwen3-8b")
    return backend.open(
        Connection("oc", "openai_compatible", settings=settings, secrets=secrets or {}),
        CoreSettings(request_timeout=5.0),
        BackendContext(),
    )


def recorder(response=None):
    seen = []

    def handler(request):
        seen.append(request)
        return response(request) if callable(response) else httpx.Response(200, json=OK)

    return seen, handler


def test_each_preset_fills_its_address_and_the_address_stays_editable():
    backend = OpenAICompatibleBackendType()
    preset = next(f for f in backend.fields() if f.key == "preset")
    fills = {c.value: c.fills["base_url"] for c in preset.choices}
    assert fills == {
        "openai": "https://api.openai.com/v1",
        "deepseek": "https://api.deepseek.com",
        "groq": "https://api.groq.com/openai/v1",
        "mistral": "https://api.mistral.ai/v1",
        "xai": "https://api.x.ai/v1",
        "together": "https://api.together.ai/v1",
        "fireworks": "https://api.fireworks.ai/inference/v1",
        "cerebras": "https://api.cerebras.ai/v1",
        "moonshot": "https://api.moonshot.ai/v1",
        "alibaba": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "zai": "https://api.z.ai/api/paas/v4",
        "deepinfra": "https://api.deepinfra.com/v1/openai",
        "sambanova": "https://api.sambanova.ai/v1",
        "nvidia": "https://integrate.api.nvidia.com/v1",
        "huggingface": "https://router.huggingface.co/v1",
        "lmstudio": "http://localhost:1234/v1",
        "ollama": "http://localhost:11434/v1",
        "llamacpp": "http://localhost:8080/v1",
        "vllm": "http://localhost:8000/v1",
        "custom": "",
    }
    filled = backend.validate({"preset": "lmstudio", "model": "m"}, {})
    assert filled.ok and filled.patch["base_url"] == "http://localhost:1234/v1"
    moved = backend.validate({"preset": "lmstudio", "base_url": "http://192.168.1.20:1234/v1/", "model": "m"}, {})
    assert moved.patch["base_url"] == "http://192.168.1.20:1234/v1" and moved.patch["preset"] == "lmstudio"
    address = next(f for f in backend.fields() if f.key == "base_url")
    assert address.destination and not next(f for f in backend.fields() if f.key == "api_key").required


@pytest.mark.parametrize(
    "settings,field",
    [
        ({"preset": "custom", "model": "m"}, "base_url"),
        ({"base_url": "ftp://host/v1", "model": "m"}, "base_url"),
        ({"base_url": "http://user:secret@host/v1", "model": "m"}, "base_url"),
        ({"base_url": "http://host:port/v1", "model": "m"}, "base_url"),
        ({"base_url": "http://host/v1"}, "model"),
        ({"preset": "nonexistent", "base_url": "http://host/v1", "model": "m"}, "preset"),
        ({"base_url": "http://host/v1", "model": "m", "parallel_batches": 0}, "parallel_batches"),
        ({"base_url": "http://host/v1", "model": "m", "price_input_per_million": -1}, "price_input_per_million"),
    ],
)
def test_validate_names_the_field_at_fault(settings, field):
    assert field in OpenAICompatibleBackendType().validate(settings, {}).errors


def test_open_refuses_an_incomplete_connection():
    with pytest.raises(InvalidConfigError) as caught:
        OpenAICompatibleBackendType().open(Connection("oc", "openai_compatible"), CoreSettings(), BackendContext())
    assert set(caught.value.field_errors) == {"base_url", "model"}


def test_the_openai_preset_needs_a_price():
    _seen, handler = recorder()
    with pytest.raises(InvalidConfigError) as caught:
        opened(handler, preset="openai", model="gpt-5.6-mini", secrets={"api_key": "k"})
    assert "price_input_per_million" in caught.value.field_errors


@pytest.mark.asyncio
async def test_a_keyless_lm_studio_request():
    seen, handler = recorder()
    backend = opened(handler, preset="lmstudio")
    result = await backend.provider.translate_batch(BATCH, config_override=backend.config)
    request = seen[0]
    body = json.loads(request.content)
    assert "authorization" not in request.headers and str(request.url) == "http://localhost:1234/v1/chat/completions"
    assert body["model"] == "qwen3-8b" and body["temperature"] == 0.3 and body["max_tokens"] == 8000
    assert body["response_format"]["type"] == "json_schema" and "max_completion_tokens" not in body
    assert result.translations == [{"index": "0", "content": "Szia"}] and result.total_tokens == 24
    assert backend.batch_size == 100 and backend.config.parallel_batches == 1


@pytest.mark.asyncio
async def test_the_openai_preset_sends_a_bearer_key_and_max_completion_tokens():
    seen, handler = recorder()
    backend = opened(handler, preset="openai", model="gpt-5.6-mini", secrets={"api_key": "sk-live-secret"},
                     price_input_per_million=1.0, price_output_per_million=2.0)
    result = await backend.provider.translate_batch(BATCH, config_override=backend.config)
    body = json.loads(seen[0].content)
    assert seen[0].headers["authorization"] == "Bearer sk-live-secret" and "sk-live" not in str(seen[0].url)
    assert body["max_completion_tokens"] == 8000 and "max_tokens" not in body
    assert body["response_format"] == {"type": "json_object"}
    assert result.cost == pytest.approx(0.000028)


@pytest.mark.asyncio
async def test_ollama_uses_json_mode_and_max_tokens():
    seen, handler = recorder()
    backend = opened(handler, preset="ollama")
    await backend.provider.translate_batch(BATCH, config_override=backend.config)
    body = json.loads(seen[0].content)
    assert body["response_format"] == {"type": "json_object"} and body["max_tokens"] == 8000


@pytest.mark.asyncio
async def test_a_refused_temperature_is_dropped_and_remembered_for_that_model():
    def answer(request):
        if "temperature" in json.loads(request.content):
            return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature' does not support 0.3 with this model.", "param": "temperature"}})
        return httpx.Response(200, json=OK)

    seen, handler = recorder(answer)
    backend = opened(handler, preset="openai", model="o-reasoner", secrets={"api_key": "k"},
                     price_input_per_million=1.0, price_output_per_million=2.0)
    await backend.provider.translate_batch(BATCH, config_override=backend.config)
    await backend.provider.translate_batch(BATCH, config_override=backend.config)
    sent = ["temperature" in json.loads(r.content) for r in seen]
    assert sent == [True, False, False]  # one refusal, then never sent again


@pytest.mark.asyncio
async def test_no_preset_detail_reaches_a_plain_server():
    seen, handler = recorder()
    backend = opened(handler, base_url="http://10.0.0.5:8000/v1", max_tokens=0)
    await backend.provider.translate_batch(BATCH, config_override=backend.config)
    body = json.loads(seen[0].content)
    assert set(body) == {"model", "messages", "temperature", "response_format"}


@pytest.mark.asyncio
async def test_a_stopped_server_is_dependency_unavailable_and_names_no_key():
    def refused(request):
        raise httpx.ConnectError("connection refused for Bearer sk-live-secret", request=request)

    def silent(request):
        raise httpx.ReadTimeout("late", request=request)

    with pytest.raises(DependencyUnavailableError) as caught:
        backend = opened(refused, preset="lmstudio", secrets={"api_key": "sk-live-secret"})
        await backend.provider.translate_batch(BATCH, config_override=backend.config)
    assert error_kind(caught.value) is ErrorKind.DEPENDENCY_UNAVAILABLE
    assert caught.value.message == "LM Studio could not be reached (ConnectError)"
    with pytest.raises(ProviderTimeoutError) as late:
        backend = opened(silent, preset="ollama")
        await backend.provider.translate_batch(BATCH, config_override=backend.config)
    assert error_kind(late.value) is ErrorKind.DEPENDENCY_UNAVAILABLE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,body,headers,expected",
    [
        (401, {"error": {"message": "bad key"}}, {}, AuthenticationError),
        (403, {"error": {"message": "forbidden"}}, {}, AuthenticationError),
        (403, {"error": {"message": "Rate limit reached", "code": "rate_limit_exceeded"}}, {}, RateLimitError),
        (403, {"error": {"message": "no quota", "type": "insufficient_quota"}}, {}, QuotaExhaustedError),
        (429, {"error": {"message": "slow down"}}, {"retry-after": "7"}, RateLimitError),
        (429, {"error": {"message": "You exceeded your current quota", "type": "insufficient_quota", "code": "insufficient_quota"}}, {}, QuotaExhaustedError),
    ],
)
async def test_http_failures_land_on_the_shared_kinds(status, body, headers, expected):
    def answer(request):
        return httpx.Response(status, json=body, headers=headers)

    for secrets in ({}, {"api_key": "k"}):
        backend = opened(answer, preset="openai", secrets=secrets, price_input_per_million=1.0, price_output_per_million=2.0)
        with pytest.raises(expected):
            await backend.provider.translate_batch(BATCH, config_override=backend.config)


@pytest.mark.asyncio
async def test_options_list_the_loaded_models_or_nothing_for_free_text():
    def listing(request):
        assert request.url.path == "/v1/models" and "authorization" not in request.headers
        return httpx.Response(200, json={"object": "list", "data": [{"id": "qwen3-8b"}, {"id": "gemma-4-12b"}]})

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    def locked(request):
        return httpx.Response(401, json={"error": {"message": "needs a key"}})

    settings = {"preset": "lmstudio"}
    listed = await OpenAICompatibleBackendType(transport=httpx.MockTransport(listing)).options("model", settings, {}, BackendContext())
    assert [c.value for c in listed] == ["qwen3-8b", "gemma-4-12b"]
    for handler in (refused, locked):
        assert await OpenAICompatibleBackendType(transport=httpx.MockTransport(handler)).options(
            "model", settings, {}, BackendContext()
        ) == []
    assert await OpenAICompatibleBackendType().options("model", {"preset": "custom"}, {}, BackendContext()) == []


def test_all_preconfigured_presets_and_their_defaults():
    expected_order = [
        "openai",
        "deepseek",
        "groq",
        "mistral",
        "xai",
        "together",
        "fireworks",
        "cerebras",
        "moonshot",
        "alibaba",
        "zai",
        "deepinfra",
        "sambanova",
        "nvidia",
        "huggingface",
        "lmstudio",
        "ollama",
        "llamacpp",
        "vllm",
        "custom",
    ]
    assert list(PRESETS) == expected_order
    for pid, preset in PRESETS.items():
        if pid in ("openai", "groq", "xai", "cerebras"):
            assert preset.output_limit == "max_completion_tokens"
        else:
            assert preset.output_limit == "max_tokens"
        if pid in ("lmstudio", "ollama", "llamacpp", "vllm", "custom"):
            assert preset.parallel_batches == 1
            assert preset.models_dev_id is None
        else:
            assert preset.parallel_batches == 4
            assert preset.models_dev_id is not None


@pytest.mark.asyncio
async def test_a_total_only_usage_uses_the_higher_price():
    body = {
        "choices": [{"message": {"content": json.dumps({"translations": [{"index": "0", "content": "Szia"}]})}}],
        "usage": {"total_tokens": 10},
    }
    seen, handler = recorder(lambda request: httpx.Response(200, json=body))
    backend = opened(handler, preset="openai", model="gpt-5.6-mini", secrets={"api_key": "k"},
                     price_input_per_million=1.0, price_output_per_million=2.0)
    result = await backend.provider.translate_batch(BATCH, config_override=backend.config)
    assert result.cost == pytest.approx(0.00002)


@pytest.mark.asyncio
async def test_a_priced_request_is_held_before_it_is_sent():
    meter = UsageMeter(budget=1.0)
    held_at_send = []

    def handler(request):
        held_at_send.append(meter.reserved)
        return httpx.Response(200, json=OK)

    backend = opened(handler, preset="openai", model="gpt-5.6-mini", secrets={"api_key": "k"},
                     price_input_per_million=1.0, price_output_per_million=2.0)
    config = backend.config.for_operation()
    config._usage_meter = meter
    result = await backend.provider.translate_batch(BATCH, config_override=config)
    assert held_at_send and held_at_send[0] > 0
    assert meter.reserved == pytest.approx(held_at_send[0])  # nothing settles outside a call scope
    assert result.cost == pytest.approx(0.000028)


@pytest.mark.asyncio
async def test_split_usage_preserves_whole_microdollar_charge():
    _seen, handler = recorder()
    backend = opened(handler, preset="openai", model="gpt-5.6-mini", secrets={"api_key": "k"},
                     price_input_per_million=2.0, price_output_per_million=5.0)
    result = await backend.provider.translate_batch(BATCH, config_override=backend.config)
    # The host ceilings fractional microdollars, so the wire amount must stay at exactly 60 micros.
    assert result.cost == 0.00006


@pytest.mark.asyncio
async def test_a_priced_call_settles_at_the_computed_cost():
    meter = UsageMeter(budget=1.0)
    _seen, handler = recorder()
    backend = opened(handler, preset="openai", model="gpt-5.6-mini", secrets={"api_key": "k"},
                     price_input_per_million=1.0, price_output_per_million=2.0)
    processor = BatchProcessor(backend.provider, backend.settings, meter=meter)
    result = await processor.process_all_batches(
        BATCH.lines, "en", "hu", batch_size=10, model="gpt-5.6-mini"
    )
    assert result.success
    assert meter.cost == pytest.approx(0.000028) and meter.reserved == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_no_prices_hold_nothing():
    _seen, handler = recorder()
    backend = opened(handler, preset="lmstudio")
    assert backend.provider.prices_requests is False


@pytest.mark.asyncio
async def test_an_unknown_output_bound_refuses_only_with_a_budget():
    _seen, handler = recorder()
    backend = opened(handler, base_url="http://host/v1", max_tokens=0, price_output_per_million=1.0)
    config = backend.config.for_operation()
    config._usage_meter = UsageMeter(budget=1.0)
    with pytest.raises(InvalidConfigError) as caught:
        await backend.provider.translate_batch(BATCH, config_override=config)
    assert "max_tokens" in caught.value.field_errors
    sent = await backend.provider.translate_batch(BATCH, config_override=backend.config)
    assert sent.translations == [{"index": "0", "content": "Szia"}]


def _temperature_refusal(request):
    if "temperature" in json.loads(request.content):
        return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature' does not support 0.3 with this model.", "param": "temperature"}})
    return httpx.Response(200, json=OK)


async def _one_call_budget(handler_kwargs):
    """A budget that covers exactly one request of the shape the tests send."""
    held = []
    probe = UsageMeter(budget=10.0)

    def handler(request):
        held.append(probe.reserved)
        return httpx.Response(200, json=OK)

    backend = opened(handler, **handler_kwargs)
    config = backend.config.for_operation()
    config._usage_meter = probe
    await backend.provider.translate_batch(BATCH, config_override=config)
    return held[0] * 1.5


@pytest.mark.asyncio
async def test_a_refused_field_gives_its_hold_back_before_the_retry():
    kwargs = {"preset": "openai", "model": "gpt-5.6-mini", "secrets": {"api_key": "k"}, "price_input_per_million": 1.0, "price_output_per_million": 2.0}
    meter = UsageMeter(budget=await _one_call_budget(kwargs))
    seen, handler = recorder(_temperature_refusal)
    backend = opened(handler, **kwargs)
    processor = BatchProcessor(backend.provider, backend.settings, meter=meter)
    result = await processor.process_all_batches(
        BATCH.lines, "en", "hu", batch_size=10, model="gpt-5.6-mini"
    )
    assert result.success and len(seen) == 2
    assert meter.reserved == pytest.approx(0.0) and meter.cost == pytest.approx(0.000028)



def test_a_connection_with_its_own_request_timeout_applies_it_to_the_call_and_the_batch():
    seen, handler = recorder()
    backend = OpenAICompatibleBackendType(transport=httpx.MockTransport(handler))
    connection = Connection(
        "oc", "openai_compatible", settings={"model": "qwen3-8b", "base_url": "http://llm.local/v1", "request_timeout": 900.0}, secrets={}
    )
    result = backend.open(connection, CoreSettings(request_timeout=120.0), BackendContext())
    assert result.config.request_timeout == 900.0 and result.settings.request_timeout == 900.0
    assert result.provider.client.timeout.read == 900.0
    assert opened(handler, base_url="http://llm.local/v1").config.request_timeout is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,body",
    [
        (403, {"error": {"message": "no"}}),
        (429, {"error": {"message": "quota", "type": "insufficient_quota", "code": "insufficient_quota"}}),
    ],
    ids=["forbidden", "insufficient-quota"],
)
async def test_a_classified_failure_charges_the_usage_it_reported(status, body):
    def handler(request):
        return httpx.Response(status, json={**body, "usage": {"total_tokens": 100}})

    backend = opened(handler, preset="openai", model="gpt-5.6-mini", secrets={"api_key": "sk"},
                     price_input_per_million=1.0, price_output_per_million=2.0)
    meter = UsageMeter(budget=1.0)
    result = await BatchProcessor(backend.provider, CoreSettings(max_retries=0), meter=meter).process_all_batches(
        BATCH.lines, "en", "hu", batch_size=10, model="gpt-5.6-mini"
    )
    assert not result.success
    assert meter.cost == pytest.approx(100 * 2.0 / 1e6)  # the higher of the two prices
    assert meter.reserved == pytest.approx(0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [None, [], ["a", "b"], "text", {"data": None}, {"data": {"id": "x"}}])
async def test_a_model_list_that_is_not_a_list_of_models_lists_nothing(body):
    def listing(request):
        return httpx.Response(200, json=body)

    settings = {"preset": "ollama", "base_url": "http://localhost:11434/v1"}
    backend = OpenAICompatibleBackendType(transport=httpx.MockTransport(listing))
    assert await backend.options("model", settings, {}, BackendContext()) == []


@pytest.mark.asyncio
async def test_a_model_list_that_is_not_json_lists_nothing():
    def listing(request):
        return httpx.Response(200, text="<html>not json</html>")

    settings = {"preset": "ollama", "base_url": "http://localhost:11434/v1"}
    backend = OpenAICompatibleBackendType(transport=httpx.MockTransport(listing))
    assert await backend.options("model", settings, {}, BackendContext()) == []


@pytest.mark.asyncio
async def test_a_403_rate_limit_carries_the_retry_after_the_reply_names():
    def answer(request):
        body = {"error": {"message": "Rate limit reached", "code": "rate_limit_exceeded"}}
        return httpx.Response(403, json=body, headers={"retry-after": "3600"})

    backend = opened(answer, base_url="http://host/v1", secrets={"api_key": "k"})
    with pytest.raises(RateLimitError) as caught:
        await backend.provider.translate_batch(BATCH, config_override=backend.config)
    assert caught.value.retry_after == pytest.approx(3600, abs=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("preset_id", ["openai", "groq", "xai", "cerebras"])
async def test_max_completion_tokens_presets_send_max_completion_tokens(preset_id):
    seen, handler = recorder()
    backend = opened(
        handler,
        preset=preset_id,
        model="test-model",
        secrets={"api_key": "k"},
        price_input_per_million=1.0,
        price_output_per_million=2.0,
    )
    await backend.provider.translate_batch(BATCH, config_override=backend.config)
    body = json.loads(seen[0].content)
    assert body["max_completion_tokens"] == 8000
    assert "max_tokens" not in body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "preset_id",
    [
        "deepseek",
        "mistral",
        "together",
        "fireworks",
        "moonshot",
        "alibaba",
        "zai",
        "deepinfra",
        "sambanova",
        "nvidia",
        "huggingface",
        "lmstudio",
        "ollama",
        "llamacpp",
        "vllm",
    ],
)
async def test_max_tokens_presets_send_max_tokens(preset_id):
    seen, handler = recorder()
    backend = opened(handler, preset=preset_id, model="test-model", secrets={"api_key": "k"})
    await backend.provider.translate_batch(BATCH, config_override=backend.config)
    body = json.loads(seen[0].content)
    assert body["max_tokens"] == 8000
    assert "max_completion_tokens" not in body


@pytest.mark.asyncio
async def test_cloud_preset_relaxes_temperature_on_400_without_double_holding_budget():
    def answer(request):
        if "temperature" in json.loads(request.content):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "invalid temperature: only 1 is allowed for this model",
                        "type": "invalid_request_error",
                    }
                },
            )
        return httpx.Response(200, json=OK)

    kwargs = {
        "preset": "moonshot",
        "model": "kimi-k3",
        "secrets": {"api_key": "k"},
        "price_input_per_million": 1.0,
        "price_output_per_million": 2.0,
    }
    meter = UsageMeter(budget=await _one_call_budget(kwargs))
    seen, handler = recorder(answer)
    backend = opened(handler, **kwargs)
    processor = BatchProcessor(backend.provider, backend.settings, meter=meter)
    result = await processor.process_all_batches(BATCH.lines, "en", "hu", batch_size=10, model="kimi-k3")
    assert result.success and len(seen) == 2
    assert meter.reserved == pytest.approx(0.0) and meter.cost == pytest.approx(0.000028)

    # A second call on the same provider remembers the temperature refusal for that model.
    await backend.provider.translate_batch(BATCH, config_override=backend.config)
    assert "temperature" not in json.loads(seen[-1].content)


@pytest.mark.asyncio
async def test_cloud_preset_options_without_key_uses_models_dev_with_prices():
    catalog = {
        "deepseek": {
            "models": {
                "deepseek-chat": {
                    "name": "DeepSeek Chat",
                    "release_date": "2026-05-01",
                    "cost": {"input": 0.66, "output": 1.98},
                    "limit": {"context": 128000},
                },
                "deepseek-reasoner": {
                    "name": "DeepSeek Reasoner",
                    "release_date": "2026-04-01",
                    "cost": {"input": 0.66, "output": 1.98},
                    "limit": {"context": 128000},
                },
                "text-embedding-3": {
                    "name": "Embedder",
                    "type": "embedding",
                },
            }
        }
    }
    seen_urls = []

    def handler(request):
        seen_urls.append(str(request.url))
        assert str(request.url) == "https://models.dev/api.json"
        return httpx.Response(200, json=catalog)

    backend = OpenAICompatibleBackendType(transport=httpx.MockTransport(handler))
    choices = await backend.options("model", {"preset": "deepseek"}, {}, BackendContext())
    assert seen_urls == ["https://models.dev/api.json"]
    assert [(c.value, c.label, c.prompt_price, c.completion_price, c.context_length) for c in choices] == [
        ("deepseek-chat", "DeepSeek Chat (deepseek-chat)", 0.66, 1.98, 128000),
        ("deepseek-reasoner", "DeepSeek Reasoner (deepseek-reasoner)", 0.66, 1.98, 128000),
    ]


@pytest.mark.asyncio
async def test_cloud_preset_options_with_key_enriches_live_models_and_falls_back_on_error():
    catalog = {
        "groq": {
            "models": {
                "llama-3.3-70b-versatile": {
                    "name": "Llama 3.3 70B Versatile",
                    "release_date": "2025-01-01",
                    "cost": {"input": 0.59, "output": 0.79},
                    "limit": {"context": 131072},
                },
            }
        }
    }

    def ok_handler(request):
        if str(request.url) == "https://models.dev/api.json":
            return httpx.Response(200, json=catalog)
        if str(request.url) == "https://api.groq.com/openai/v1/models":
            assert request.headers["authorization"] == "Bearer gsk-test"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "llama-3.3-70b-versatile"},
                        {"id": "whisper-large-v3"},
                    ]
                },
            )
        return httpx.Response(404)

    backend = OpenAICompatibleBackendType(transport=httpx.MockTransport(ok_handler))
    choices = await backend.options(
        "model", {"preset": "groq"}, {"api_key": "gsk-test"}, BackendContext()
    )
    assert len(choices) == 1
    assert choices[0].value == "llama-3.3-70b-versatile"
    assert choices[0].label == "Llama 3.3 70B Versatile (llama-3.3-70b-versatile)"
    assert choices[0].prompt_price == 0.59
    assert choices[0].completion_price == 0.79
    assert choices[0].context_length == 131072

    def live_fail_handler(request):
        if str(request.url) == "https://models.dev/api.json":
            return httpx.Response(200, json=catalog)
        return httpx.Response(500)

    fallback = await OpenAICompatibleBackendType(
        transport=httpx.MockTransport(live_fail_handler)
    ).options("model", {"preset": "groq"}, {"api_key": "gsk-test"}, BackendContext())
    assert [c.value for c in fallback] == ["llama-3.3-70b-versatile"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("preset_id", "expected_url"),
    [
        ("lmstudio", "http://localhost:1234/v1/models"),
        ("ollama", "http://localhost:11434/v1/models"),
        ("llamacpp", "http://localhost:8080/v1/models"),
        ("vllm", "http://localhost:8000/v1/models"),
    ],
)
async def test_local_presets_query_models_directly_without_models_dev(preset_id, expected_url):
    seen_urls = []

    def handler(request):
        seen_urls.append(str(request.url))
        assert str(request.url) == expected_url
        return httpx.Response(200, json={"data": [{"id": "local-model"}]})

    backend = OpenAICompatibleBackendType(transport=httpx.MockTransport(handler))
    choices = await backend.options("model", {"preset": preset_id}, {}, BackendContext())
    assert seen_urls == [expected_url]
    assert [c.value for c in choices] == ["local-model"]


@pytest.mark.asyncio
async def test_cloud_preset_with_max_tokens_zero_resolves_output_ceiling_from_models_dev():
    catalog = {
        "openai": {
            "models": {
                "gpt-5-mini": {
                    "cost": {"input": 0.25, "output": 2.0},
                    "limit": {"output": 16384},
                }
            }
        }
    }
    sent_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://models.dev/api.json":
            return httpx.Response(200, json=catalog)
        sent_bodies.append(json.loads(request.content))
        return httpx.Response(200, json=OK)

    backend = opened(
        handler,
        preset="openai",
        model="gpt-5-mini",
        max_tokens=0,
        secrets={"api_key": "k"},
        price_input_per_million=0.25,
        price_output_per_million=2.0,
    )
    meter = UsageMeter(budget=1.0)
    cfg = backend.config.for_operation()
    cfg._usage_meter = meter
    res = await backend.provider.translate_batch(BATCH, config_override=cfg)
    assert res.translations == [{"index": "0", "content": "Szia"}]
    assert "max_completion_tokens" not in sent_bodies[0]
    assert meter.reserved >= 16384 * 2.0 / 1e6

    # An unlisted model with max_tokens=0 still fails closed under a budget.
    unlisted = opened(
        handler,
        preset="openai",
        model="gpt-99-unlisted",
        max_tokens=0,
        secrets={"api_key": "k"},
        price_input_per_million=0.25,
        price_output_per_million=2.0,
    )
    unlisted_cfg = unlisted.config.for_operation()
    unlisted_cfg._usage_meter = UsageMeter(budget=1.0)
    with pytest.raises(InvalidConfigError) as caught:
        await unlisted.provider.translate_batch(BATCH, config_override=unlisted_cfg)
    assert "max_tokens" in caught.value.field_errors
