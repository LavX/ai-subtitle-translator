"""SmartFast under a spend cap: which endpoints qualify, and what the budget holds for them."""

import json

import httpx
import pytest

from subtitle_translator.backends.openrouter import OpenRouterProvider
from subtitle_translator.backends.openrouter_backend import OpenRouterBackendType
from subtitle_translator.core.backends import BackendRegistry, RegisteredBackend
from subtitle_translator.plugin.contract import ContractError, TranslatorContract
from subtitle_translator.plugin.scope import PluginScope

PARAMS = ["temperature", "max_tokens", "reasoning", "response_format"]


def _pricing(prompt, completion, **extra):
    rates = {"prompt": prompt, "completion": completion, **extra}
    return {key: str(value / 1_000_000) for key, value in rates.items()} | {"request": "0"}


def _endpoint(tag, prompt, completion, **extra):
    return {
        "provider_name": tag.title(),
        "tag": tag,
        "status": 0,
        "context_length": 200000,
        "max_completion_tokens": 16384,
        "pricing": _pricing(prompt, completion, **extra),
        "latency_last_30m": {"p50": 400},
        "throughput_last_30m": {"p50": 80},
        "supported_parameters": PARAMS,
    }


class _Sink:
    def __init__(self):
        self.holds = []

    def progress(self, done, total, message): ...

    def heartbeat(self): ...

    async def reserve(self, amount, model):
        self.holds.append(amount)
        return f"hold-{len(self.holds)}"

    async def usage(self, report): ...

    async def checkpoint(self, data): ...


async def _translate(catalog_pricing, endpoints, *, settings=None, budget=5.0, model="vendor/model"):
    """One translation through the plugin contract, with the catalog and completions mocked."""
    sent = []

    def handler(request):
        path = request.url.path
        if request.method == "GET" and path.endswith("/endpoints"):
            return httpx.Response(200, json={"data": {"id": model, "endpoints": endpoints}})
        if request.method == "GET":
            record = {
                "id": model,
                "pricing": catalog_pricing,
                "supported_parameters": PARAMS,
                "reasoning": {"mandatory": False, "supported_efforts": ["low", "medium", "high"]},
                "top_provider": {"max_completion_tokens": 16384},
            }
            return httpx.Response(200, json={"data": [record]})
        body = json.loads(request.content)
        sent.append(body)
        source = json.loads(body["messages"][-1]["content"])
        content = json.dumps({"translations": [{"index": n["index"], "content": "Szia."} for n in source]})
        return httpx.Response(
            200,
            json={
                "id": "gen",
                "model": body["model"],
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60, "cost": 0.0001},
            },
        )

    transport = httpx.MockTransport(handler)

    def factory(core):
        provider = OpenRouterProvider(core)
        provider._client = httpx.AsyncClient(
            transport=transport, base_url="https://openrouter.ai/api/v1"
        )
        return provider

    backend = OpenRouterBackendType(provider_factory=factory, transport=transport)
    contract = TranslatorContract(PluginScope.builtin())
    contract._registry = BackendRegistry(
        [RegisteredBackend(backend.type_id, backend, "lavx-ai-subtitle-translator", "0", None)]
    )
    request = {
        "config": {
            "settings": {},
            "connection": {
                "id": "c",
                "type": "openrouter",
                "enabled": True,
                "settings": {"model": model, **(settings or {})},
            },
        },
        "secrets": {"api_key": "sk-or-test"},
        "source": {"code": "en", "name": "English"},
        "target": {"code": "hu", "name": "Hungarian"},
        "lines": [{"position": 0, "text": "Hello"}],
    }
    if budget is not None:
        request["budget"] = budget
    sink = _Sink()
    result = await contract.translate(request, sink)
    assert result["status"] == "complete"
    provider = sent[-1]["provider"]
    caps = {key: float(value) for key, value in provider["max_price"].items()}
    return sent[-1], provider["only"], caps, sink.holds[-1]


def _least_hold(body, caps):
    """The output share of the hold, which is exact, plus something for the input."""
    return body["max_tokens"] * caps["completion"] / 1_000_000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rates, cap",
    [
        # A cache write costs more than plain input. Within the default ceiling, then above it.
        ({"prompt": 0.2, "completion": 1.2, "input_cache_write": 0.25}, (0.25, 1.2)),
        ({"prompt": 2.0, "completion": 10.0, "input_cache_write": 2.5}, (2.5, 10.0)),
        # Reasoning is billed above plain output.
        ({"prompt": 0.2, "completion": 0.8, "internal_reasoning": 2.4}, (0.2, 2.4)),
    ],
)
async def test_a_surcharged_model_still_routes_under_a_spend_cap(rates, cap):
    body, only, caps, hold = await _translate(_pricing(**rates), [_endpoint("vendor", **rates)])
    assert only == ["vendor"]
    assert (caps["prompt"], caps["completion"], caps["request"]) == (*cap, 0)
    # The hold covers the surcharged rates, not only the plain ones.
    input_bytes = len(json.dumps(body["messages"], ensure_ascii=False).encode())
    assert hold >= _least_hold(body, caps) + input_bytes * cap[0] / 1_000_000


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", [{}, {"routing": "smartfast", "reasoning": "low"}])
async def test_a_spend_cap_does_not_raise_the_default_ceiling_while_an_endpoint_fits_it(settings):
    endpoints = [_endpoint("discount", 0.9, 2.9), _endpoint("list-price", 1.4, 4.4)]
    _, only, caps, _ = await _translate(_pricing(1.4, 4.4), endpoints, settings=settings)
    assert only == ["discount"]
    assert caps == {"prompt": 1.0, "completion": 3.0, "request": 0.0}


@pytest.mark.asyncio
async def test_a_raised_ceiling_stops_at_the_catalog_rate_under_a_spend_cap():
    endpoints = [_endpoint("list-price", 3.0, 15.0), _endpoint("dearer", 3.5, 16.0)]
    _, only, caps, _ = await _translate(_pricing(3.0, 15.0), endpoints)
    assert only == ["list-price"]
    assert caps == {"prompt": 3.0, "completion": 15.0, "request": 0.0}
    with pytest.raises(ContractError) as refused:
        await _translate(_pricing(3.0, 15.0), endpoints[1:])
    assert refused.value.code == "invalid_config"


@pytest.mark.asyncio
async def test_an_explicit_price_limit_is_never_raised_under_a_spend_cap():
    settings = {"routing": "smartfast", "smart_fast": '{"maxPromptPrice": 1, "maxCompletionPrice": 3}'}
    with pytest.raises(ContractError) as refused:
        await _translate(_pricing(3.0, 15.0), [_endpoint("vendor", 3.0, 15.0)], settings=settings)
    assert refused.value.code == "invalid_config"
