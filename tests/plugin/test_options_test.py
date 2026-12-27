# tests/plugin/test_options_test.py
"""options and test receive secrets, use one connection, and report sign-in state without credentials."""

import json

import httpx
import pytest

from subtitle_translator.backends.gemini import GeminiBackendType
from subtitle_translator.core.backends import BackendRegistry, RegisteredBackend
from subtitle_translator.plugin.contract import ContractError, TranslatorContract
from subtitle_translator.plugin.scope import PluginScope
from tests.plugin.fake_dist import HARNESS, points

CONFIG = {"settings": {}, "connection": {"id": "g", "type": "gemini", "enabled": True, "settings": {}}}


def contract_with(backend):
    contract = TranslatorContract(PluginScope.builtin())
    contract._registry = BackendRegistry([RegisteredBackend(backend.type_id, backend, "lavx-ai-subtitle-translator", "0", None)])
    return contract


@pytest.mark.asyncio
async def test_options_use_the_secrets_they_are_given():
    def handler(request):
        assert request.headers["authorization"] == "Bearer from-secrets"
        return httpx.Response(200, json={"data": [{"id": "models/gemini-2.5-flash"}]})

    contract = contract_with(GeminiBackendType(transport=httpx.MockTransport(handler)))
    choices = await contract.options("connection.settings.model", CONFIG, {"api_keys": ["from-secrets"]})
    assert choices == [{"value": "gemini-2.5-flash", "label": "gemini-2.5-flash", "description": None,
                        "prompt_price": None, "completion_price": None, "context_length": None}]


@pytest.mark.asyncio
async def test_options_without_a_key_is_auth_required():
    contract = contract_with(GeminiBackendType(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
    with pytest.raises(ContractError) as caught:
        await contract.options("connection.settings.model", CONFIG, {})
    assert caught.value.code == "auth_required"


@pytest.mark.asyncio
async def test_test_reports_a_rejected_key_as_a_result_not_a_crash():
    def handler(request):
        return httpx.Response(401, json={"error": {"message": "API key not valid."}})

    contract = contract_with(GeminiBackendType(transport=httpx.MockTransport(handler)))
    result = await contract.test(CONFIG, {"api_keys": ["bad"]})
    assert result["ok"] is False and result["code"] == "auth_required" and "bad" not in repr(result)


@pytest.mark.asyncio
async def test_a_sign_in_back_end_reports_signed_in_or_out():
    contract = TranslatorContract(PluginScope.extension(HARNESS), points())
    backend = contract.registry.get("signin")

    async def signed_out(connection, context):
        from subtitle_translator.core.backends import SignInStatus

        return SignInStatus(False, "Run the login command")

    backend.sign_in_status = signed_out
    config = {"settings": {}, "connection": {"id": "s", "type": "signin", "enabled": True, "settings": {}}}
    result = await contract.test(config, {})
    assert result["signed_in"] is False and result["ok"] is False


@pytest.mark.asyncio
async def test_a_connection_the_back_end_cannot_open_is_invalid_config_naming_the_field():
    builtin = TranslatorContract(PluginScope.builtin())
    local = {"settings": {}, "connection": {"id": "oc", "type": "openai_compatible", "enabled": True,
                                              "settings": {"preset": "lmstudio"}}}
    with pytest.raises(ContractError) as caught:
        await builtin.test(local, {})
    assert caught.value.code == "invalid_config"
    assert set(caught.value.field_errors) == {"connection.settings.model"}
    projects = {**CONFIG, "connection": {**CONFIG["connection"], "settings": {"key_projects": ["a", "b"]}}}
    with pytest.raises(ContractError) as caught:
        await builtin.test(projects, {"api_keys": ["k"]})
    assert set(caught.value.field_errors) == {"connection.settings.key_projects"}


class Holds:
    """A sink that records holds and usage; test calls report nothing else."""

    def __init__(self):
        self.events = []

    def progress(self, done, total, message):
        pass

    def heartbeat(self):
        pass

    async def reserve(self, amount, model):
        self.events.append(("reserve", amount))
        return f"hold-{len(self.events)}"

    async def usage(self, report):
        self.events.append(("usage", report["tokens"], tuple(report["reservations"])))

    async def checkpoint(self, data):
        pass


@pytest.mark.asyncio
async def test_a_paid_test_is_held_and_reported_like_a_translation():
    from tests.core.engine_fakes import ScriptedBackend, ScriptedProvider

    scripted = {"settings": {}, "connection": {"id": "c1", "type": "scripted", "enabled": True, "settings": {}}}
    sink = Holds()
    result = await contract_with(ScriptedBackend({"c1": ScriptedProvider(price=0.02)})).test(scripted, {}, sink=sink, budget=1.0)
    assert result["ok"] is True and result["tokens"] == 10
    assert sink.events == [("reserve", 0.02), ("usage", 10, ("hold-1",))]
    spent = ScriptedProvider(price=0.02)
    refused = await contract_with(ScriptedBackend({"c1": spent})).test(scripted, {}, sink=Holds(), budget=0.0)
    assert refused["ok"] is False and refused["code"] == "cancelled" and refused["reason"] == "budget_exhausted"
    assert spent.batches == []


@pytest.mark.asyncio
async def test_a_key_list_arrives_as_json_text_and_is_read_as_a_list():
    seen = []

    def handler(request):
        seen.append(request.headers["authorization"])
        return httpx.Response(200, json={"data": [{"id": "models/gemini-2.5-flash"}]})

    contract = contract_with(GeminiBackendType(transport=httpx.MockTransport(handler)))
    await contract.options("connection.settings.model", CONFIG, {"api_keys": '["first","second"]'})
    assert seen == ["Bearer first"]


def test_key_list_text_forms():
    from subtitle_translator.plugin.contract import key_list

    assert key_list('["a", " b ", "", 3]') == ["a", "b"]
    assert key_list("a\nb\r\n\n c ") == ["a", "b", "c"]
    assert key_list("single-key") == ["single-key"]
    assert key_list("123456") == ["123456"]  # a number is a key, not a JSON value
    assert key_list("[not json") == ["[not json"]


@pytest.mark.asyncio
async def test_a_translate_request_decodes_its_key_list_for_the_engine():
    from subtitle_translator.core.backends import Connection
    from subtitle_translator.plugin.contract import decode_secrets

    backend = GeminiBackendType()
    connection = Connection("g", "gemini", secrets={"api_keys": '["k1","k2"]', "other": "x"})
    decoded = decode_secrets(backend, connection)
    assert decoded.secrets == {"api_keys": ["k1", "k2"], "other": "x"}
    already = Connection("g", "gemini", secrets={"api_keys": ["k1"]})
    assert decode_secrets(backend, already).secrets == {"api_keys": ["k1"]}


@pytest.mark.asyncio
async def test_an_unreachable_server_while_listing_options_is_dependency_unavailable():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    contract = contract_with(GeminiBackendType(transport=httpx.MockTransport(handler)))
    with pytest.raises(ContractError) as caught:
        await contract.options("connection.settings.model", CONFIG, {"api_keys": ["k"]})
    assert caught.value.code == "dependency_unavailable"


@pytest.mark.asyncio
async def test_options_take_the_bare_field_key_the_host_sends():
    def handler(request):
        return httpx.Response(200, json={"data": [{"id": "models/gemini-2.5-flash"}]})

    contract = contract_with(GeminiBackendType(transport=httpx.MockTransport(handler)))
    bare = await contract.options("model", CONFIG, {"api_keys": ["k"]})
    prefixed = await contract.options("connection.settings.model", CONFIG, {"api_keys": ["k"]})
    assert bare == prefixed and bare[0]["value"] == "gemini-2.5-flash"
    with pytest.raises(ContractError) as caught:
        await contract.options("", CONFIG, {"api_keys": ["k"]})
    assert caught.value.code == "invalid_config"


@pytest.mark.asyncio
async def test_a_translation_sends_the_first_key_of_a_json_text_key_list():
    from tests.plugin.test_translate import Sink, request

    seen = []

    def handler(req):
        seen.append(req.headers["authorization"])
        content = json.dumps({"translations": [{"index": "0", "content": "Szia"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 5}})

    contract = contract_with(GeminiBackendType(transport=httpx.MockTransport(handler)))
    job = request(1)
    job["config"]["connection"] = {"id": "g", "type": "gemini", "enabled": True, "settings": {}}
    job["secrets"] = {"api_keys": '["first-key","second-key"]'}
    result = await contract.translate(job, Sink())
    assert result["status"] == "complete" and seen == ["Bearer first-key"]


@pytest.mark.asyncio
async def test_test_caps_openrouter_budget_and_disables_reasoning_for_probe():
    from subtitle_translator.core.backends import (
        BackendContext,
        BackendType,
        FieldType,
        OpenedBackend,
        SettingField,
        Validation,
    )
    from subtitle_translator.core.models import (
        ReasoningConfig,
        TranslationConfig,
    )
    from subtitle_translator.core.provider import TranslationBatch, TranslationResult

    seen: dict[str, object] = {}

    class SpyProvider:
        provider_name = "spy"
        prices_requests = True

        async def translate_batch(self, batch: TranslationBatch, config_override: TranslationConfig | None = None):
            assert config_override is not None
            seen["openrouter_max_tokens"] = seen["base"].openrouter_max_tokens
            seen["reasoning"] = config_override.reasoning
            seen["use_thinking_variant"] = config_override.use_thinking_variant
            return TranslationResult(
                translations=[{"index": "0", "content": "Hola"}],
                model_used="z-ai/glm-5.3-flash",
                total_tokens=12,
                cost=0.0001,
            )

        async def close(self):
            return None

    class SpyBackend(BackendType):
        type_id = "openrouter"
        display_name = "OpenRouter"

        def fields(self):
            return [SettingField("model", FieldType.TEXT, "Model")]

        def validate(self, settings, secrets):
            return Validation(patch=dict(settings))

        def open(self, connection, base, context: BackendContext):
            seen["base"] = base
            return OpenedBackend(
                SpyProvider(),
                base,
                TranslationConfig(
                    model="z-ai/glm-5.3-flash",
                    reasoning=ReasoningConfig(effort="low"),
                    useThinkingVariant=True,
                ),
                "z-ai/glm-5.3-flash",
            )

    cfg = {
        "settings": {},
        "connection": {"id": "c1", "type": "openrouter", "enabled": True, "settings": {"model": "z-ai/glm-5.3-flash"}},
        "limits": {"input_tokens": 4096, "output_tokens": 512},
    }
    res = await contract_with(SpyBackend()).test(cfg, {}, sink=Holds(), budget=0.01)
    assert res["ok"] is True
    assert seen["openrouter_max_tokens"] == 512
    assert seen["reasoning"] is None
    assert seen["use_thinking_variant"] is False


@pytest.mark.asyncio
async def test_test_caps_smartfast_and_minimizes_mandatory_reasoning_under_probe_budget():
    from subtitle_translator.backends.openrouter import OpenRouterProvider
    from subtitle_translator.backends.openrouter_backend import OpenRouterBackendType

    seen_bodies = []

    def handler(request):
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "z-ai/glm-5.3-flash",
                            "pricing": {"prompt": "0.0000000356", "completion": "0.0000000815"},
                            "top_provider": {"max_completion_tokens": 131072},
                            "reasoning": {
                                "mandatory": True,
                                "default_enabled": True,
                                "supported_efforts": ["max", "high", "low"],
                                "default_effort": "max",
                            },
                            "supported_parameters": [
                                "temperature",
                                "max_tokens",
                                "reasoning",
                                "response_format",
                            ],
                        }
                    ]
                },
            )
        if request.method == "GET" and request.url.path.endswith("/endpoints"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "endpoints": [
                            {
                                "tag": "cheap/fp4",
                                "provider_name": "Cheap",
                                "status": 0,
                                "pricing": {"prompt": "0.0000000356", "completion": "0.0000000815", "request": "0"},
                                "latency_last_30m": {"p50": 100},
                                "throughput_last_30m": {"p50": 100},
                                "context_length": 131072,
                                "max_completion_tokens": 131072,
                                "supported_parameters": ["temperature", "max_tokens", "reasoning", "response_format"],
                            },
                            {
                                "tag": "pricey/fp8",
                                "provider_name": "Pricey",
                                "status": 0,
                                "pricing": {"prompt": "0.00000005", "completion": "0.00000020", "request": "0"},
                                "latency_last_30m": {"p50": 50},
                                "throughput_last_30m": {"p50": 300},
                                "context_length": 131072,
                                "max_completion_tokens": 131072,
                                "supported_parameters": ["temperature", "max_tokens", "reasoning", "response_format"],
                            },
                        ]
                    }
                },
            )
        body = json.loads(request.content)
        seen_bodies.append(body)
        source = json.loads(body["messages"][-1]["content"])
        content = json.dumps(
            {"translations": [{"index": line["index"], "content": "Rendben."} for line in source]}
        )
        return httpx.Response(
            200,
            json={
                "id": "gen-1",
                "model": "z-ai/glm-5.3-flash",
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 20,
                    "total_tokens": 140,
                    "cost": 0.000006,
                },
            },
        )

    def factory(settings):
        provider = OpenRouterProvider(settings)
        provider._model_params_fetched = True
        provider._model_params_cache["z-ai/glm-5.3-flash"] = [
            "temperature",
            "max_tokens",
            "reasoning",
            "response_format",
        ]
        provider._model_reasoning_cache["z-ai/glm-5.3-flash"] = {
            "mandatory": True,
            "default_enabled": True,
            "supported_efforts": ["max", "high", "low"],
            "default_effort": "max",
        }
        provider._model_max_output_cache["z-ai/glm-5.3-flash"] = 131072
        provider._model_price_cache["z-ai/glm-5.3-flash"] = (0.0000000356, 0.0000000815)
        provider._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://openrouter.ai/api/v1"
        )
        return provider

    sink = Holds()
    cfg = {
        "settings": {},
        "connection": {
            "id": "c1",
            "type": "openrouter",
            "enabled": True,
            "settings": {
                "model": "z-ai/glm-5.3-flash",
                "routing": "smartfast",
                "reasoning": "high",
            },
        },
        "limits": {"input_tokens": 4096, "output_tokens": 512},
    }
    res = await contract_with(OpenRouterBackendType(provider_factory=factory)).test(
        cfg, {"api_key": "sk-or-test"}, sink=sink, budget=0.000188
    )
    assert res["ok"] is True
    assert len(seen_bodies) == 1
    sent = seen_bodies[0]
    assert sent["reasoning"] == {"effort": "low"}
    assert sent["max_tokens"] <= 512
    assert sent["provider"]["only"] == ["cheap/fp4"]
    max_price = {k: float(v) for k, v in sent["provider"]["max_price"].items()}
    assert max_price == {"prompt": pytest.approx(0.0356), "completion": pytest.approx(0.0815), "request": 0.0}
    reserved = [ev[1] for ev in sink.events if ev[0] == "reserve"]
    assert len(reserved) == 1 and reserved[0] <= 0.000188


@pytest.mark.asyncio
async def test_test_disables_default_enabled_optional_reasoning_under_probe_budget():
    from subtitle_translator.backends.openrouter import OpenRouterProvider
    from subtitle_translator.backends.openrouter_backend import OpenRouterBackendType

    seen_bodies = []

    def handler(request):
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "qwen/qwen3-next",
                            "pricing": {"prompt": "0.0000001", "completion": "0.0000002"},
                            "top_provider": {"max_completion_tokens": 32768},
                            "reasoning": {
                                "mandatory": False,
                                "default_enabled": True,
                                "supported_efforts": ["high", "medium", "low", "none"],
                                "default_effort": "medium",
                            },
                            "supported_parameters": [
                                "temperature",
                                "max_tokens",
                                "reasoning",
                                "response_format",
                            ],
                        }
                    ]
                },
            )
        body = json.loads(request.content)
        seen_bodies.append(body)
        source = json.loads(body["messages"][-1]["content"])
        content = json.dumps(
            {"translations": [{"index": line["index"], "content": "Rendben."} for line in source]}
        )
        return httpx.Response(
            200,
            json={
                "id": "gen-2",
                "model": "qwen/qwen3-next",
                "choices": [{"message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 15,
                    "total_tokens": 115,
                    "cost": 0.000013,
                },
            },
        )

    def factory(settings):
        provider = OpenRouterProvider(settings)
        provider._model_params_fetched = True
        provider._model_params_cache["qwen/qwen3-next"] = [
            "temperature",
            "max_tokens",
            "reasoning",
            "response_format",
        ]
        provider._model_reasoning_cache["qwen/qwen3-next"] = {
            "mandatory": False,
            "default_enabled": True,
            "supported_efforts": ["high", "medium", "low", "none"],
            "default_effort": "medium",
        }
        provider._model_max_output_cache["qwen/qwen3-next"] = 32768
        provider._model_price_cache["qwen/qwen3-next"] = (0.0000001, 0.0000002)
        provider._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://openrouter.ai/api/v1"
        )
        return provider

    cfg = {
        "settings": {},
        "connection": {
            "id": "c1",
            "type": "openrouter",
            "enabled": True,
            "settings": {"model": "qwen/qwen3-next", "reasoning": "medium", "routing": "throughput"},
        },
        "limits": {"input_tokens": 4096, "output_tokens": 512},
    }
    res = await contract_with(OpenRouterBackendType(provider_factory=factory)).test(
        cfg, {"api_key": "sk-or-test"}, sink=Holds(), budget=0.001
    )
    assert res["ok"] is True
    assert seen_bodies[0]["reasoning"] == {"effort": "none"}
    assert seen_bodies[0]["max_tokens"] <= 512


@pytest.mark.asyncio
async def test_test_caps_openrouter_probe_when_connection_max_tokens_is_zero():
    from subtitle_translator.backends.openrouter import OpenRouterProvider
    from subtitle_translator.backends.openrouter_backend import OpenRouterBackendType

    seen_bodies = []

    def handler(request):
        body = json.loads(request.content)
        seen_bodies.append(body)
        source = json.loads(body["messages"][-1]["content"])
        content = json.dumps(
            {"translations": [{"index": line["index"], "content": "Rendben."} for line in source]}
        )
        return httpx.Response(
            200,
            json={
                "id": "gen-3",
                "model": "z-ai/glm-5.3-flash",
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 15, "total_tokens": 115, "cost": 0.00001},
            },
        )

    def factory(settings):
        provider = OpenRouterProvider(settings)
        provider._model_params_fetched = True
        provider._model_params_cache["z-ai/glm-5.3-flash"] = ["temperature", "max_tokens", "response_format"]
        provider._model_max_output_cache["z-ai/glm-5.3-flash"] = 131072
        provider._model_price_cache["z-ai/glm-5.3-flash"] = (0.0000001, 0.0000002)
        provider._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://openrouter.ai/api/v1"
        )
        return provider

    cfg = {
        "settings": {},
        "connection": {
            "id": "c1",
            "type": "openrouter",
            "enabled": True,
            "settings": {"model": "z-ai/glm-5.3-flash", "max_tokens": 0, "routing": "throughput"},
        },
        "limits": {"input_tokens": 4096, "output_tokens": 512},
    }
    res = await contract_with(OpenRouterBackendType(provider_factory=factory)).test(
        cfg, {"api_key": "sk-or-test"}, sink=Holds(), budget=0.01
    )
    assert res["ok"] is True
    assert seen_bodies[0]["max_tokens"] <= 512


@pytest.mark.asyncio
async def test_test_caps_anthropic_probe_below_min_setting_without_invalid_config():
    from subtitle_translator.backends.anthropic import AnthropicBackendType

    seen_bodies = []

    def handler(request):
        body = json.loads(request.content)
        seen_bodies.append(body)
        content = json.dumps({"translations": [{"index": "0", "content": "Hola"}]})
        return httpx.Response(
            200,
            json={
                "id": "msg_probe",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": content}],
                "usage": {"input_tokens": 40, "output_tokens": 12},
            },
        )

    cfg = {
        "settings": {},
        "connection": {
            "id": "ant",
            "type": "anthropic",
            "enabled": True,
            "settings": {"model": "claude-haiku-5-5", "max_tokens": 8192},
        },
        "limits": {"input_tokens": 4096, "output_tokens": 128},
    }
    res = await contract_with(AnthropicBackendType(transport=httpx.MockTransport(handler))).test(
        cfg, {"api_key": "sk-ant-test"}
    )
    assert res["ok"] is True
    assert seen_bodies[0]["max_tokens"] == 128


@pytest.mark.asyncio
async def test_translate_applies_openrouter_defaults_for_omitted_fields_and_blocks_shortcut_override():
    from subtitle_translator.backends.openrouter import OpenRouterProvider
    from subtitle_translator.backends.openrouter_backend import OpenRouterBackendType

    seen_endpoints: list[str] = []
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/endpoints"):
            seen_endpoints.append(request.url.path)
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": "deepseek/deepseek-v4.1-flash-1214",
                        "endpoints": [
                            {
                                "provider_name": "DeepInfra",
                                "tag": "deepinfra",
                                "status": 0,
                                "context_length": 131072,
                                "max_completion_tokens": 32768,
                                "pricing": {
                                    "prompt": "0.000000034",
                                    "completion": "0.0000006",
                                    "request": "0",
                                },
                                "latency_last_30m": {"p50": 400},
                                "throughput_last_30m": {"p50": 120},
                                "supported_parameters": [
                                    "temperature",
                                    "max_tokens",
                                    "reasoning",
                                    "response_format",
                                ],
                            }
                        ],
                    }
                },
            )
        body = json.loads(request.content)
        seen_bodies.append(body)
        source = json.loads(body["messages"][-1]["content"])
        content = json.dumps(
            {"translations": [{"index": line["index"], "content": "Szia."} for line in source]}
        )
        return httpx.Response(
            200,
            json={
                "id": "gen-default",
                "model": body["model"],
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60, "cost": 0.00001},
            },
        )

    def factory(settings):
        provider = OpenRouterProvider(settings)
        provider._model_params_fetched = True
        provider._model_params_cache["deepseek/deepseek-v4.1-flash-1214"] = [
            "temperature",
            "max_tokens",
            "reasoning",
            "response_format",
        ]
        provider._model_reasoning_cache["deepseek/deepseek-v4.1-flash-1214"] = {
            "mandatory": False,
            "default_enabled": False,
            "supported_efforts": ["high", "medium", "low", "none"],
            "default_effort": "low",
        }
        provider._model_max_output_cache["deepseek/deepseek-v4.1-flash-1214"] = 32768
        provider._model_price_cache["deepseek/deepseek-v4.1-flash-1214"] = (0.000000034, 0.0000006)
        provider._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://openrouter.ai/api/v1"
        )
        return provider

    contract = contract_with(OpenRouterBackendType(provider_factory=factory))
    req = {
        "config": {
            "settings": {},
            "connection": {"id": "c-default", "type": "openrouter", "enabled": True, "settings": {}},
        },
        "secrets": {"api_key": "sk-or-test"},
        "source": {"code": "en", "name": "English"},
        "target": {"code": "hu", "name": "Hungarian"},
        "lines": [{"position": 0, "text": "Hello"}],
    }
    out = await contract.translate(req, Holds())
    assert out["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert seen_endpoints == ["/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints"]
    assert seen_bodies[0]["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert seen_bodies[0]["reasoning"] == {"effort": "low"}
    assert seen_bodies[0]["provider"]["only"] == ["deepinfra"]

    # Explicit reasoning="disabled" still suppresses reasoning on the default model.
    disabled_req = {
        **req,
        "config": {
            "settings": {},
            "connection": {
                "id": "c-disabled",
                "type": "openrouter",
                "enabled": True,
                "settings": {"reasoning": "disabled"},
            },
        },
    }
    await contract.translate(disabled_req, Holds())
    assert seen_bodies[1]["reasoning"] == {"effort": "none"}

    # A shortcut model_override against a default (omitted routing -> smartfast) connection is rejected upfront.
    bad_override_req = {**req, "model_override": "openai/gpt-5:nitro"}
    with pytest.raises(ContractError) as caught:
        await contract.translate(bad_override_req, Holds())
    assert caught.value.code == "invalid_config"
    assert "model_override" in caught.value.field_errors
    assert len(seen_bodies) == 2


@pytest.mark.asyncio
async def test_test_caps_priced_gemini_probe_and_minimizes_reasoning():
    seen_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        content = json.dumps({"translations": [{"index": "0", "content": "Hola"}]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            },
        )

    cfg = {
        "settings": {},
        "connection": {
            "id": "gem",
            "type": "gemini",
            "enabled": True,
            "settings": {
                "model": "gemini-3.1-flash-lite",
                "reasoning": "high",
                "price_input_per_million": 0.25,
                "price_output_per_million": 1.50,
            },
        },
        "limits": {"input_tokens": 4096, "output_tokens": 512},
    }
    # Bazarr+ sets probe budget from worst_case(4096, 512, 0.25, 1.50) = ~$0.0018.
    sink = Holds()
    res = await contract_with(GeminiBackendType(transport=httpx.MockTransport(handler))).test(
        cfg, {"api_keys": '["AIza-test"]'}, sink=sink, budget=0.002
    )
    assert res["ok"] is True
    assert seen_bodies[0]["max_tokens"] == 512
    assert seen_bodies[0]["reasoning_effort"] == "low"
    reserved = [ev[1] for ev in sink.events if ev[0] == "reserve"]
    assert len(reserved) == 1 and reserved[0] <= 0.002


@pytest.mark.asyncio
async def test_non_default_model_relaxes_default_smartfast_price_cap_and_handles_missing_low_effort():
    from subtitle_translator.backends.openrouter import OpenRouterProvider
    from subtitle_translator.backends.openrouter_backend import OpenRouterBackendType

    seen_bodies: list[dict] = []

    def make_endpoint(tag: str, prompt_per_m: float, completion_per_m: float, throughput: int = 80):
        return {
            "provider_name": tag.title(),
            "tag": tag,
            "status": 0,
            "context_length": 200000,
            "max_completion_tokens": 16384,
            "pricing": {
                "prompt": str(prompt_per_m / 1_000_000),
                "completion": str(completion_per_m / 1_000_000),
                "request": "0",
            },
            "latency_last_30m": {"p50": 400},
            "throughput_last_30m": {"p50": throughput},
            "supported_parameters": ["temperature", "max_tokens", "reasoning", "response_format"],
        }

    endpoints_by_model = {
        "anthropic/claude-sonnet-4.5": [
            make_endpoint("anthropic", 3.0, 15.0, throughput=90),
            # 5x price outlier must still be excluded by SmartFast's outlier filter.
            make_endpoint("outlier", 15.0, 75.0, throughput=200),
        ],
        "reasoning/optional-no-low": [make_endpoint("prov-a", 2.0, 8.0)],
        "reasoning/mandatory-no-low": [make_endpoint("prov-b", 2.0, 8.0)],
        "deepseek/deepseek-v4.1-flash-1214": [make_endpoint("overpriced-default", 5.0, 20.0)],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/endpoints"):
            model_id = request.url.path.removeprefix("/api/v1/models/").removesuffix("/endpoints")
            return httpx.Response(
                200,
                json={"data": {"id": model_id, "endpoints": endpoints_by_model[model_id]}},
            )
        body = json.loads(request.content)
        seen_bodies.append(body)
        source = json.loads(body["messages"][-1]["content"])
        content = json.dumps(
            {"translations": [{"index": line["index"], "content": "Szia."} for line in source]}
        )
        return httpx.Response(
            200,
            json={
                "id": "gen-non-default",
                "model": body["model"],
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60, "cost": 0.001},
            },
        )

    def factory(settings):
        provider = OpenRouterProvider(settings)
        provider._model_params_fetched = True
        for model_id in endpoints_by_model:
            provider._model_params_cache[model_id] = [
                "temperature",
                "max_tokens",
                "reasoning",
                "response_format",
            ]
            provider._model_max_output_cache[model_id] = 16384
        provider._model_price_cache["anthropic/claude-sonnet-4.5"] = (3e-6, 15e-6)
        provider._model_price_cache["reasoning/optional-no-low"] = (2e-6, 8e-6)
        provider._model_price_cache["reasoning/mandatory-no-low"] = (2e-6, 8e-6)
        provider._model_price_cache["deepseek/deepseek-v4.1-flash-1214"] = (5e-6, 20e-6)
        provider._model_reasoning_cache["anthropic/claude-sonnet-4.5"] = {
            "mandatory": False,
            "supported_efforts": ["high", "medium", "low"],
        }
        provider._model_reasoning_cache["reasoning/optional-no-low"] = {
            "mandatory": False,
            "supported_efforts": ["high", "medium"],
        }
        provider._model_reasoning_cache["reasoning/mandatory-no-low"] = {
            "mandatory": True,
            "supported_efforts": ["medium", "high"],
        }
        provider._model_reasoning_cache["deepseek/deepseek-v4.1-flash-1214"] = {
            "mandatory": False,
            "supported_efforts": ["high", "medium", "low", "none"],
        }
        provider._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://openrouter.ai/api/v1"
        )
        return provider

    contract = contract_with(OpenRouterBackendType(provider_factory=factory))

    def make_req(conn_id: str, settings_dict: dict, **extra):
        return {
            "config": {
                "settings": {},
                "connection": {
                    "id": conn_id,
                    "type": "openrouter",
                    "enabled": True,
                    "settings": settings_dict,
                },
            },
            "secrets": {"api_key": "sk-or-test"},
            "source": {"code": "en", "name": "English"},
            "target": {"code": "hu", "name": "Hungarian"},
            "lines": [{"position": 0, "text": "Hello"}],
            **extra,
        }

    # 1. Non-default expensive model without explicit smart_fast caps succeeds and keeps outlier filtering.
    out = await contract.translate(make_req("c-sonnet", {"model": "anthropic/claude-sonnet-4.5"}), Holds())
    assert out["status"] == "complete"
    assert seen_bodies[-1]["provider"]["only"] == ["anthropic"]
    max_price = {k: float(v) for k, v in seen_bodies[-1]["provider"]["max_price"].items()}
    assert max_price == {"prompt": 3.0, "completion": 15.0, "request": 0.0}

    # 2. Same non-default model with an active spend-cap budget also succeeds (bounded to catalog price).
    out_budget = await contract.translate(
        make_req("c-sonnet-budget", {"model": "anthropic/claude-sonnet-4.5"}, budget=1.0), Holds()
    )
    assert out_budget["status"] == "complete"
    assert seen_bodies[-1]["provider"]["only"] == ["anthropic"]

    # 3. Model override onto an expensive non-default model on a default connection also works.
    out_override = await contract.translate(
        make_req("c-override", {}, model_override="anthropic/claude-sonnet-4.5"), Holds()
    )
    assert out_override["status"] == "complete"
    assert seen_bodies[-1]["model"] == "anthropic/claude-sonnet-4.5"
    assert seen_bodies[-1]["provider"]["only"] == ["anthropic"]

    # 4. Explicit user smart_fast price cap is still strictly enforced.
    with pytest.raises(ContractError) as capped:
        await contract.translate(
            make_req(
                "c-sonnet-capped",
                {
                    "model": "anthropic/claude-sonnet-4.5",
                    "routing": "smartfast",
                    "smart_fast": '{"maxPromptPrice": 1, "maxCompletionPrice": 3}',
                },
            ),
            Holds(),
        )
    assert capped.value.code == "invalid_config"

    # 5. The default model itself still enforces the strict $1/$3 SmartFast ceiling.
    with pytest.raises(ContractError) as default_capped:
        await contract.translate(make_req("c-default-overpriced", {}), Holds())
    assert default_capped.value.code == "invalid_config"

    # 6. Optional-reasoning model omitting "low" gracefully omits default reasoning (and restores json_object).
    out_opt = await contract.translate(
        make_req("c-opt-no-low", {"model": "reasoning/optional-no-low"}), Holds()
    )
    assert out_opt["status"] == "complete"
    assert "reasoning" not in seen_bodies[-1]
    assert seen_bodies[-1]["response_format"] == {"type": "json_object"}

    # 7. Mandatory-reasoning model omitting "low" downgrades default reasoning to lowest supported effort.
    out_mand = await contract.translate(
        make_req("c-mand-no-low", {"model": "reasoning/mandatory-no-low"}), Holds()
    )
    assert out_mand["status"] == "complete"
    assert seen_bodies[-1]["reasoning"] == {"effort": "medium"}

    # 8. Explicit non-default reasoning effort ("xhigh") still fails non-retryably when unsupported.
    with pytest.raises(ContractError) as explicit_bad:
        await contract.translate(
            make_req(
                "c-explicit-bad",
                {"model": "reasoning/optional-no-low", "reasoning": "xhigh"},
            ),
            Holds(),
        )
    assert "not supported" in explicit_bad.value.message


@pytest.mark.asyncio
async def test_openrouter_explicit_low_reasoning_preserves_provenance():
    from subtitle_translator.backends.openrouter import OpenRouterProvider
    from subtitle_translator.backends.openrouter_backend import OpenRouterBackendType

    seen_bodies: list[dict] = []

    def make_endpoint(tag: str):
        return {
            "provider_name": tag.title(),
            "tag": tag,
            "status": 0,
            "context_length": 200000,
            "max_completion_tokens": 16384,
            "pricing": {"prompt": "0.000001", "completion": "0.000002", "request": "0"},
            "latency_last_30m": {"p50": 300},
            "throughput_last_30m": {"p50": 90},
            "supported_parameters": ["temperature", "max_tokens", "reasoning", "response_format"],
        }

    models = (
        "reasoning/mandatory-no-low",
        "reasoning/optional-no-low",
        "reasoning/optional-with-low",
        "reasoning/optional-unlisted-efforts",
        "deepseek/deepseek-v4.1-flash-1214",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/endpoints"):
            model_id = request.url.path.removeprefix("/api/v1/models/").removesuffix("/endpoints")
            return httpx.Response(
                200,
                json={"data": {"id": model_id, "endpoints": [make_endpoint("prov")]}},
            )
        body = json.loads(request.content)
        seen_bodies.append(body)
        source = json.loads(body["messages"][-1]["content"])
        content = json.dumps(
            {"translations": [{"index": line["index"], "content": "Szia."} for line in source]}
        )
        return httpx.Response(
            200,
            json={
                "id": f"gen-{len(seen_bodies)}",
                "model": body["model"],
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50, "cost": 0.0001},
            },
        )

    def factory(settings):
        provider = OpenRouterProvider(settings)
        provider._model_params_fetched = True
        for model_id in models:
            provider._model_params_cache[model_id] = [
                "temperature",
                "max_tokens",
                "reasoning",
                "response_format",
            ]
            provider._model_max_output_cache[model_id] = 16384
            provider._model_price_cache[model_id] = (1e-6, 2e-6)
        provider._model_reasoning_cache["reasoning/mandatory-no-low"] = {
            "mandatory": True,
            "supported_efforts": ["medium", "high"],
        }
        provider._model_reasoning_cache["reasoning/optional-no-low"] = {
            "mandatory": False,
            "supported_efforts": ["high", "medium"],
        }
        provider._model_reasoning_cache["reasoning/optional-with-low"] = {
            "mandatory": False,
            "supported_efforts": ["high", "medium", "low"],
        }
        provider._model_reasoning_cache["deepseek/deepseek-v4.1-flash-1214"] = {
            "mandatory": False,
            "supported_efforts": ["high", "medium", "low", "none"],
        }
        provider._client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://openrouter.ai/api/v1"
        )
        return provider

    contract = contract_with(OpenRouterBackendType(provider_factory=factory))

    def make_req(conn_id: str, settings_dict: dict, **extra):
        return {
            "config": {
                "settings": {},
                "connection": {
                    "id": conn_id,
                    "type": "openrouter",
                    "enabled": True,
                    "settings": settings_dict,
                },
            },
            "secrets": {"api_key": "sk-or-test"},
            "source": {"code": "en", "name": "English"},
            "target": {"code": "hu", "name": "Hungarian"},
            "lines": [{"position": 0, "text": "Hello"}],
            **extra,
        }

    # 1. Explicit reasoning="low" on a mandatory model supporting only medium/high is rejected
    #    cleanly rather than silently promoted to medium.
    with pytest.raises(ContractError) as mand_err:
        await contract.translate(
            make_req("c-mand-explicit-low", {"model": "reasoning/mandatory-no-low", "reasoning": "low"}),
            Holds(),
        )
    assert "not supported" in mand_err.value.message
    assert seen_bodies == []

    # 2. Explicit reasoning="low" on an optional model supporting only high/medium is rejected
    #    cleanly rather than silently dropped.
    with pytest.raises(ContractError) as opt_err:
        await contract.translate(
            make_req("c-opt-explicit-low", {"model": "reasoning/optional-no-low", "reasoning": "low"}),
            Holds(),
        )
    assert "not supported" in opt_err.value.message
    assert seen_bodies == []

    # 3. Explicit reasoning="low" on optional-reasoning models that allow it is preserved.
    out_opt_low = await contract.translate(
        make_req("c-opt-with-low", {"model": "reasoning/optional-with-low", "reasoning": "low"}),
        Holds(),
    )
    assert out_opt_low["status"] == "complete"
    assert seen_bodies[-1]["reasoning"] == {"effort": "low"}

    out_unlisted = await contract.translate(
        make_req("c-opt-unlisted", {"model": "reasoning/optional-unlisted-efforts", "reasoning": "low"}),
        Holds(),
    )
    assert out_unlisted["status"] == "complete"
    assert seen_bodies[-1]["reasoning"] == {"effort": "low"}

    # 4. Omitted and unset ("", None) reasoning remain default-derived and fall back cleanly
    #    on both mandatory and optional models.
    for unset_settings in (
        {"model": "reasoning/mandatory-no-low"},
        {"model": "reasoning/mandatory-no-low", "reasoning": ""},
        {"model": "reasoning/mandatory-no-low", "reasoning": None},
    ):
        out = await contract.translate(make_req("c-mand-default", unset_settings), Holds())
        assert out["status"] == "complete"
        assert seen_bodies[-1]["reasoning"] == {"effort": "medium"}

    for unset_settings in (
        {"model": "reasoning/optional-no-low"},
        {"model": "reasoning/optional-no-low", "reasoning": ""},
        {"model": "reasoning/optional-no-low", "reasoning": None},
    ):
        out = await contract.translate(make_req("c-opt-default", unset_settings), Holds())
        assert out["status"] == "complete"
        assert "reasoning" not in seen_bodies[-1]
        assert seen_bodies[-1]["response_format"] == {"type": "json_object"}

    # 5. Reusing the exact same connection id after switching from omitted to explicit "low"
    #    must not reuse a cached default-derived OpenedBackend (and vice versa).
    bodies_before = len(seen_bodies)
    with pytest.raises(ContractError) as cached_err:
        await contract.translate(
            make_req("c-mand-default", {"model": "reasoning/mandatory-no-low", "reasoning": "low"}),
            Holds(),
        )
    assert "not supported" in cached_err.value.message
    assert len(seen_bodies) == bodies_before

    out_back_to_default = await contract.translate(
        make_req("c-mand-explicit-low", {"model": "reasoning/mandatory-no-low"}),
        Holds(),
    )
    assert out_back_to_default["status"] == "complete"
    assert seen_bodies[-1]["reasoning"] == {"effort": "medium"}

    # 6. Model override preserves reasoning provenance: omitted falls back, explicit "low" rejects.
    out_override_default = await contract.translate(
        make_req("c-ov-default", {}, model_override="reasoning/mandatory-no-low"),
        Holds(),
    )
    assert out_override_default["status"] == "complete"
    assert seen_bodies[-1]["reasoning"] == {"effort": "medium"}

    bodies_before = len(seen_bodies)
    with pytest.raises(ContractError) as override_explicit_err:
        await contract.translate(
            make_req(
                "c-ov-explicit",
                {"reasoning": "low"},
                model_override="reasoning/mandatory-no-low",
            ),
            Holds(),
        )
    assert "not supported" in override_explicit_err.value.message
    assert len(seen_bodies) == bodies_before

