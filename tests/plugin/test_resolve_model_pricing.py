"""Tests for the generic resolve_model_pricing translator plugin operation."""

from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("bazarr_plugin_sdk")

from bazarr_plugin_sdk import PluginError  # noqa: E402

from subtitle_translator.core.backends import BackendRegistry, Choice, Connection, RegisteredBackend  # noqa: E402
from subtitle_translator.plugin.contract import ContractError, TranslatorContract  # noqa: E402
from subtitle_translator.plugin.scope import PluginScope  # noqa: E402
from subtitle_translator.plugin.sdk_binding import BuiltinTranslatorPlugin  # noqa: E402
from subtitle_translator.plugin.wire import read_pricing_request, write_model_pricing  # noqa: E402
from tests.core.engine_fakes import ScriptedBackend, ScriptedProvider  # noqa: E402


def _no_network_transport(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"Unexpected network call: {request.method} {request.url}")


def _make_contract_with_transport(backend_type: str, handler) -> TranslatorContract:
    contract = TranslatorContract(PluginScope.builtin())
    backend = contract.registry.get(backend_type)
    backend._transport = httpx.MockTransport(handler)
    return contract


def test_wire_pricing_helpers_validate_inputs_and_outputs():
    assert read_pricing_request(" OpenRouter ", " openai/gpt-4o ", {"preset": "x"}, 1, 2.5) == (
        "openrouter",
        "openai/gpt-4o",
        {"preset": "x"},
        1.0,
        2.5,
    )
    assert read_pricing_request("openrouter", "   ", None) == ("openrouter", "", {}, 0.0, 0.0)
    assert write_model_pricing(0, 1.5) == {
        "price_input_per_million": 0.0,
        "price_output_per_million": 1.5,
    }
    assert write_model_pricing(-1.0, 0.0) is None
    assert write_model_pricing(float("nan"), 1.0) is None
    assert write_model_pricing(True, 0.0) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_type", ["claude_code", "codex_cli", "opencode"])
async def test_cli_harness_backends_resolve_to_zero_without_network(backend_type: str):
    contract = _make_contract_with_transport(backend_type, _no_network_transport)
    result = await contract.resolve_model_pricing(backend_type, "any-model", {}, 5.0, 10.0)
    assert result == {"price_input_per_million": 0.0, "price_output_per_million": 0.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("preset", ["ollama", "lmstudio", "llamacpp", "vllm"])
async def test_openai_compatible_local_presets_zero_only_when_defaults_zero(preset: str):
    contract = _make_contract_with_transport("openai_compatible", _no_network_transport)
    free = await contract.resolve_model_pricing(
        "openai_compatible", "llama3.2", {"preset": preset}, 0.0, 0.0
    )
    assert free == {"price_input_per_million": 0.0, "price_output_per_million": 0.0}

    priced_in = await contract.resolve_model_pricing(
        "openai_compatible", "llama3.2", {"preset": preset}, 0.25, 0.0
    )
    assert priced_in is None

    priced_out = await contract.resolve_model_pricing(
        "openai_compatible", "llama3.2", {"preset": preset}, 0.0, 0.5
    )
    assert priced_out is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:11434/v1",
        "http://localhost./v1",
        "https://localhost/v1",
        "http://x.localhost:11434/v1",
        "http://x.localhost./v1",
        "http://foo.localhost:11434/v1",
        "HTTP://LOCALHOST.:11434/v1",
        "http://127.0.0.1:11434/v1",
        "http://[::1]:11434/v1",
        "http://10.0.0.1:11434/v1",
        "http://172.16.0.1:11434/v1",
        "http://192.168.1.5:11434/v1",
        "http://[fd00::1]:11434/v1",
        "http://169.254.1.1:11434/v1",
        "http://[fe80::1]:11434/v1",
        "http://[::ffff:10.0.0.1]:11434/v1",
    ],
)
async def test_openai_compatible_local_preset_accepts_verified_local_hosts(base_url: str):
    contract = _make_contract_with_transport("openai_compatible", _no_network_transport)
    result = await contract.resolve_model_pricing(
        "openai_compatible",
        "llama3.2",
        {"preset": "ollama", "base_url": base_url},
        0.0,
        0.0,
    )
    assert result == {"price_input_per_million": 0.0, "price_output_per_million": 0.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:bad",
        "http://localhost:99999",
        "http://localhost:0",
        "ftp://localhost",
        "http://user:pass@localhost:11434/v1",
        "http://@localhost:11434/v1",
        "http://localhost:11434/v1?x=1",
        "http://localhost:11434/v1#frag",
        "http://local host:11434/v1",
        "http://localhost:11434/\nv1",
        "http://localhost/v1\n",
        "http://localhost/v1\r",
        " http://localhost/v1",
        "http://localhost/v1 ",
        "\thttp://localhost/v1",
        "   ",
        "http://localhost..",
        "http://foo..localhost/v1",
        "http://a..b.localhost/v1",
        "http://-bad.localhost/v1",
        "http://bad-.localhost/v1",
        "http://127.0.0.1./v1",
        "http://192.0.2.1",
        "http://198.51.100.1",
        "http://203.0.113.1",
        "http://[2001:db8::1]",
        "http://0.0.0.0:11434",
        "http://[::]:11434",
        "http://100.64.0.1",
        "http://172.32.0.1",
        "http://ollama:11434/v1",
        "http://myhost:11434/v1",
        "http://foo.local:11434/v1",
        "http://foo.lan:11434/v1",
        "http://foo.internal:11434/v1",
        "http://.localhost:11434/v1",
        "http://localhost.example.com:11434/v1",
        "https://api.example.com/v1",
        "https://paid-ollama.example.com/v1",
        "http://8.8.8.8:11434/v1",
        "http://[::ffff:8.8.8.8]:11434/v1",
        "http://[::ffff:192.0.2.1]:11434/v1",
        "http://[::1/v1",
    ],
)
async def test_openai_compatible_local_preset_rejects_unverified_or_remote_hosts(base_url: str):
    contract = _make_contract_with_transport("openai_compatible", _no_network_transport)
    result = await contract.resolve_model_pricing(
        "openai_compatible",
        "llama3.2",
        {"preset": "ollama", "base_url": base_url},
        0.0,
        0.0,
    )
    assert result is None


@pytest.mark.asyncio
async def test_openai_compatible_local_preset_rejects_del_and_c1_control_characters():
    contract = _make_contract_with_transport("openai_compatible", _no_network_transport)
    backend = contract.registry.get("openai_compatible")
    opened = SimpleNamespace(
        model="base-model",
        provider=SimpleNamespace(price_input=0.0, price_output=0.0),
    )
    for codepoint in range(0x7F, 0xA0):
        base_url = f"http://localhost/v1{chr(codepoint)}"
        assert (
            await contract.resolve_model_pricing(
                "openai_compatible",
                "llama3.2",
                {"preset": "ollama", "base_url": base_url},
                0.0,
                0.0,
            )
            is None
        ), f"pricing accepted U+{codepoint:04X}"
        conn = Connection(
            "ol",
            "openai_compatible",
            settings={"preset": "ollama", "base_url": base_url, "model": "base-model"},
            secrets={},
        )
        override = await backend.resolve_model_override(
            conn, opened, "llama3.2", require_pricing=True
        )
        assert override.pricing_known is False, f"override accepted U+{codepoint:04X}"


@pytest.mark.asyncio
async def test_openai_compatible_cloud_preset_uses_models_dev_catalog():
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://models.dev/api.json"
        return httpx.Response(
            200,
            json={
                "openai": {
                    "models": {
                        "gpt-4o-mini": {
                            "name": "GPT-4o mini",
                            "cost": {"input": 0.15, "output": 0.6},
                        }
                    }
                }
            },
        )

    contract = _make_contract_with_transport("openai_compatible", handler)
    result = await contract.resolve_model_pricing(
        "openai_compatible", "gpt-4o-mini", {"preset": "openai"}, 0.0, 0.0
    )
    assert result == {"price_input_per_million": 0.15, "price_output_per_million": 0.6}


@pytest.mark.asyncio
async def test_openrouter_free_and_routing_suffix_resolution():
    free_contract = _make_contract_with_transport("openrouter", _no_network_transport)
    assert await free_contract.resolve_model_pricing(
        "openrouter", "google/gemini-2.0-flash-exp:free", {}
    ) == {"price_input_per_million": 0.0, "price_output_per_million": 0.0}
    assert await free_contract.resolve_model_pricing(
        "openrouter", "google/gemini-2.0-flash-exp:free:nitro", {}
    ) == {"price_input_per_million": 0.0, "price_output_per_million": 0.0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models")
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "anthropic/claude-3.5-sonnet",
                        "name": "Claude 3.5 Sonnet",
                        "architecture": {"output_modalities": ["text"]},
                        "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                    },
                    {
                        "id": "anthropic/claude-3.5-sonnet:nitro",
                        "name": "Claude 3.5 Sonnet Nitro",
                        "architecture": {"output_modalities": ["text"]},
                        "pricing": {"prompt": "0.000004", "completion": "0.00002"},
                    },
                    {
                        "id": "openai/gpt-4o",
                        "name": "GPT-4o",
                        "architecture": {"output_modalities": ["text"]},
                        "pricing": {"prompt": "0.0000025", "completion": "0.00001"},
                    },
                    {
                        "id": "openrouter/auto",
                        "name": "Auto",
                        "architecture": {"output_modalities": ["text"]},
                        "pricing": {"prompt": "-1", "completion": "-1"},
                    },
                ]
            },
        )

    contract = _make_contract_with_transport("openrouter", handler)
    # Exact suffix match takes precedence over base model.
    assert await contract.resolve_model_pricing(
        "openrouter", "anthropic/claude-3.5-sonnet:nitro", {}
    ) == {"price_input_per_million": 4.0, "price_output_per_million": 20.0}

    # Supported routing suffixes fall back to base model pricing.
    for suffix in ("nitro", "floor", "online", "exacto", "extended"):
        resolved = await contract.resolve_model_pricing("openrouter", f"openai/gpt-4o:{suffix}", {})
        assert resolved == {"price_input_per_million": 2.5, "price_output_per_million": 10.0}

    # Unsupported suffixes are not stripped.
    assert await contract.resolve_model_pricing("openrouter", "openai/gpt-4o:thinking", {}) is None
    # Negative sentinel pricing fails closed to None.
    assert await contract.resolve_model_pricing("openrouter", "openrouter/auto", {}) is None
    # Unknown model returns None.
    assert await contract.resolve_model_pricing("openrouter", "openai/does-not-exist", {}) is None


@pytest.mark.asyncio
async def test_anthropic_and_gemini_resolve_from_models_dev():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "anthropic": {
                    "models": {"claude-sonnet-4-5": {"cost": {"input": 3.0, "output": 15.0}}}
                },
                "google": {"models": {"gemini-2.5-flash": {"cost": {"input": 0.3, "output": 2.5}}}},
            },
        )

    ant = _make_contract_with_transport("anthropic", handler)
    assert await ant.resolve_model_pricing("anthropic", "claude-sonnet-4-5", {}) == {
        "price_input_per_million": 3.0,
        "price_output_per_million": 15.0,
    }
    gem = _make_contract_with_transport("gemini", handler)
    assert await gem.resolve_model_pricing("gemini", "gemini-2.5-flash", {}) == {
        "price_input_per_million": 0.3,
        "price_output_per_million": 2.5,
    }


@pytest.mark.asyncio
async def test_default_backend_uses_options_and_sdk_binding_delegates():
    class PricedScriptedBackend(ScriptedBackend):
        async def options(self, field, settings, secrets, context):
            assert secrets == {}
            if field == "model":
                return [Choice("custom-m", "Custom", prompt_price=1.2, completion_price=3.4)]
            return []

    plugin = BuiltinTranslatorPlugin()
    plugin._contract._registry = BackendRegistry(
        [
            RegisteredBackend(
                "scripted",
                PricedScriptedBackend({"c1": ScriptedProvider()}),
                "lavx-ai-subtitle-translator",
                "0",
                None,
            )
        ]
    )
    assert await plugin.resolve_model_pricing("scripted", "custom-m", {}) == {
        "price_input_per_million": 1.2,
        "price_output_per_million": 3.4,
    }
    assert await plugin.resolve_model_pricing("scripted", "missing", {}) is None
    assert await plugin.resolve_model_pricing("scripted", "   ", {}) is None

    with pytest.raises(PluginError) as err:
        await plugin.resolve_model_pricing("unknown-backend", "custom-m", {})
    assert err.value.code == "invalid_config"

    with pytest.raises(ContractError) as cerr:
        await plugin._contract.resolve_model_pricing("scripted", "bad\nmodel", {})
    assert cerr.value.code == "invalid_config"
