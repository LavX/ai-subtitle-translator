"""Tests for the CLI AI harness back ends (claude_code, codex_cli, opencode)."""

import json

import httpx
import pytest

from subtitle_translator.backends.ai_harness import (
    DEFAULT_HARNESS_URL,
    ClaudeCodeBackendType,
    CodexCliBackendType,
    OpenCodeBackendType,
)
from subtitle_translator.core.backends import BackendContext, BackendRegistry
from subtitle_translator.core.errors import InvalidConfigError
from subtitle_translator.plugin.scope import PluginScope


def test_builtin_registry_discovers_all_three_harness_backends():
    registry = BackendRegistry.discover(PluginScope.builtin().backend_scope())
    types = set(registry.types())
    assert {"claude_code", "codex_cli", "opencode"} <= types
    assert registry.get("claude_code").display_name == "Claude Code"
    assert registry.get("codex_cli").display_name == "Codex CLI"
    assert registry.get("opencode").display_name == "OpenCode"


def test_validate_normalizes_model_prefix_and_rejects_bad_ids():
    claude = ClaudeCodeBackendType()
    ok = claude.validate({"model": "sonnet", "base_url": DEFAULT_HARNESS_URL}, {})
    assert ok.ok
    assert ok.patch["model"] == "claude/sonnet"
    assert ok.patch["base_url"] == DEFAULT_HARNESS_URL.rstrip("/")

    opencode = OpenCodeBackendType()
    go = opencode.validate({"model": "opencode-go/claude-haiku-5-5"}, {})
    assert go.ok
    assert go.patch["model"] == "opencode/opencode-go/claude-haiku-5-5"

    bad = opencode.validate({"model": "../etc/passwd"}, {})
    assert not bad.ok
    assert "model" in bad.errors

    bad_ws = CodexCliBackendType().validate({"model": "gpt 5"}, {})
    assert not bad_ws.ok
    assert "model" in bad_ws.errors


@pytest.mark.asyncio
async def test_options_load_models_from_models_dev_and_fallback_offline():
    sample_catalog = {
        "anthropic": {
            "models": {
                "claude-sonnet-4-6": {
                    "name": "Claude Sonnet 4.6",
                    "release_date": "2026-02-01",
                    "limit": {"context": 200000},
                },
                "whisper-tiny": {"name": "Whisper"},
            }
        },
        "openai": {
            "models": {
                "gpt-5.4-codex": {
                    "name": "GPT-5.4 Codex",
                    "release_date": "2026-03-01",
                    "limit": {"context": 400000},
                }
            }
        },
        "opencode": {
            "models": {
                "big-pickle": {"name": "Big Pickle", "cost": {"input": 0}},
            }
        },
        "opencode-go": {
            "models": {
                "claude-haiku-5-5": {"name": "Claude Haiku 5.5", "release_date": "2026-05-01"},
            }
        },
    }

    def ok_handler(request):
        assert str(request.url) == "https://models.dev/api.json"
        return httpx.Response(200, json=sample_catalog)

    claude_choices = await ClaudeCodeBackendType(transport=httpx.MockTransport(ok_handler)).options(
        "model", {}, {}, BackendContext()
    )
    ids = [c.value for c in claude_choices]
    assert "claude/sonnet" in ids
    assert "claude/claude-sonnet-4-6" in ids
    assert not any("whisper" in mid for mid in ids)

    codex_choices = await CodexCliBackendType(transport=httpx.MockTransport(ok_handler)).options(
        "model", {}, {}, BackendContext()
    )
    assert codex_choices[0].value == "codex/gpt-5.4-codex"
    assert codex_choices[0].context_length == 400000

    # Offline fallback returns defaults when models.dev fails.
    def fail_handler(request):
        return httpx.Response(503)

    fallback = await OpenCodeBackendType(transport=httpx.MockTransport(fail_handler)).options(
        "model", {}, {}, BackendContext()
    )
    assert any(c.value == "opencode/big-pickle" for c in fallback)


@pytest.mark.asyncio
async def test_opencode_options_prefer_live_models_endpoint_with_bearer():
    seen = []

    def handler(request):
        seen.append((str(request.url), request.headers.get("authorization")))
        if str(request.url) == "https://models.dev/api.json":
            return httpx.Response(
                200,
                json={
                    "opencode-go": {
                        "models": {
                            "claude-haiku-5-5": {
                                "name": "Claude Haiku 5.5",
                                "limit": {"context": 200000},
                            }
                        }
                    }
                },
            )
        if str(request.url) == "http://127.0.0.1:19090/models/opencode":
            return httpx.Response(
                200,
                json={
                    "harness": "opencode",
                    "models": [
                        {
                            "id": "opencode/opencode-go/claude-haiku-5-5",
                            "raw_id": "opencode-go/claude-haiku-5-5",
                            "provider": "opencode-go",
                            "model": "claude-haiku-5-5",
                        },
                        {
                            "id": "opencode/big-pickle",
                            "raw_id": "opencode/big-pickle",
                            "provider": "opencode",
                            "model": "big-pickle",
                        },
                    ],
                },
            )
        return httpx.Response(404)

    choices = await OpenCodeBackendType(transport=httpx.MockTransport(handler)).options(
        "model",
        {"base_url": "http://127.0.0.1:19090/v1"},
        {"api_key": "lease-token-xyz"},
        BackendContext(),
    )
    assert ("http://127.0.0.1:19090/models/opencode", "Bearer lease-token-xyz") in seen
    assert choices[0].value == "opencode/opencode-go/claude-haiku-5-5"
    assert choices[0].label == "Claude Haiku 5.5 [OpenCode Go] (claude-haiku-5-5)"
    assert choices[0].context_length == 200000
    assert choices[1].value == "opencode/big-pickle"


@pytest.mark.asyncio
async def test_harness_open_and_test_use_display_name_and_zero_price():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"translations": [{"index": "0", "content": "Hola"}]})}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    backend = CodexCliBackendType(transport=httpx.MockTransport(handler))
    from subtitle_translator.core.backends import Connection
    from subtitle_translator.core.settings import CoreSettings
    from subtitle_translator.core.usage import UsageMeter

    conn = Connection(
        id="c1",
        backend_type="codex_cli",
        settings={"base_url": "http://127.0.0.1:19090/v1", "model": "codex/gpt-5.4"},
        secrets={"api_key": "lease-secret"},
    )
    outcome = await backend.test(conn, CoreSettings(), BackendContext(), UsageMeter())
    assert outcome.ok is True
    assert captured["url"] == "http://127.0.0.1:19090/v1/chat/completions"
    assert captured["auth"] == "Bearer lease-secret"
    assert captured["body"]["model"] == "codex/gpt-5.4"

    with pytest.raises(InvalidConfigError):
        backend.open(
            Connection(id="c2", backend_type="codex_cli", settings={"model": "../bad"}, secrets={}),
            CoreSettings(),
            BackendContext(),
        )


def test_harness_default_batch_sizes_and_overrides():
    from subtitle_translator.core.backends import Connection
    from subtitle_translator.core.settings import CoreSettings

    claude = ClaudeCodeBackendType()
    codex = CodexCliBackendType()
    opencode = OpenCodeBackendType()

    for bt, expected in ((claude, 60), (codex, 60), (opencode, 40)):
        batch_field = next(f for f in bt.fields() if f.key == "batch_size")
        assert batch_field.default == expected
        validated = bt.validate({}, {})
        assert validated.ok
        assert validated.patch["batch_size"] == expected
        opened = bt.open(
            Connection(id="c1", backend_type=bt.type_id, settings={}, secrets={}),
            CoreSettings(),
            BackendContext(),
        )
        assert opened.batch_size == expected

        override_25 = bt.open(
            Connection(id="c2", backend_type=bt.type_id, settings={"batch_size": 25}, secrets={}),
            CoreSettings(),
            BackendContext(),
        )
        assert override_25.batch_size == 25

        override_80 = bt.open(
            Connection(id="c3", backend_type=bt.type_id, settings={"batch_size": 80}, secrets={}),
            CoreSettings(),
            BackendContext(),
        )
        assert override_80.batch_size == 80
