"""Transform mode across all seven backends and fail-closed model_override pricing."""

import asyncio
import json

import httpx
import pytest

from subtitle_translator.backends.ai_harness import (
    ClaudeCodeBackendType,
    CodexCliBackendType,
    OpenCodeBackendType,
)
from subtitle_translator.backends.anthropic import AnthropicBackendType
from subtitle_translator.backends.gemini import GeminiBackendType
from subtitle_translator.backends.openai_compatible import OpenAICompatibleBackendType
from subtitle_translator.backends.openrouter import OpenRouterProvider
from subtitle_translator.backends.openrouter_backend import OpenRouterBackendType
from subtitle_translator.core.backends import BackendRegistry, Connection, RegisteredBackend
from subtitle_translator.core.context import Language
from subtitle_translator.core.engine import (
    EngineError,
    EngineEvents,
    Line,
    TranslationEngine,
    TranslationJob,
)
from subtitle_translator.core.errors import ErrorKind
from subtitle_translator.core.settings import CoreSettings

ENGLISH = Language("en", "English")
BASE = CoreSettings(max_retries=0, retry_delay=0.0, request_timeout=5.0, parallel_batches_per_job=1)


def _engine_for(backend) -> TranslationEngine:
    registry = BackendRegistry(
        [RegisteredBackend(backend.type_id, backend, "lavx-ai-subtitle-translator", "0", None)]
    )
    return TranslationEngine(registry, BASE)


def _openai_ok(translations: list[dict[str, str]], *, prompt: int = 100, completion: int = 50, cost=None):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}
    if cost is not None:
        usage["cost"] = cost
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": json.dumps({"translations": translations})}}],
            "usage": usage,
        },
    )


def _anthropic_ok(translations: list[dict[str, str]], *, model: str, inp: int = 100, outp: int = 50):
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": model,
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": json.dumps({"translations": translations})}],
            "usage": {"input_tokens": inp, "output_tokens": outp},
        },
    )


def _extract_system_text(body: dict) -> str:
    if "system" in body:
        return body["system"]
    sys_content = body["messages"][0]["content"]
    if isinstance(sys_content, list):
        return "".join(part["text"] for part in sys_content if part.get("type") == "text")
    return sys_content


def _extract_user_text(body: dict) -> str:
    return body["messages"][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend_type",
    [
        "openrouter",
        "anthropic",
        "gemini",
        "openai_compatible",
        "claude_code",
        "codex_cli",
        "opencode",
    ],
)
async def test_transform_mode_across_all_seven_backends(backend_type, caplog):
    seen_requests: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_requests.append((str(request.url), dict(request.headers), body))
        payload = json.loads(_extract_user_text(body))
        assert set(payload) == {"context_before", "lines", "context_after"}
        # Include an echoed context item to confirm it is dropped from final output.
        replies = [{"index": item["index"], "content": item["content"]} for item in payload["lines"]]
        if payload["context_before"]:
            replies.insert(0, {"index": payload["context_before"][0]["index"], "content": "NOPE"})
        if backend_type == "anthropic":
            return _anthropic_ok(replies, model=body["model"])
        return _openai_ok(replies, cost=0.0 if backend_type == "openrouter" else None)

    transport = httpx.MockTransport(handler)
    if backend_type == "openrouter":
        def make_provider(core):
            prov = OpenRouterProvider(core)
            prov._model_params_fetched = True
            prov._model_price_cache["google/gemini-2.5-flash-lite"] = (1e-7, 4e-7)
            prov._client = httpx.AsyncClient(transport=transport, base_url=core.openrouter_api_base)
            return prov

        backend = OpenRouterBackendType(provider_factory=make_provider)
        conn = Connection("or", "openrouter", settings={"model": "google/gemini-2.5-flash-lite"}, secrets={"api_key": "sk-or-secret"})
    elif backend_type == "anthropic":
        backend = AnthropicBackendType(transport=transport)
        conn = Connection("ant", "anthropic", settings={"model": "claude-haiku-5-5"}, secrets={"api_key": "sk-ant-secret"})
    elif backend_type == "gemini":
        backend = GeminiBackendType(transport=transport)
        conn = Connection("gem", "gemini", settings={"model": "gemini-2.5-flash"}, secrets={"api_keys": ["AIza-secret"]})
    elif backend_type == "openai_compatible":
        backend = OpenAICompatibleBackendType(transport=transport)
        conn = Connection(
            "oai",
            "openai_compatible",
            settings={"preset": "ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen3:8b"},
            secrets={},
        )
    elif backend_type == "claude_code":
        backend = ClaudeCodeBackendType(transport=transport)
        conn = Connection(
            "cc",
            "claude_code",
            settings={"base_url": "http://127.0.0.1:19090/v1", "model": "claude/sonnet"},
            secrets={"api_key": "lease-cc"},
        )
    elif backend_type == "codex_cli":
        backend = CodexCliBackendType(transport=transport)
        conn = Connection(
            "cx",
            "codex_cli",
            settings={"base_url": "http://127.0.0.1:19090/v1", "model": "codex/gpt-5.4"},
            secrets={"api_key": "lease-cx"},
        )
    else:
        backend = OpenCodeBackendType(transport=transport)
        conn = Connection(
            "oc",
            "opencode",
            settings={"base_url": "http://127.0.0.1:19090/v1", "model": "opencode/big-pickle"},
            secrets={"api_key": "lease-oc"},
        )

    job = TranslationJob(
        source=ENGLISH,
        target=ENGLISH,
        lines=[Line(0, "First"), Line(1, "Second"), Line(2, "Third")],
        task_mode="transform",
        system_prompt="Repair OCR typos only.",
        chunk_size=2,
        overlap_context=1,
    )
    with caplog.at_level("WARNING"):
        outcome = await _engine_for(backend).attempt(job, conn)

    assert outcome.status == "complete"
    assert [line.text for line in outcome.lines] == ["First", "Second", "Third"]
    assert len(seen_requests) == 2
    for _, _, body in seen_requests:
        system_text = _extract_system_text(body)
        assert system_text.startswith("Repair OCR typos only.")
        assert "SECURITY:" in system_text
        assert "expert subtitle translator" not in system_text
    first_user = json.loads(_extract_user_text(seen_requests[0][2]))
    second_user = json.loads(_extract_user_text(seen_requests[1][2]))
    assert first_user["context_before"] == []
    assert [x["index"] for x in first_user["lines"]] == ["0", "1"]
    assert first_user["context_after"] == [{"index": "2", "content": "Third"}]
    assert second_user["context_before"] == [{"index": "1", "content": "Second"}]
    assert [x["index"] for x in second_user["lines"]] == ["2"]
    assert second_user["context_after"] == []
    # Unchanged-translation warning is suppressed in transform mode.
    assert "SAFETY CHECK" not in caplog.text


@pytest.mark.asyncio
async def test_default_translate_payload_is_bare_array_across_all_three_transports():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen.append(body)
        if "system" in body:
            return _anthropic_ok([{"index": "0", "content": "Szia"}], model=body["model"])
        return _openai_ok([{"index": "0", "content": "Szia"}], cost=0.0)

    transport = httpx.MockTransport(handler)
    def make_or(core):
        prov = OpenRouterProvider(core)
        prov._model_params_fetched = True
        prov._model_price_cache["google/gemini-2.5-flash-lite"] = (1e-7, 4e-7)
        prov._client = httpx.AsyncClient(transport=transport, base_url=core.openrouter_api_base)
        return prov

    cases = [
        (OpenRouterBackendType(provider_factory=make_or), Connection("or", "openrouter", settings={"model": "google/gemini-2.5-flash-lite"}, secrets={"api_key": "k"})),
        (AnthropicBackendType(transport=transport), Connection("ant", "anthropic", settings={"model": "claude-haiku-5-5"}, secrets={"api_key": "k"})),
        (OpenAICompatibleBackendType(transport=transport), Connection("oai", "openai_compatible", settings={"preset": "ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "m"})),
    ]
    job = TranslationJob(source=ENGLISH, target=Language("hu", "Hungarian"), lines=[Line(0, "Hi")])
    for backend, conn in cases:
        await _engine_for(backend).attempt(job, conn)
    assert len(seen) == 3
    for body in seen:
        assert _extract_user_text(body) == '[{"index": "0", "content": "Hi"}]'
        assert "expert subtitle translator" in _extract_system_text(body)


@pytest.mark.asyncio
async def test_anthropic_model_override_pricing_and_fail_closed():
    calls: list[str] = []
    catalog = {
        "anthropic": {
            "models": {
                "claude-sonnet-5-5": {
                    "cost": {"input": 3.0, "output": 15.0},
                    "limit": {"output": 8192},
                },
                "claude-partial": {"cost": {"input": 1.0}},
                "claude-free": {"cost": {"input": 0, "output": 0}},
            }
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if str(request.url) == "https://models.dev/api.json":
            return httpx.Response(200, json=catalog)
        body = json.loads(request.content.decode())
        assert request.headers["x-api-key"] == "sk-ant-bound"
        return _anthropic_ok([{"index": "0", "content": "Hi."}], model=body["model"], inp=1_000_000, outp=1_000_000)

    engine = _engine_for(AnthropicBackendType(transport=httpx.MockTransport(handler)))
    conn = Connection(
        "ant",
        "anthropic",
        settings={
            "model": "claude-haiku-5-5",
            "max_tokens": 1000,
            "price_input_per_million": 1.0,
            "price_output_per_million": 5.0,
        },
        secrets={"api_key": "sk-ant-bound"},
    )

    # Known override replaces stale Haiku pricing ($1/$5 -> $3/$15).
    job = TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="claude-sonnet-5-5", budget=100.0)
    outcome = await engine.attempt(job, conn)
    assert outcome.model == "claude-sonnet-5-5"
    assert outcome.cost == pytest.approx(18.0)

    # Budget that covered Haiku ($0.005) cannot cover Sonnet ($0.015).
    calls.clear()
    tight = TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="claude-sonnet-5-5", budget=0.01)
    with pytest.raises(EngineError) as caught:
        await engine.attempt(tight, conn)
    assert caught.value.kind is ErrorKind.CANCELLED and caught.value.reason == "budget_exhausted"
    assert not any("api.anthropic.com" in url for url in calls)

    # Unknown and partially priced models fail closed under any active budget (including 0.0).
    for bad_model, budget in [("claude-unknown-9", 5.0), ("claude-partial", 5.0), ("claude-unknown-9", 0.0)]:
        calls.clear()
        with pytest.raises(EngineError) as caught:
            await engine.attempt(
                TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override=bad_model, budget=budget),
                conn,
            )
        assert caught.value.kind is ErrorKind.INVALID_CONFIG
        assert caught.value.reason == "unknown_model_pricing"
        assert "model_override" in caught.value.field_errors
        assert not any("api.anthropic.com" in url for url in calls)

    # Known $0/$0 model passes even when budget is 0.0.
    free_outcome = await engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="claude-free", budget=0.0),
        conn,
    )
    assert free_outcome.model == "claude-free" and free_outcome.cost == 0.0

    # Without a spend cap, unknown override runs and does not inherit stale Haiku prices.
    uncapped = await engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="claude-unknown-9", budget=None),
        conn,
    )
    assert uncapped.model == "claude-unknown-9" and uncapped.cost == 0.0

    # Same model as configured does not fetch models.dev and keeps configured pricing.
    calls.clear()
    same = await engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="claude-haiku-5-5", budget=100.0),
        conn,
    )
    assert same.cost == pytest.approx(6.0)
    assert "https://models.dev/api.json" not in calls

    # Unpriced base connection ($0/$0) overridden to priced model enforces resolved price.
    unpriced_conn = Connection(
        "ant-free",
        "anthropic",
        settings={"model": "claude-haiku-5-5", "max_tokens": 1000},
        secrets={"api_key": "sk-ant-bound"},
    )
    with pytest.raises(EngineError) as caught:
        await engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="claude-sonnet-5-5", budget=0.01),
            unpriced_conn,
        )
    assert caught.value.kind is ErrorKind.CANCELLED and caught.value.reason == "budget_exhausted"


@pytest.mark.asyncio
async def test_anthropic_model_override_clamps_max_tokens_and_reservation_to_ceiling():
    sent_bodies: list[dict] = []
    reserved: list[float] = []
    catalog = {
        "anthropic": {
            "models": {
                "claude-small-output": {
                    "cost": {"input": 1.0, "output": 10.0},
                    "limit": {"output": 4096},
                },
                "claude-large-output": {
                    "cost": {"input": 1.0, "output": 10.0},
                    "limit": {"output": 65536},
                },
            }
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://models.dev/api.json":
            return httpx.Response(200, json=catalog)
        body = json.loads(request.content.decode())
        sent_bodies.append(body)
        return _anthropic_ok([{"index": "0", "content": "Hi."}], model=body["model"], inp=10, outp=5)

    async def on_reserve(amount: float, model: str) -> str:
        reserved.append(amount)
        return f"hold-{len(reserved)}"

    engine = _engine_for(AnthropicBackendType(transport=httpx.MockTransport(handler)))
    conn = Connection(
        "ant-big",
        "anthropic",
        settings={
            "model": "claude-opus-5-5",
            "max_tokens": 32768,
            "price_input_per_million": 1.0,
            "price_output_per_million": 10.0,
        },
        secrets={"api_key": "sk-ant-bound"},
    )
    events = EngineEvents(on_reserve=on_reserve)

    # Overriding to a model with a smaller output ceiling clamps both max_tokens and reservation.
    # At $10/1M output, 4096 tokens is ~$0.041 (fits inside $0.10), whereas 32768 would be ~$0.328.
    outcome = await engine.attempt(
        TranslationJob(
            source=ENGLISH,
            target=ENGLISH,
            lines=[Line(0, "Hi")],
            model_override="claude-small-output",
            budget=0.10,
        ),
        conn,
        events=events,
    )
    assert outcome.model == "claude-small-output"
    assert sent_bodies[-1]["max_tokens"] == 4096
    assert reserved[-1] < 0.05

    # Overriding to a model with a larger ceiling never raises max_tokens above the connection setting.
    await engine.attempt(
        TranslationJob(
            source=ENGLISH,
            target=ENGLISH,
            lines=[Line(0, "Hi")],
            model_override="claude-large-output",
            budget=1.0,
        ),
        conn,
        events=events,
    )
    assert sent_bodies[-1]["max_tokens"] == 32768


@pytest.mark.asyncio
async def test_anthropic_concurrent_overrides_do_not_bleed_prices():
    catalog = {"anthropic": {"models": {"claude-opus-5-5": {"cost": {"input": 10.0, "output": 30.0}}}}}
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://models.dev/api.json":
            return httpx.Response(200, json=catalog)
        body = json.loads(request.content.decode())
        if body["model"] == "claude-opus-5-5":
            entered.set()
            await release.wait()
        return _anthropic_ok([{"index": "0", "content": "Hi"}], model=body["model"], inp=1_000_000, outp=0)

    engine = _engine_for(AnthropicBackendType(transport=httpx.MockTransport(handler)))
    conn = Connection(
        "ant",
        "anthropic",
        settings={"model": "claude-haiku-5-5", "max_tokens": 1000, "price_input_per_million": 1.0, "price_output_per_million": 0.0},
        secrets={"api_key": "k"},
    )
    opus_task = asyncio.create_task(
        engine.attempt(TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="claude-opus-5-5", budget=50.0), conn)
    )
    await entered.wait()
    haiku_outcome = await engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], budget=50.0), conn
    )
    release.set()
    opus_outcome = await opus_task
    assert haiku_outcome.cost == pytest.approx(1.0)
    assert opus_outcome.cost == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_openrouter_model_override_pricing_and_fail_closed():
    sent: list[tuple[str, dict | None]] = []
    catalog = {
        "data": [
            {
                "id": "openai/gpt-5",
                "supported_parameters": ["temperature", "max_tokens", "response_format"],
                "top_provider": {"max_completion_tokens": 16384},
                "pricing": {"prompt": "0.000005", "completion": "0.000015"},
            },
            {
                "id": "openai/no-ceiling",
                "supported_parameters": ["temperature", "response_format"],
                "pricing": {"prompt": "0.000001", "completion": "0.000002"},
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            sent.append(("GET /models", None))
            return httpx.Response(200, json=catalog)
        body = json.loads(request.content.decode())
        sent.append(("POST /chat/completions", body))
        return _openai_ok([{"index": "0", "content": "Hi"}], cost=0.002)

    transport = httpx.MockTransport(handler)

    def make_provider(core):
        prov = OpenRouterProvider(core)
        prov._client = httpx.AsyncClient(transport=transport, base_url=core.openrouter_api_base)
        return prov

    backend = OpenRouterBackendType(provider_factory=make_provider, transport=transport)
    engine = _engine_for(backend)
    conn = Connection(
        "or",
        "openrouter",
        settings={"model": "google/gemini-2.5-flash-lite", "max_tokens": 1000},
        secrets={"api_key": "sk-or-secret"},
    )

    # Known override resolves pricing from /models and caps provider.max_price.
    outcome = await engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="openai/gpt-5", budget=1.0),
        conn,
    )
    assert outcome.model == "openai/gpt-5"
    post_body = next(body for kind, body in sent if kind == "POST /chat/completions")
    assert post_body["model"] == "openai/gpt-5"
    max_price = {k: float(v) for k, v in post_body["provider"]["max_price"].items()}
    assert max_price == {"prompt": 5.0, "completion": 15.0, "request": 0.0}

    # Unknown override fails closed under active budget with zero completion calls.
    sent.clear()
    with pytest.raises(EngineError) as caught:
        await engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="unknown/expensive", budget=1.0),
            conn,
        )
    assert caught.value.kind is ErrorKind.INVALID_CONFIG and caught.value.reason == "unknown_model_pricing"
    assert not any(kind == "POST /chat/completions" for kind, _ in sent)

    # Known price with max_tokens=0 and no model output ceiling fails closed under active budget.
    unbounded_conn = Connection(
        "or-unbounded",
        "openrouter",
        settings={"model": "google/gemini-2.5-flash-lite", "max_tokens": 0},
        secrets={"api_key": "sk-or-secret"},
    )
    sent.clear()
    with pytest.raises(EngineError) as caught:
        await engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="openai/no-ceiling", budget=1.0),
            unbounded_conn,
        )
    assert caught.value.kind is ErrorKind.INVALID_CONFIG and caught.value.reason == "unknown_model_pricing"
    assert not any(kind == "POST /chat/completions" for kind, _ in sent)

    # :free variant is allowed under zero budget.
    free_out = await engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="meta/llama:free", budget=0.0),
        conn,
    )
    assert free_out.model == "meta/llama:free"

    # Retired alias resolving to the configured model does not require catalog pricing.
    same_conn = Connection(
        "or-same",
        "openrouter",
        settings={"model": "google/gemini-2.5-flash", "max_tokens": 1000},
        secrets={"api_key": "sk-or-secret"},
    )
    same_out = await engine.attempt(
        TranslationJob(
            source=ENGLISH,
            target=ENGLISH,
            lines=[Line(0, "Hi")],
            model_override="google/gemini-2.5-flash-preview-09-2025",
            budget=1.0,
        ),
        same_conn,
    )
    assert same_out.model == "google/gemini-2.5-flash"

    # SmartFast rejects override carrying :nitro shortcut.
    sf_conn = Connection(
        "or-sf",
        "openrouter",
        settings={"model": "openai/gpt-5", "routing": "smartfast"},
        secrets={"api_key": "sk-or-secret"},
    )
    with pytest.raises(EngineError) as caught:
        await engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="openai/gpt-5:nitro"),
            sf_conn,
        )
    assert caught.value.kind is ErrorKind.INVALID_CONFIG and "model_override" in caught.value.field_errors


@pytest.mark.asyncio
async def test_gemini_and_openai_compatible_and_harness_model_overrides():
    seen_urls: list[str] = []
    seen_bodies: list[dict] = []
    catalog = {
        "google": {
            "models": {
                "gemini-3.1-pro-preview": {"cost": {"input": 2.0, "output": 12.0}, "limit": {"output": 1000}},
                "gemini-no-limit": {"cost": {"input": 2.0, "output": 12.0}},
            }
        },
        "openai": {
            "models": {
                "gpt-5": {"cost": {"input": 2.0, "output": 8.0}, "limit": {"output": 2000}},
            }
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if str(request.url) == "https://models.dev/api.json":
            return httpx.Response(200, json=catalog)
        body = json.loads(request.content.decode())
        seen_bodies.append(body)
        return _openai_ok([{"index": "0", "content": "Hi"}], prompt=500_000, completion=500_000)

    transport = httpx.MockTransport(handler)

    # Gemini: known override strips models/, uses catalog price and limit.output.
    gem_engine = _engine_for(GeminiBackendType(transport=transport))
    gem_conn = Connection("gem", "gemini", settings={"model": "gemini-2.5-flash"}, secrets={"api_keys": ["k"]})
    gem_out = await gem_engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="models/gemini-3.1-pro-preview", budget=20.0),
        gem_conn,
    )
    assert gem_out.model == "gemini-3.1-pro-preview"
    assert gem_out.cost == pytest.approx(7.0)

    # Gemini: unknown override fails closed under budget.
    seen_urls.clear()
    with pytest.raises(EngineError) as caught:
        await gem_engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="gemini-99-unknown", budget=1.0),
            gem_conn,
        )
    assert caught.value.kind is ErrorKind.INVALID_CONFIG and caught.value.reason == "unknown_model_pricing"
    assert not any("generativelanguage.googleapis.com" in u for u in seen_urls)

    # Gemini: priced override without known output ceiling fails closed under budget.
    with pytest.raises(EngineError) as caught:
        await gem_engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="gemini-no-limit", budget=1.0),
            gem_conn,
        )
    assert caught.value.kind is ErrorKind.INVALID_CONFIG
    assert caught.value.reason == "unknown_model_pricing"

    # Gemini: same model with models/ prefix does not fetch models.dev.
    seen_urls.clear()
    await gem_engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="models/gemini-2.5-flash", budget=1.0),
        gem_conn,
    )
    assert "https://models.dev/api.json" not in seen_urls

    # OpenAI-compatible cloud preset: resolves pricing, fails closed on unknown, allows uncapped.
    oai_engine = _engine_for(OpenAICompatibleBackendType(transport=transport))
    oai_conn = Connection(
        "oai",
        "openai_compatible",
        settings={
            "preset": "openai",
            "model": "gpt-5-mini",
            "max_tokens": 1000,
            "price_input_per_million": 0.1,
            "price_output_per_million": 0.4,
        },
        secrets={"api_key": "sk-oai"},
    )
    oai_out = await oai_engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="gpt-5", budget=20.0),
        oai_conn,
    )
    assert oai_out.model == "gpt-5" and oai_out.cost == pytest.approx(5.0)
    with pytest.raises(EngineError) as caught:
        await oai_engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="gpt-99", budget=1.0),
            oai_conn,
        )
    assert caught.value.reason == "unknown_model_pricing"
    uncapped_oai = await oai_engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="gpt-99", budget=None),
        oai_conn,
    )
    assert uncapped_oai.cost == 0.0

    # Custom preset fails closed under budget.
    custom_conn = Connection(
        "cust",
        "openai_compatible",
        settings={"preset": "custom", "base_url": "https://proxy.example.com/v1", "model": "m1"},
    )
    with pytest.raises(EngineError) as caught:
        await oai_engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="m2", budget=1.0),
            custom_conn,
        )
    assert caught.value.reason == "unknown_model_pricing"

    # Local unpriced Ollama preset allows override under budget; priced or remote Ollama fails closed.
    ollama_local = Connection(
        "ol-local",
        "openai_compatible",
        settings={"preset": "ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "m1"},
    )
    ol_out = await oai_engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="m2", budget=1.0),
        ollama_local,
    )
    assert ol_out.model == "m2" and ol_out.cost == 0.0

    ollama_remote = Connection(
        "ol-remote",
        "openai_compatible",
        settings={"preset": "ollama", "base_url": "https://paid.example.com/v1", "model": "m1"},
    )
    with pytest.raises(EngineError) as caught:
        await oai_engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="m2", budget=1.0),
            ollama_remote,
        )
    assert caught.value.reason == "unknown_model_pricing"

    # Unverified single-label and DNS-suffix hosts also fail closed under budget.
    for unverified_url in ("http://ollama:11434/v1", "http://foo.local:11434/v1", "http://foo.internal:11434/v1"):
        ollama_unverified = Connection(
            "ol-unverified",
            "openai_compatible",
            settings={"preset": "ollama", "base_url": unverified_url, "model": "m1"},
        )
        with pytest.raises(EngineError) as caught:
            await oai_engine.attempt(
                TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="m2", budget=1.0),
                ollama_unverified,
            )
        assert caught.value.reason == "unknown_model_pricing"

    ollama_priced = Connection(
        "ol-priced",
        "openai_compatible",
        settings={
            "preset": "ollama",
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "m1",
            "price_input_per_million": 1.0,
        },
    )
    with pytest.raises(EngineError) as caught:
        await oai_engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="m2", budget=1.0),
            ollama_priced,
        )
    assert caught.value.reason == "unknown_model_pricing"

    # CLI harness normalizes prefix, runs under budget, and rejects unsafe ids.
    cc_engine = _engine_for(ClaudeCodeBackendType(transport=transport))
    cc_conn = Connection(
        "cc",
        "claude_code",
        settings={"base_url": "http://127.0.0.1:19090/v1", "model": "claude/sonnet"},
        secrets={"api_key": "lease-token"},
    )
    cc_out = await cc_engine.attempt(
        TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="haiku", budget=1.0),
        cc_conn,
    )
    assert cc_out.model == "claude/haiku"
    assert seen_bodies[-1]["model"] == "claude/haiku"
    with pytest.raises(EngineError) as caught:
        await cc_engine.attempt(
            TranslationJob(source=ENGLISH, target=ENGLISH, lines=[Line(0, "Hi")], model_override="../etc/passwd"),
            cc_conn,
        )
    assert caught.value.kind is ErrorKind.INVALID_CONFIG and "model_override" in caught.value.field_errors
