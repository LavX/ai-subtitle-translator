"""Wire parsing and contract round-trips for transform mode and model_override."""

import pytest

from subtitle_translator.core.backends import BackendRegistry, RegisteredBackend
from subtitle_translator.core.models import (
    MAX_MODEL_OVERRIDE_CHARS,
    MAX_OVERLAP_CONTEXT,
    MAX_SYSTEM_PROMPT_CHARS,
)
from subtitle_translator.plugin.contract import ContractError, TranslatorContract
from subtitle_translator.plugin.scope import PluginScope
from subtitle_translator.plugin.wire import MAX_LINES, WireError, read_job
from tests.core.engine_fakes import ScriptedBackend, ScriptedProvider
from tests.plugin.test_translate import Sink
from tests.plugin.test_translate import request as base_request
from tests.plugin.test_wire import REQUEST


def _contract(provider):
    backend = ScriptedBackend({"c1": provider}, batch_size=10)
    contract = TranslatorContract(PluginScope.builtin())
    contract._registry = BackendRegistry(
        [RegisteredBackend("scripted", backend, "lavx-ai-subtitle-translator", "0", None)]
    )
    return contract


def test_default_request_keeps_translate_defaults():
    job, _, _ = read_job(REQUEST)
    assert job.task_mode == "translate"
    assert job.system_prompt is None
    assert job.chunk_size is None
    assert job.overlap_context == 0
    assert job.model_override is None


def test_transform_fields_round_trip_and_blank_model_override_normalizes():
    payload = {
        **REQUEST,
        "source": {"code": "en", "name": "English"},
        "target": {"code": "en", "name": "English"},
        "task_mode": "transform",
        "system_prompt": "Fix punctuation only.",
        "chunk_size": 40,
        "overlap_context": 3,
        "model_override": "  gemini-3.1-pro-preview  ",
    }
    job, _, _ = read_job(payload)
    assert job.task_mode == "transform"
    assert job.system_prompt == "Fix punctuation only."
    assert job.chunk_size == 40
    assert job.overlap_context == 3
    assert job.model_override == "gemini-3.1-pro-preview"

    blank_override = {**REQUEST, "model_override": "   ", "overlap_context": None, "chunk_size": None}
    job2, _, _ = read_job(blank_override)
    assert job2.model_override is None and job2.overlap_context == 0 and job2.chunk_size is None


@pytest.mark.parametrize(
    "patch,field",
    [
        ({"task_mode": "rewrite"}, "task_mode"),
        ({"task_mode": ""}, "task_mode"),
        ({"task_mode": 1}, "task_mode"),
        ({"task_mode": "transform"}, "system_prompt"),
        ({"task_mode": "transform", "system_prompt": None}, "system_prompt"),
        ({"task_mode": "transform", "system_prompt": "   "}, "system_prompt"),
        ({"task_mode": "transform", "system_prompt": "\x1b[31m  \x1b[0m"}, "system_prompt"),
        ({"task_mode": "transform", "system_prompt": "x" * (MAX_SYSTEM_PROMPT_CHARS + 1)}, "system_prompt"),
        ({"system_prompt": 123}, "system_prompt"),
        ({"chunk_size": 0}, "chunk_size"),
        ({"chunk_size": -1}, "chunk_size"),
        ({"chunk_size": MAX_LINES + 1}, "chunk_size"),
        ({"chunk_size": True}, "chunk_size"),
        ({"chunk_size": 10.5}, "chunk_size"),
        ({"overlap_context": -1}, "overlap_context"),
        ({"overlap_context": MAX_OVERLAP_CONTEXT + 1}, "overlap_context"),
        ({"overlap_context": False}, "overlap_context"),
        ({"overlap_context": 2.5}, "overlap_context"),
        ({"model_override": 99}, "model_override"),
        ({"model_override": "bad\x00model"}, "model_override"),
        ({"model_override": "m" * (MAX_MODEL_OVERRIDE_CHARS + 1)}, "model_override"),
    ],
)
def test_malformed_transform_wire_fields_raise_wire_error(patch, field):
    with pytest.raises(WireError) as caught:
        read_job({**REQUEST, **patch})
    assert caught.value.field == field


@pytest.mark.asyncio
async def test_contract_translate_runs_transform_and_keeps_request_field_errors_unprefixed():
    provider = ScriptedProvider()
    contract = _contract(provider)
    req = base_request(
        4,
        source={"code": "auto"},
        target={"code": "auto"},
        task_mode="transform",
        system_prompt="Normalize punctuation.",
        chunk_size=2,
        overlap_context=1,
        model_override="custom-model",
    )
    outcome = await contract.translate(req, Sink())
    assert outcome["status"] == "complete"
    assert outcome["model"] == "custom-model"
    assert len(provider.batches) == 2
    assert [line["index"] for line in provider.batches[0].context_after] == ["2"]
    assert [line["index"] for line in provider.batches[1].context_before] == ["1"]

    # Under an active budget, unknown override pricing returns invalid_config with top-level field name.
    with pytest.raises(ContractError) as caught:
        await contract.translate({**req, "budget": 1.0, "secrets": {"api_key": "top-secret-xyz"}}, Sink())
    assert caught.value.code == "invalid_config"
    assert caught.value.reason == "unknown_model_pricing"
    assert set(caught.value.field_errors) == {"model_override"}
    assert "top-secret-xyz" not in caught.value.message
