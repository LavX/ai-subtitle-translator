"""The bazarr.translator.v1 classes on bazarr-plugin-sdk. The only module that imports the SDK.

SDK names used (bazarr-plugin-sdk 0.1.0):

| Name | Where |
| --- | --- |
| ``TranslatorPlugin``, ``KIND_API`` | ``bazarr_plugin_sdk.translator.v1`` |
| ``PluginContext`` (``progress``, ``heartbeat``, ``reserve``, ``usage``, ``checkpoint``, ``cancelled``, ``budget``, ``data_dir``, ``temp_dir``, ``artifacts_dir``, ``heartbeat_interval``) | ``bazarr_plugin_sdk`` |
| ``PluginError(code, message, *, retry_after, field_errors, reason)`` | ``bazarr_plugin_sdk`` |
| ``ERROR_CODES`` | ``bazarr_plugin_sdk`` |
| ``run_conformance`` | ``bazarr_plugin_sdk.testing`` |

The host carries its own copy of the SDK and puts it on the worker's path, so the package does
not depend on it at run time.
"""

import asyncio
import logging
import time
from collections.abc import Callable
from typing import ClassVar

from bazarr_plugin_sdk import ERROR_CODES, PluginContext, PluginError
from bazarr_plugin_sdk.translator.v1 import TranslatorPlugin

from subtitle_translator.core.backends import BackendContext
from subtitle_translator.core.errors import ErrorKind, TranslationProviderError
from subtitle_translator.core.usage import BudgetExhaustedError
from subtitle_translator.plugin.contract import ContractError, TranslatorContract
from subtitle_translator.plugin.scope import PluginScope

logger = logging.getLogger(__name__)

# Must exceed bazarr_plugin_sdk.context.PROGRESS_MIN_INTERVAL (0.1s) so trailing-edge
# progress updates are never dropped by the SDK's leading-edge throttle.
PROGRESS_FLUSH_INTERVAL = 0.12


class _SdkSink:
    def __init__(
        self,
        ctx: PluginContext,
        *,
        min_interval: float = PROGRESS_FLUSH_INTERVAL,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ctx = ctx
        self._min_interval = min_interval
        self._clock = clock
        self._last_sent: float | None = None
        self._pending: tuple[int, int, str] | None = None
        self._timer: asyncio.TimerHandle | None = None

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _flush_pending(self) -> None:
        self._cancel_timer()
        pending = self._pending
        self._pending = None
        if pending is None or self._ctx.cancelled.is_set():
            return
        self._last_sent = self._clock()
        self._ctx.progress(*pending)

    def progress(self, done: int, total: int, message: str) -> None:
        now = self._clock()
        if (
            done >= total
            or self._last_sent is None
            or (now - self._last_sent) >= self._min_interval
        ):
            self._cancel_timer()
            self._pending = None
            self._last_sent = now
            self._ctx.progress(done, total, message)
            return
        self._pending = (done, total, message)
        if self._timer is None:
            delay = max(0.001, self._min_interval - (now - self._last_sent))
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._timer = loop.call_later(delay, self._flush_pending)

    def heartbeat(self) -> None:
        if self._pending is not None and (
            self._last_sent is None or (self._clock() - self._last_sent) >= self._min_interval
        ):
            self._flush_pending()
            return
        self._ctx.heartbeat()

    def close(self) -> None:
        self._cancel_timer()
        self._pending = None

    async def reserve(self, amount: float, model: str) -> str | None:
        try:
            return await self._ctx.reserve(amount, model)
        except PluginError as error:
            raise _hold_refused(error, self._ctx.cancelled.is_set()) from None

    async def usage(self, report: dict) -> None:
        await self._ctx.usage(
            report["tokens"], report["cost"], report["model"], report["reservations"]
        )

    async def checkpoint(self, data: dict) -> None:
        await self._ctx.checkpoint(data)


def _hold_refused(error: PluginError, host_cancelled: bool) -> BaseException:
    """What the core sees when the host does not store a hold. The host refuses with ``cancelled``
    when a cap is spent, which the core treats as a budget stop and never retries or fails over
    on; any other failure keeps its own kind. When the host has cancelled the whole request the
    refusal is that cancel, and it propagates as one."""
    if error.code == "cancelled":
        if host_cancelled:
            return asyncio.CancelledError()
        return BudgetExhaustedError(error.message or "The host did not store the hold")
    try:
        kind = ErrorKind(error.code)
    except ValueError:
        kind = ErrorKind.INTERNAL
    return TranslationProviderError(
        error.message or error.code, retry_after=error.retry_after, kind=kind
    )


def _context(ctx: PluginContext | None) -> BackendContext:
    if ctx is None:
        return BackendContext()
    return BackendContext(
        data_dir=ctx.data_dir, artifacts_dir=ctx.artifacts_dir, temp_dir=ctx.temp_dir
    )


def _sdk_error(error: ContractError) -> PluginError:
    code = error.code if error.code in ERROR_CODES else "internal"
    return PluginError(
        code,
        error.message,
        retry_after=error.retry_after,
        field_errors=error.field_errors or None,
        reason=error.reason,
    )


class _Plugin(TranslatorPlugin):
    # One translate call at a time: the plugin closes the HTTP clients of every opened back end
    # when a call ends.
    max_in_flight = 1

    def _scope(self) -> PluginScope:
        raise NotImplementedError

    def __init__(self) -> None:
        super().__init__()
        self._contract = TranslatorContract(self._scope())

    def describe(self) -> dict:
        return self._contract.describe()

    def validate(self, config: dict) -> dict:
        try:
            return self._contract.validate(config)
        except ContractError as error:
            raise _sdk_error(error) from None

    def migrate(self, from_version: int, settings: dict, connections: list[dict]) -> dict:
        try:
            return self._contract.migrate(from_version, settings, connections)
        except ContractError as error:
            raise _sdk_error(error) from None

    async def options(
        self, field: str, config: dict, secrets: dict, ctx: PluginContext | None = None
    ) -> list[dict]:
        try:
            return await self._contract.options(field, config, secrets, _context(ctx))
        except ContractError as error:
            raise _sdk_error(error) from None

    async def resolve_model_pricing(
        self,
        backend_type: str,
        model: str,
        settings: dict,
        default_price_input_per_million: float = 0.0,
        default_price_output_per_million: float = 0.0,
        ctx: PluginContext | None = None,
    ) -> dict[str, float] | None:
        try:
            return await self._contract.resolve_model_pricing(
                backend_type,
                model,
                settings,
                default_price_input_per_million,
                default_price_output_per_million,
                _context(ctx),
            )
        except ContractError as error:
            raise _sdk_error(error) from None

    async def test(
        self, config: dict, secrets: dict, ctx: PluginContext | None = None
    ) -> dict:
        try:
            return await self._contract.test(
                config,
                secrets,
                _context(ctx),
                sink=_SdkSink(ctx) if ctx is not None else None,
                budget=ctx.budget if ctx is not None else None,
            )
        except ContractError as error:
            raise _sdk_error(error) from None

    async def translate(self, request: dict, ctx: PluginContext) -> dict:
        sink = _SdkSink(ctx)
        try:
            return await self._contract.translate(
                request,
                sink,
                heartbeat_interval=ctx.heartbeat_interval,
                context=_context(ctx),
                cancelled=ctx.cancelled,
            )
        except ContractError as error:
            raise _sdk_error(error) from None
        finally:
            sink.close()
            # The SDK runs every call on its own event loop, and an HTTP client belongs to the
            # loop that first used it, so no client outlives its call. The back ends stay.
            try:
                await self._contract.close_clients()
            except Exception:  # noqa: BLE001 - a failed close must not replace a finished result
                logger.warning("closing the HTTP clients of a finished call failed", exc_info=True)


class BuiltinTranslatorPlugin(_Plugin):
    """The ai_translator plugin: OpenRouter, Gemini and the OpenAI-compatible back end, never
    extension code."""

    def _scope(self) -> PluginScope:
        return PluginScope.builtin()


class ExtensionTranslatorPlugin(_Plugin):
    """Subclass once per extension package, naming its PyPI distribution."""

    distribution: ClassVar[str] = ""

    def _scope(self) -> PluginScope:
        if not self.distribution:
            raise TypeError("an extension plugin names its distribution")
        return PluginScope.extension(self.distribution)
