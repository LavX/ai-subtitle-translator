"""Batch processing logic for subtitle translation."""

import asyncio
import inspect
import logging
from collections import Counter, defaultdict, deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Optional

from subtitle_translator.core.batch_sizing import MIN_BATCH_SIZE, BatchSizeResolver
from subtitle_translator.core.context import Language, MediaContext
from subtitle_translator.core.errors import (
    STOP_KINDS,
    ErrorKind,
    InvalidConfigError,
    error_kind,
    most_severe,
)
from subtitle_translator.core.models import MAX_OVERLAP_CONTEXT, TaskMode, TranslationConfig
from subtitle_translator.core.prompt import validate_system_prompt, validate_task_mode
from subtitle_translator.core.provider import (
    InvalidResponseError,
    ProviderTimeoutError,
    RateLimitError,
    TranslationBatch,
    TranslationProvider,
    TranslationProviderError,
)
from subtitle_translator.core.settings import CoreSettings
from subtitle_translator.core.usage import UsageMeter, call_scope, reserve_request

logger = logging.getLogger(__name__)

# How many times a stalled request above the floor is reissued unchanged before
# the batch falls back to smaller requests. Each retry costs a full request timeout,
# so the batch deadline grows by the same amount and the last window is always kept
# for the fallback: a batch never spends its whole budget on identical attempts.
SAME_SIZE_TIMEOUT_RETRIES = 1

# A rate limit that asks for a longer wait than this is handed back to the caller as
# rate_limited instead of being slept through: the engine can use another back end, and
# a per-day quota dressed as a short retry must not hold a worker for hours.
RATE_LIMIT_INLINE_WAIT_MAX = 30.0

# Debug logger for detailed request/response logging
debug_logger = logging.getLogger(f"{__name__}.debug")


@dataclass
class BatchProgress:
    """Progress tracking for batch processing."""

    total_batches: int
    completed_batches: int = 0
    total_lines: int = 0
    completed_lines: int = 0
    failed_batches: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    message: str = ""

    @property
    def percent_complete(self) -> float:
        """Calculate percentage of completion."""
        if self.total_batches == 0:
            return 100.0
        return (self.completed_batches / self.total_batches) * 100

    @property
    def status(self) -> str:
        """Get current status string."""
        if self.completed_batches == self.total_batches:
            return "completed"
        elif self.failed_batches > 0:
            return "partial_failure"
        return "processing"


@dataclass
class BatchResult:
    """Result of processing a single batch."""

    batch_index: int
    success: bool
    translations: list[dict[str, str]] = field(default_factory=list)
    tokens_used: int = 0
    cost: float = 0.0
    error: str | None = None
    retries: int = 0
    timed_out: bool = False
    error_kind: ErrorKind | None = None
    retry_after: float | None = None
    # The failure's own reason, such as budget_exhausted.
    reason: str | None = None
    # The settings at fault when the failure is an invalid configuration, by field name.
    field_errors: dict[str, str] = field(default_factory=dict)
    # The model that served the call whose lines the result carries.
    model_used: str | None = None
    # The batch's last failure was a transport error or a 5xx that its retries did not get past.
    unreachable: bool = False


@dataclass
class BatchProcessingResult:
    """Complete result of batch processing."""

    all_translations: list[dict[str, str]]
    total_tokens: int
    model_used: str
    batch_results: list[BatchResult]
    progress: BatchProgress
    stopped_by: ErrorKind | None = None

    @property
    def success(self) -> bool:
        """Check if all batches succeeded."""
        return all(r.success for r in self.batch_results)


def ends_dispatch(result: BatchResult) -> bool:
    """Whether a finished batch says that sending more batches to this connection now only
    repeats its failure. A stop kind always does. So does a back end that is unreachable: the
    batch's last failure was a transport error or a 5xx that its retries did not get past. A
    batch whose last failure was a stall does not, whatever failed before it: one stalled
    request says nothing about the next, and a cohort that stalls without output already stops
    the job."""
    if result.success:
        return False
    return result.error_kind in STOP_KINDS or result.unreachable


def summarize_batch_failure(result: BatchProcessingResult, total_batches: int | None) -> str:
    """Describe attempted failures and any work stopped before an attempt."""
    failed_batches = [batch for batch in result.batch_results if not batch.success]
    error = "; ".join(batch.error or "Unknown error" for batch in failed_batches)
    attempted = len(result.batch_results)
    total = total_batches if total_batches is not None else attempted
    not_attempted = max(0, total - attempted)
    if not_attempted:
        reason = result.progress.message
        stop_reason = f"{reason.rstrip('.')}. " if reason else ""
        return (
            f"{attempted} of {total} batches attempted; {len(failed_batches)} failed; "
            f"{not_attempted} not attempted. {stop_reason}{error}"
        )
    if result.all_translations:
        return f"{len(failed_batches)} of {attempted} batches failed: {error}"
    return f"All {len(failed_batches)} batches failed: {error}"


def _split_off_blank(
    lines: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Separate cues that carry text from cues that carry none.

    The blank ones are returned exactly as they arrived, so putting them back
    preserves whatever whitespace the source file had at that position.
    """
    translatable, blank = [], []
    for line in lines:
        (translatable if str(line.get("content", "")).strip() else blank).append(line)
    return translatable, blank


def _copy_cues(cues: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Return fresh shallow copies so downstream mutation cannot alter context or retries."""
    return [{"index": str(cue["index"]), "content": str(cue["content"])} for cue in cues]


def _locate_in_context(
    lines: Sequence[dict[str, str]], context: Sequence[dict[str, str]]
) -> list[int]:
    """Map each line to its position inside context, advancing in sequence order."""
    if not context:
        return []
    by_index: dict[str, list[int]] = defaultdict(list)
    for pos, cue in enumerate(context):
        by_index[str(cue["index"])].append(pos)
    positions: list[int] = []
    cursor = 0
    for line in lines:
        slots = by_index.get(str(line["index"]))
        if not slots:
            positions.append(-1)
            continue
        chosen = next((slot for slot in slots if slot >= cursor), slots[0])
        positions.append(chosen)
        cursor = chosen + 1
    return positions


def _sub_batch_context(
    window: Sequence[dict[str, str]],
    line_positions: Sequence[int],
    offset: int,
    count: int,
    overlap: int,
    sub_lines: Sequence[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Slice read-only preceding and following cues for sub_lines from an ordered window."""
    if overlap <= 0 or count <= 0 or not window:
        return [], []
    slots = [pos for pos in line_positions[offset : offset + count] if pos >= 0]
    if not slots:
        return [], []
    first, last = slots[0], slots[-1]
    requested = {str(line["index"]) for line in sub_lines}
    before = [
        cue
        for cue in _copy_cues(window[max(0, first - overlap) : first])
        if cue["index"] not in requested
    ]
    after = [
        cue
        for cue in _copy_cues(window[last + 1 : last + 1 + overlap])
        if cue["index"] not in requested
    ]
    return before, after


def _validate_task_options(
    task_mode: object,
    system_prompt: object,
    chunk_size: object,
    overlap_context: object,
    provider: str,
) -> tuple[TaskMode, int]:
    mode = validate_task_mode(task_mode, provider=provider)
    if mode == "transform":
        validate_system_prompt(system_prompt, provider=provider)
    if chunk_size is not None and (
        isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1
    ):
        raise InvalidConfigError(
            "chunk_size must be a whole number of at least 1",
            provider=provider,
            field_errors={"chunk_size": "must be a whole number of at least 1"},
        )
    if (
        isinstance(overlap_context, bool)
        or not isinstance(overlap_context, int)
        or not 0 <= overlap_context <= MAX_OVERLAP_CONTEXT
    ):
        raise InvalidConfigError(
            f"overlap_context must be a whole number from 0 to {MAX_OVERLAP_CONTEXT}",
            provider=provider,
            field_errors={
                "overlap_context": f"must be a whole number from 0 to {MAX_OVERLAP_CONTEXT}"
            },
        )
    return mode, overlap_context


class BatchProcessor:
    """Handles batch processing of subtitle translations."""

    def __init__(
        self,
        provider: TranslationProvider,
        settings: CoreSettings | None = None,
        resolver: BatchSizeResolver | None = None,
        meter: UsageMeter | None = None,
    ):
        """
        Initialize batch processor.

        Args:
            provider: Translation provider to use
            settings: Optional settings instance
            resolver: Optional batch size resolver shared with the owner of the settings
            meter: Optional usage meter for the attempt's budget and per-call holds
        """
        self.provider = provider
        self.settings = settings or CoreSettings()
        # Learned batch sizes are evidence about one model under one set of limits, so a
        # resolver belongs to whoever owns those limits: a translator, or an engine
        # connection. Nothing is shared through a module global.
        self.resolver = resolver or BatchSizeResolver(self.settings)
        self.meter = meter

    async def _record(self, tokens: int, cost: float, model: str, holds=()) -> None:
        if self.meter is not None:
            await self.meter.record(tokens, cost, model, reservations=holds)

    async def _send(self, batch, model, temperature, config_override, model_id, deadline):
        """One provider call. What it may cost is held before it is sent: a back end that prices
        its requests holds its own exact worst case, any other is sent only while money is left.
        Its usage settles the holds before anything else happens. A call that may have been
        billed without reporting keeps its holds: one cut off by the batch deadline or a cancel,
        and one the provider gave up on (its own timeout, a connection broken after sending)."""
        with call_scope() as holds:
            price_override = getattr(config_override, "_price_override", None)
            if isinstance(price_override, tuple) and len(price_override) == 2:
                provider_prices = price_override[0] > 0 or price_override[1] > 0
                if not provider_prices:
                    await reserve_request(
                        config_override, 0.0, self.provider.provider_name, model_id
                    )
            elif not getattr(self.provider, "prices_requests", False):
                await reserve_request(
                    config_override, None, self.provider.provider_name, model_id
                )
            try:
                async with asyncio.timeout_at(deadline):
                    result = await self.provider.translate_batch(
                        batch, model=model, temperature=temperature, config_override=config_override
                    )
            except TimeoutError as e:
                raise ProviderTimeoutError("Batch timeout budget exhausted") from e
            except TranslationProviderError as error:
                settled = () if error.billing_unknown else holds
                await self._record(error.tokens_used, error.cost, model_id, settled)
                raise
            await self._record(
                result.total_tokens or 0,
                result.cost or 0.0,
                result.model_used or model_id,
                () if getattr(result, "billing_unknown", False) else holds,
            )
            return result

    def _model_output_ceiling(
        self, model: str, output_ceiling_override: int | None = None
    ) -> int | None:
        """What the catalog says this model will write, when the provider knows.

        Not every provider publishes one, and the catalog may not be loaded yet, so
        an unknown ceiling leaves planning to the configured budget as before.
        """
        lookup = getattr(self.provider, "model_output_ceiling", None)
        # Planning is synchronous, so the lookup has to be too: anything awaitable
        # here is not the capability this asks for. The catalog is loaded separately,
        # before planning, by _warm_model_capabilities.
        ceiling = None
        if callable(lookup) and not inspect.iscoroutinefunction(lookup):
            value = lookup(model)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                ceiling = value
        if (
            isinstance(output_ceiling_override, int)
            and not isinstance(output_ceiling_override, bool)
            and output_ceiling_override > 0
        ):
            ceiling = (
                min(ceiling, output_ceiling_override)
                if ceiling is not None
                else output_ceiling_override
            )
        return ceiling

    def _resolve_model_batch_size(
        self, model: str, output_ceiling_override: int | None = None
    ) -> int:
        metadata = self.provider.get_model_metadata(model)
        return self.resolver.resolve(
            model,
            context_length=metadata.get("context_length") if metadata else None,
            max_batch_size=metadata.get("max_batch_size") if metadata else None,
            output_ceiling=self._model_output_ceiling(model, output_ceiling_override),
        )

    async def _warm_model_capabilities(self) -> None:
        """Give the provider a chance to load the catalog before batches are planned."""
        warm = getattr(self.provider, "warm_model_capabilities", None)
        if callable(warm):
            try:
                await warm()
            except Exception as exc:  # noqa: BLE001 - planning must survive a cold catalog
                logger.debug(f"Could not load model capabilities before planning: {exc}")

    def create_batches(
        self,
        lines: list[dict[str, str]],
        batch_size: int | None = None,
        model: str | None = None,
        *,
        chunk_size: int | None = None,
        output_ceiling_override: int | None = None,
    ) -> list[list[dict[str, str]]]:
        """
        Split lines into batches.

        Args:
            lines: List of {"index": "X", "content": "text"} dictionaries
            batch_size: Optional batch size override
            model: Optional model ID for adaptive batch sizing
            chunk_size: Optional caller upper bound clamped by BatchSizeResolver and model ceilings
            output_ceiling_override: Optional resolved model output-token ceiling

        Returns:
            List of batches, each being a list of line dictionaries
        """
        if chunk_size is not None and (
            isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1
        ):
            raise InvalidConfigError(
                "chunk_size must be a whole number of at least 1",
                provider=str(getattr(self.provider, "provider_name", "unknown")),
                field_errors={"chunk_size": "must be a whole number of at least 1"},
            )
        if batch_size:
            size = batch_size
        elif model:
            size = self._resolve_model_batch_size(model, output_ceiling_override)
        else:
            size = self.settings.batch_size
        if chunk_size is not None:
            limits = [size, chunk_size]
            if model and batch_size:
                limits.append(self._resolve_model_batch_size(model, output_ceiling_override))
            size = max(1, min(limits))

        batches = []
        for i in range(0, len(lines), size):
            batches.append(lines[i : i + size])

        return batches

    async def process_batch(
        self,
        batch: TranslationBatch,
        batch_index: int,
        model: str | None = None,
        temperature: float | None = None,
        config_override: Optional["TranslationConfig"] = None,
        _is_adaptive_retry: bool = False,
        _rate_limit_lock: asyncio.Lock | None = None,
        _deadline: float | None = None,
        _activity_callback: Callable[[str], None] | None = None,
        _check_learned_size: bool = True,
        _prior_retries: int = 0,
        _prior_attempts: int = 0,
        _overlap_context: int | None = None,
    ) -> BatchResult:
        """
        Process a single batch with retry logic.

        Args:
            batch: The batch to translate
            batch_index: Index of this batch
            model: Optional model override
            temperature: Optional temperature override
            config_override: Optional per-request configuration override
            _is_adaptive_retry: Internal flag to prevent infinite recursion

        Returns:
            BatchResult with translations or error
        """

        if config_override is None or config_override._smartfast_session_id is None:
            config_override = (config_override or TranslationConfig()).for_operation()
        if self.meter is not None:
            config_override._usage_meter = self.meter

        provider_name = str(getattr(self.provider, "provider_name", "unknown"))
        is_transform = validate_task_mode(batch.task_mode, provider=provider_name) == "transform"
        if is_transform:
            validate_system_prompt(batch.system_prompt, provider=provider_name)
            orig_before = _copy_cues(batch.context_before)
            orig_lines = _copy_cues(batch.lines)
            orig_after = _copy_cues(batch.context_after)
            overlap = (
                max(len(orig_before), len(orig_after))
                if _overlap_context is None
                else _overlap_context
            )
            context_window: tuple[dict[str, str], ...] = (
                (*orig_before, *orig_lines, *orig_after) if overlap > 0 else ()
            )
            line_positions = list(range(len(orig_before), len(orig_before) + len(orig_lines)))
        else:
            orig_before = []
            orig_lines = batch.lines
            orig_after = []
            overlap = 0
            context_window = ()
            line_positions = []

        retries = 0
        timeout_retries = 0
        last_error: str | None = None
        last_kind: ErrorKind | None = None
        last_retry_after: float | None = None
        loop = asyncio.get_running_loop()
        request_timeout = (
            config_override.request_timeout
            if config_override and config_override.request_timeout is not None
            else self.settings.request_timeout
        )
        if _deadline is None:
            _deadline = loop.time() + (2 + SAME_SIZE_TIMEOUT_RETRIES) * request_timeout

        def activity(message: str) -> None:
            if _activity_callback:
                _activity_callback(f"Batch {batch_index + 1}: {message}")

        async def retry_wait(delay: float) -> None:
            await asyncio.sleep(min(delay, max(0, _deadline - loop.time())))

        # Usage of an attempt that is retried is still billed; it is carried into the
        # eventual result so the job totals stay honest.
        spent_tokens = 0
        spent_cost = 0.0
        non_timeout_failure = False
        retained: dict[str, dict[str, str]] = {}
        requested = {str(line["index"]) for line in batch.lines}

        def _billed(outcome: BatchResult, add_retries: bool = False) -> BatchResult:
            # Whatever the outcome, the attempts made before it were billed.
            outcome.tokens_used += spent_tokens
            outcome.cost += spent_cost
            if add_retries:
                outcome.retries += retries
            outcome.timed_out = outcome.timed_out and not non_timeout_failure
            merged = dict(retained)
            merged.update(
                {str(t["index"]): t for t in outcome.translations if str(t["index"]) in requested}
            )
            outcome.translations = list(merged.values())
            if not outcome.success and requested <= merged.keys():
                # A position that a request repeats can land in two children; when
                # the first answers it and the second leaves it out, the second
                # fails although every requested line now has a translation.
                outcome.success = True
                outcome.error = None
                outcome.timed_out = False
            return outcome

        can_adaptive = not _is_adaptive_retry and len(batch.lines) > MIN_BATCH_SIZE
        # Rate limits get extra retries (3 more than normal errors)
        max_retries = max(0, self.settings.max_retries - _prior_retries)
        max_retries_with_rate_limit = self.settings.max_retries + 3 - _prior_retries
        model_id = (
            (config_override.model if config_override and config_override.model else None)
            or model
            or self.settings.openrouter_default_model
        )

        def _note_unsplittable_failure(size_related: bool) -> None:
            # Without a split there is no record_failure call. A sub-batch of an adaptive
            # retry above the floor that failed on an invalid or incomplete response or a
            # timeout still failed at its size, and the cache may already have grown past
            # it on earlier sub-batches, so it is recorded like any other failure. A rate
            # limit, an authentication error or a local exception says nothing about the
            # size; those only interrupt the streak that grows the size back.
            resolver = self.resolver
            if size_related and _is_adaptive_retry and len(batch.lines) > MIN_BATCH_SIZE:
                resolver.record_failure(model_id, len(batch.lines))
            else:
                resolver.record_floor_failure(model_id)

        while retries < max_retries_with_rate_limit:
            if loop.time() >= _deadline:
                activity("timeout budget exhausted; stopping this batch")
                return _billed(
                    BatchResult(
                        batch_index=batch_index,
                        success=False,
                        timed_out=True,
                        error="Batch timeout budget exhausted",
                        retries=retries,
                        error_kind=ErrorKind.DEPENDENCY_UNAVAILABLE,
                    )
                )
            # Backoff yields to other roots, which may lower the learned cap.
            # Split only to a strictly smaller size and keep the spent retry budget.
            if _check_learned_size or retries:
                learned_size = self.resolver.limit_planned_size(
                    model_id, len(batch.lines)
                )
                if learned_size < len(batch.lines):
                    activity(f"using learned limit of {learned_size} lines per request")
                    return _billed(
                        await self._process_sub_batches(
                            replace(
                                batch,
                                lines=_copy_cues(orig_lines),
                                context_before=_copy_cues(orig_before),
                                context_after=_copy_cues(orig_after),
                            )
                            if is_transform
                            else batch,
                            batch_index,
                            learned_size,
                            model,
                            temperature,
                            config_override,
                            _rate_limit_lock,
                            _deadline,
                            _activity_callback,
                            _is_adaptive_retry=_is_adaptive_retry,
                            _prior_retries=_prior_retries + retries,
                            _prior_attempts=_prior_attempts + retries,
                            _overlap_context=overlap,
                            _context_window=context_window,
                            _line_positions=line_positions,
                        ),
                        add_retries=True,
                    )
            # Publish only service-generated activity, without provider response text.
            # Recovery keeps working on the same batch, so the attempt number carries the
            # attempts already spent on it. Reporting the local counter restarted at one on
            # every shrink and hid batches that had already burnt several request budgets.
            activity(
                f"request in progress for {len(batch.lines)} lines "
                f"(attempt {_prior_attempts + retries + 1})"
            )
            try:
                outbound = (
                    replace(
                        batch,
                        lines=_copy_cues(orig_lines),
                        context_before=_copy_cues(orig_before),
                        context_after=_copy_cues(orig_after),
                    )
                    if is_transform
                    else batch
                )
                result = await self._send(
                    outbound, model, temperature, config_override, model_id, _deadline
                )

                # Every requested position has to come back. A response with the right
                # count but substituted or repeated indices leaves lines untranslated and
                # used to pass as a success that also grew the learned size.
                retained.update(
                    {
                        str(t["index"]): t
                        for t in result.translations
                        if str(t["index"]) in requested and t["content"].strip()
                    }
                )
                # Coverage is cumulative over the attempts of this batch: a retry that
                # brings the cues the previous reply left out completes the batch.
                covered = len(retained)
                if covered < len(requested):
                    non_timeout_failure = True
                    logger.warning(
                        f"Batch {batch_index + 1}: got {covered}/{len(requested)} translations"
                        + (f" ({result.note})" if result.note else "")
                    )
                    spent_tokens += result.total_tokens or 0
                    spent_cost += result.cost or 0.0
                    if can_adaptive:
                        # The cues the reply did answer are kept; only the rest are
                        # requested again, so a reply cut off near its end is not
                        # paid for twice.
                        kept_pairs = [
                            (idx, line)
                            for idx, line in enumerate(orig_lines if is_transform else batch.lines)
                            if str(line["index"]) not in retained
                        ]
                        remaining_lines = [line for _, line in kept_pairs]
                        remaining_positions = (
                            [line_positions[idx] for idx, _ in kept_pairs] if is_transform else None
                        )
                        return _billed(
                            await self._retry_with_smaller_batches(
                                batch,
                                batch_index,
                                model,
                                temperature,
                                config_override,
                                _rate_limit_lock,
                                _deadline,
                                _activity_callback,
                                _prior_retries=_prior_retries + retries,
                                _prior_attempts=_prior_attempts + retries + 1,
                                _remaining_lines=remaining_lines,
                                _overlap_context=overlap,
                                _context_window=context_window,
                                _line_positions=remaining_positions,
                            ),
                            add_retries=True,
                        )
                    # A sub-batch or a floor batch cannot split again. A partial reply
                    # is as transient as an unparsable one (a model that answers five
                    # lines with one usually answers all five on the next attempt), so
                    # it gets the same retries before it counts as a failure; a floor
                    # batch used to fail on the first partial reply, which turned one
                    # bad answer into "all 72 batches failed".
                    last_error = f"Partial translations: expected {len(requested)}, got {covered}"
                    if result.note:
                        last_error += f" ({result.note})"
                    if retries < max_retries:
                        retries += 1
                        activity(f"retry {retries} after incomplete or invalid response")
                        await retry_wait(self.settings.retry_delay * (2 ** (retries - 1)))
                        continue
                    _note_unsplittable_failure(size_related=True)
                    return _billed(
                        BatchResult(
                            batch_index=batch_index,
                            success=False,
                            error=last_error,
                            retries=retries,
                            error_kind=ErrorKind.PARTIAL,
                        )
                    )

                self.resolver.record_success(model_id, len(batch.lines))

                return BatchResult(
                    batch_index=batch_index,
                    success=True,
                    translations=list(retained.values()),
                    tokens_used=spent_tokens + (result.total_tokens or 0),
                    cost=spent_cost + (result.cost or 0.0),
                    retries=retries,
                    model_used=result.model_used or model_id,
                )

            except InvalidResponseError as e:
                non_timeout_failure = True
                spent_tokens += e.tokens_used
                spent_cost += e.cost
                if can_adaptive:
                    return _billed(
                        await self._retry_with_smaller_batches(
                            replace(
                                batch,
                                lines=_copy_cues(orig_lines),
                                context_before=_copy_cues(orig_before),
                                context_after=_copy_cues(orig_after),
                            )
                            if is_transform
                            else batch,
                            batch_index,
                            model,
                            temperature,
                            config_override,
                            _rate_limit_lock,
                            _deadline,
                            _activity_callback,
                            _prior_retries=_prior_retries + retries,
                            _prior_attempts=_prior_attempts + retries + 1,
                            _overlap_context=overlap,
                            _context_window=context_window,
                            _line_positions=line_positions if is_transform else None,
                        ),
                        add_retries=True,
                    )
                # At floor or already in adaptive retry - use normal retry
                if retries < max_retries:
                    retries += 1
                    last_error = e.message
                    activity(f"retry {retries} after invalid response")
                    await retry_wait(self.settings.retry_delay * (2 ** (retries - 1)))
                else:
                    _note_unsplittable_failure(size_related=True)
                    return _billed(
                        BatchResult(
                            batch_index=batch_index,
                            success=False,
                            error=e.message,
                            retries=retries,
                            error_kind=ErrorKind.PARTIAL,
                        )
                    )

            except RateLimitError as e:
                non_timeout_failure = True
                spent_tokens += e.tokens_used
                spent_cost += e.cost
                last_kind, last_retry_after = ErrorKind.RATE_LIMITED, e.retry_after
                if e.retry_after is not None and e.retry_after > RATE_LIMIT_INLINE_WAIT_MAX:
                    activity(f"rate limited for {e.retry_after:g}s; handing the batch back")
                    _note_unsplittable_failure(size_related=False)
                    return _billed(
                        BatchResult(
                            batch_index=batch_index,
                            success=False,
                            error=str(e),
                            error_kind=ErrorKind.RATE_LIMITED,
                            retry_after=e.retry_after,
                            retries=retries,
                        )
                    )
                # Rate limits: start at 5s, exponential backoff, cap at 30s.
                # Use lock to serialize retries so parallel batches don't all
                # hammer the API simultaneously after a 429.
                rate_limit_base_delay = 5.0
                delay = (
                    e.retry_after
                    if e.retry_after is not None
                    else min(rate_limit_base_delay * (2**retries), 30.0)
                )
                retries += 1
                last_error = str(e)
                if retries >= max_retries_with_rate_limit:
                    # No attempt follows, so there is nothing to wait for; a last
                    # backoff would only hold this batch and, through the shared
                    # lock, every other batch behind it.
                    activity("rate-limit retries exhausted; stopping this batch")
                    continue
                activity(f"rate limited; retry {retries} after {delay:g}s backoff")
                try:
                    async with asyncio.timeout_at(_deadline):
                        if _rate_limit_lock:
                            async with _rate_limit_lock:
                                await retry_wait(delay)
                        else:
                            await retry_wait(delay)
                except TimeoutError:
                    activity("rate-limit retry budget exhausted; stopping this batch")
                    return _billed(
                        BatchResult(
                            batch_index=batch_index,
                            success=False,
                            error="Rate-limit retry budget exhausted",
                            retries=retries,
                            error_kind=ErrorKind.RATE_LIMITED,
                            retry_after=e.retry_after,
                        )
                    )

            except ProviderTimeoutError as e:
                spent_tokens += e.tokens_used
                spent_cost += e.cost
                exhausted = loop.time() >= _deadline
                # A stalled request carries no information about batch size. Measured
                # against the live deployment, requests intermittently never return at
                # any size: a 5-line request timed out after 600s in the same window a
                # 100-line request finished in 28s. Shrinking spends another full
                # request budget per rung and cannot reach a size that works, so a
                # timeout retries the same request instead, within the batch deadline.
                # Only above the floor: at the floor a stall keeps its reviewed early
                # stop. And only while more than one attempt's worth of budget remains,
                # so the smaller-request fallback always keeps its own window.
                if (
                    not exhausted
                    and can_adaptive
                    and timeout_retries < SAME_SIZE_TIMEOUT_RETRIES
                    and (_deadline - loop.time()) > request_timeout
                ):
                    timeout_retries += 1
                    retries += 1
                    last_error = e.message
                    activity("request timed out; retrying at the same size")
                    continue
                activity("timeout budget exhausted" if exhausted else "request timed out")
                if can_adaptive and not exhausted:

                    def recovery_activity(message: str) -> None:
                        if _activity_callback:
                            _activity_callback(f"{message} (recovering after timeout)")

                    # Smaller requests remain the last resort for a batch that keeps
                    # stalling, but the split must not be recorded as a size failure.
                    return _billed(
                        await self._retry_with_smaller_batches(
                            replace(
                                batch,
                                lines=_copy_cues(orig_lines),
                                context_before=_copy_cues(orig_before),
                                context_after=_copy_cues(orig_after),
                            )
                            if is_transform
                            else batch,
                            batch_index,
                            model,
                            temperature,
                            config_override,
                            _rate_limit_lock,
                            _deadline,
                            recovery_activity,
                            _prior_retries=_prior_retries + retries,
                            _prior_attempts=_prior_attempts + retries + 1,
                            _record_size_failure=False,
                            _overlap_context=overlap,
                            _context_window=context_window,
                            _line_positions=line_positions if is_transform else None,
                        ),
                        add_retries=True,
                    )
                # Never teach the size resolver from a stall: doing so dropped every
                # later batch of the job to the floor after a single stalled request.
                _note_unsplittable_failure(size_related=False)
                return _billed(
                    BatchResult(
                        batch_index=batch_index,
                        success=False,
                        timed_out=True,
                        error="Batch timeout budget exhausted" if exhausted else e.message,
                        retries=retries,
                        error_kind=ErrorKind.DEPENDENCY_UNAVAILABLE,
                    )
                )

            except TranslationProviderError as e:
                non_timeout_failure = True
                spent_tokens += e.tokens_used
                spent_cost += e.cost
                kind = error_kind(e)
                last_kind, last_retry_after = kind, e.retry_after
                if kind in STOP_KINDS:
                    _note_unsplittable_failure(size_related=False)
                    return _billed(
                        BatchResult(
                            batch_index=batch_index,
                            success=False,
                            error=e.message,
                            error_kind=kind,
                            retry_after=e.retry_after,
                            reason=getattr(e, "reason", None),
                            field_errors=dict(getattr(e, "field_errors", None) or {}),
                            retries=retries,
                        )
                    )
                if e.retryable and retries < max_retries:
                    delay = (
                        e.retry_after
                        if e.retry_after is not None
                        else self.settings.retry_delay * (2**retries)
                    )
                    logger.warning(
                        f"Retryable error on batch {batch_index}: {e.message}, "
                        f"waiting {delay}s (retry {retries + 1})"
                    )
                    activity(f"provider error; retry {retries + 1} after {delay:g}s backoff")
                    await retry_wait(delay)
                    retries += 1
                    last_error = e.message
                else:
                    logger.error(f"Provider error on batch {batch_index}: {e.message}")
                    _note_unsplittable_failure(size_related=False)
                    return _billed(
                        BatchResult(
                            batch_index=batch_index,
                            success=False,
                            error=(
                                f"Max retries exceeded. Last error: {e.message}"
                                if e.retryable
                                else e.message
                            ),
                            retries=retries,
                            error_kind=kind,
                            retry_after=e.retry_after,
                            unreachable=kind is ErrorKind.DEPENDENCY_UNAVAILABLE,
                        )
                    )

            except Exception as e:
                logger.error(f"Unexpected error on batch {batch_index}: {str(e)}")
                _note_unsplittable_failure(size_related=False)
                return _billed(
                    BatchResult(
                        batch_index=batch_index,
                        success=False,
                        error=str(e),
                        retries=retries,
                        error_kind=ErrorKind.INTERNAL,
                    )
                )

        _note_unsplittable_failure(size_related=False)
        return _billed(
            BatchResult(
                batch_index=batch_index,
                success=False,
                error=f"Max retries exceeded. Last error: {last_error}",
                retries=retries,
                error_kind=last_kind or ErrorKind.INTERNAL,
                retry_after=last_retry_after,
            )
        )

    async def _retry_with_smaller_batches(
        self,
        batch: TranslationBatch,
        batch_index: int,
        model: str | None = None,
        temperature: float | None = None,
        config_override: Optional["TranslationConfig"] = None,
        _rate_limit_lock: asyncio.Lock | None = None,
        _deadline: float | None = None,
        _activity_callback: Callable[[str], None] | None = None,
        _prior_retries: int = 0,
        _prior_attempts: int = 0,
        _record_size_failure: bool = True,
        _remaining_lines: list[dict[str, str]] | None = None,
        _overlap_context: int = 0,
        _context_window: Sequence[dict[str, str]] = (),
        _line_positions: Sequence[int] | None = None,
    ) -> BatchResult:
        """Retry a failed batch by splitting it into smaller sub-batches.

        The size that failed is the whole batch; the lines sent again can be a
        subset of it when the failed reply answered some of them.
        """

        model_id = (
            (config_override.model if config_override and config_override.model else None)
            or model
            or self.settings.openrouter_default_model
        )
        resolver = self.resolver
        if _record_size_failure:
            new_size = resolver.record_failure(model_id, len(batch.lines))
        else:
            # Split without teaching the resolver. A stalled request says nothing about
            # size, and recording it capped every later batch of the job at the floor.
            new_size = max(MIN_BATCH_SIZE, len(batch.lines) // 2)

        logger.warning(
            f"Batch {batch_index + 1}: adaptive retry with size {new_size} (was {len(batch.lines)})"
        )

        if _activity_callback:
            _activity_callback(
                f"Batch {batch_index + 1}: recovering with smaller {new_size}-line requests"
            )

        work = batch
        if _remaining_lines is not None:
            work = replace(batch, lines=_remaining_lines)
        return await self._process_sub_batches(
            work,
            batch_index,
            new_size,
            model,
            temperature,
            config_override,
            _rate_limit_lock,
            _deadline,
            _activity_callback,
            _is_adaptive_retry=True,
            _prior_retries=_prior_retries,
            _prior_attempts=_prior_attempts,
            _overlap_context=_overlap_context,
            _context_window=_context_window,
            _line_positions=_line_positions,
        )

    async def _process_sub_batches(
        self,
        batch: TranslationBatch,
        batch_index: int,
        batch_size: int,
        model: str | None = None,
        temperature: float | None = None,
        config_override: Optional["TranslationConfig"] = None,
        _rate_limit_lock: asyncio.Lock | None = None,
        _deadline: float | None = None,
        _activity_callback: Callable[[str], None] | None = None,
        _is_adaptive_retry: bool = False,
        _prior_retries: int = 0,
        _prior_attempts: int = 0,
        _overlap_context: int = 0,
        _context_window: Sequence[dict[str, str]] = (),
        _line_positions: Sequence[int] | None = None,
    ) -> BatchResult:
        """Dispatch smaller requests within the original root's budget and result."""

        model_id = (
            (config_override.model if config_override and config_override.model else None)
            or model
            or self.settings.openrouter_default_model
        )
        resolver = self.resolver

        all_translations: list[dict[str, str]] = []
        total_tokens = 0
        total_cost = 0.0
        total_retries = 0
        failures: list[str] = []
        failed_timed_out = True
        failure_kinds: list[ErrorKind | None] = []
        retry_afters: list[float] = []
        stop_reason: str | None = None
        stop_field_errors: dict[str, str] = {}
        model_used: str | None = None
        unreachable = False
        loop = asyncio.get_running_loop()

        offset = 0
        while offset < len(batch.lines):
            if failures and loop.time() >= _deadline:
                # A failed child already spent the budget; do not queue instant timeouts.
                remaining = batch.lines[offset:]
                failures.append(
                    f"cues {remaining[0]['index']}-{remaining[-1]['index']} not attempted "
                    "(batch budget exhausted)"
                )
                failure_kinds.append(ErrorKind.DEPENDENCY_UNAVAILABLE)
                break
            # Another in-flight request may lower the cap between these children.
            # Resizing pending work is not a failure and does not spend a retry.
            size = resolver.limit_planned_size(model_id, batch_size)
            sub_batch_lines = batch.lines[offset : offset + size]
            if batch.task_mode == "transform":
                positions = _line_positions or ()
                sub_before, sub_after = _sub_batch_context(
                    _context_window,
                    positions,
                    offset,
                    len(sub_batch_lines),
                    _overlap_context,
                    sub_batch_lines,
                )
                sub_batch = replace(
                    batch,
                    lines=_copy_cues(sub_batch_lines),
                    context_before=sub_before,
                    context_after=sub_after,
                )
            else:
                sub_batch = replace(batch, lines=sub_batch_lines)
            sub_result = await self.process_batch(
                sub_batch,
                batch_index,
                model,
                temperature,
                config_override,
                _is_adaptive_retry=_is_adaptive_retry,
                _rate_limit_lock=_rate_limit_lock,
                _deadline=_deadline,
                _activity_callback=_activity_callback,
                # This loop owns scheduling. A child may recover from one actual
                # failure, but cannot recursively split just to apply a learned cap.
                _check_learned_size=False,
                _prior_retries=_prior_retries,
                _prior_attempts=_prior_attempts,
                _overlap_context=_overlap_context if batch.task_mode == "transform" else None,
            )
            all_translations.extend(sub_result.translations)
            if sub_result.translations and sub_result.model_used:
                model_used = sub_result.model_used
            total_tokens += sub_result.tokens_used
            total_cost += sub_result.cost
            total_retries += sub_result.retries
            offset += len(sub_batch_lines)
            if not sub_result.success:
                # One bad answer must not cost the lines behind it: the siblings are
                # still attempted, and the failure names the cues it covers so the
                # result can say which lines were left in the source language.
                failed_timed_out = failed_timed_out and sub_result.timed_out
                failures.append(
                    f"cues {sub_batch_lines[0]['index']}-{sub_batch_lines[-1]['index']} "
                    f"at size {len(sub_batch_lines)}: {sub_result.error}"
                )
                failure_kinds.append(sub_result.error_kind)
                if sub_result.retry_after is not None:
                    retry_afters.append(sub_result.retry_after)
                if ends_dispatch(sub_result):
                    stop_reason = sub_result.reason
                    stop_field_errors = sub_result.field_errors
                    unreachable = sub_result.unreachable
                    rest = batch.lines[offset:]
                    if rest:
                        failures.append(
                            f"cues {rest[0]['index']}-{rest[-1]['index']} not attempted "
                            f"({sub_result.error_kind})"
                        )
                    break

        if failures:
            failure_context = "Adaptive retry" if _is_adaptive_retry else "Smaller batch"
            return BatchResult(
                batch_index=batch_index,
                success=False,
                translations=all_translations,
                tokens_used=total_tokens,
                cost=total_cost,
                error=f"{failure_context} failed for {'; '.join(failures)}",
                retries=total_retries,
                timed_out=failed_timed_out,
                error_kind=most_severe(failure_kinds) or ErrorKind.PARTIAL,
                retry_after=max(retry_afters, default=None),
                reason=stop_reason,
                field_errors=stop_field_errors,
                model_used=model_used,
                unreachable=unreachable,
            )

        return BatchResult(
            batch_index=batch_index,
            success=True,
            translations=all_translations,
            tokens_used=total_tokens,
            cost=total_cost,
            retries=total_retries,
            model_used=model_used,
        )

    async def process_all_batches(
        self,
        lines: list[dict[str, str]],
        source_language: str,
        target_language: str,
        context_title: str | None = None,
        context_media_type: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        batch_size: int | None = None,
        progress_callback: Callable[[BatchProgress], None] | None = None,
        config_override: Optional["TranslationConfig"] = None,
        source: Language | None = None,
        target: Language | None = None,
        media: MediaContext | None = None,
        on_root_result: Callable[[BatchResult, list[dict[str, str]]], Awaitable[None]] | None = None,
        task_mode: TaskMode = "translate",
        system_prompt: str | None = None,
        chunk_size: int | None = None,
        overlap_context: int = 0,
        context_lines: list[dict[str, str]] | None = None,
    ) -> BatchProcessingResult:
        """
        Process all batches with parallel processing support.

        Batches are processed in parallel groups based on the parallel_batches_per_job
        setting or per-request config override.

        Args:
            lines: List of subtitle lines to translate
            source_language: Source language code
            target_language: Target language code
            context_title: Optional media title for context
            context_media_type: Optional media type (Episode/Movie)
            model: Optional model override
            temperature: Optional temperature override
            batch_size: Optional batch size override
            progress_callback: Optional callback for progress updates
            config_override: Optional per-request configuration override
            source: Optional named source language, with its script
            target: Optional named target language, with its script
            media: Optional media context handed to the prompt as reference data
            on_root_result: Optional callback for each finished root batch, with the lines it asked for

        Returns:
            BatchProcessingResult with all translations
        """
        if config_override is None or config_override._smartfast_session_id is None:
            config_override = (config_override or TranslationConfig()).for_operation()
        if self.meter is not None:
            config_override._usage_meter = self.meter

        mode, overlap = _validate_task_options(
            task_mode,
            system_prompt,
            chunk_size,
            overlap_context,
            str(getattr(self.provider, "provider_name", "unknown")),
        )
        effective_overlap = overlap if mode == "transform" else 0

        # Determine model to use (config override takes precedence)
        if config_override and config_override.model:
            model_to_use = config_override.model
        else:
            model_to_use = model or self.settings.openrouter_default_model

        # A cue with no text has nothing to translate, and no reply can carry a
        # translation for it. Sending it makes the batch look short, which costs a
        # split, a retry down to a single line and finally a failed batch, and the
        # file reports partial although every position came back intact. Hold the
        # blank ones aside and put them back unchanged at the end.
        lines, blank_lines = _split_off_blank(lines)

        await self._warm_model_capabilities()
        batches = self.create_batches(
            lines,
            batch_size,
            model=model_to_use,
            chunk_size=chunk_size,
            output_ceiling_override=getattr(config_override, "_output_ceiling_override", None),
        )
        root_contexts: dict[int, tuple[list[dict[str, str]], list[dict[str, str]]]] = {}
        if mode == "transform" and effective_overlap > 0 and batches:
            source_context = (
                _split_off_blank(context_lines)[0] if context_lines is not None else lines
            )
            context_window = _copy_cues(source_context)
            line_positions = _locate_in_context(lines, context_window)
            cursor = 0
            for bi, bl in enumerate(batches):
                root_contexts[bi] = _sub_batch_context(
                    context_window, line_positions, cursor, len(bl), effective_overlap, bl
                )
                cursor += len(bl)

        # Determine parallel batch count (config override takes precedence)
        if config_override and config_override.parallel_batches:
            parallel_count = config_override.parallel_batches
        else:
            parallel_count = self.settings.parallel_batches_per_job

        progress = BatchProgress(
            total_batches=len(batches),
            total_lines=len(lines),
        )

        batch_results: list[BatchResult] = []
        all_translations: list[dict[str, str]] = list(blank_lines)
        translated_indices: set[str] = set()

        # Create indexed batches for tracking
        indexed_batches = list(enumerate(batches))

        # Shared lock so rate-limited retries don't all fire simultaneously
        rate_limit_lock = asyncio.Lock()

        # Fire initial progress so job shows totalBatches immediately
        if progress_callback:
            progress_callback(progress)

        def activity(message: str) -> None:
            progress.message = message
            if progress_callback:
                progress_callback(progress)

        active_messages: dict[int, str] = {}

        async def _run_batch(bi: int, bl: list, stagger: float) -> tuple[int, list, BatchResult]:
            # The root budget starts when the request actually starts, after pacing.
            if stagger > 0:
                await asyncio.sleep(stagger)
            before, after = root_contexts.get(bi, ([], []))
            b = TranslationBatch(
                lines=_copy_cues(bl) if mode == "transform" else bl,
                source_language=source_language,
                target_language=target_language,
                context_title=context_title,
                context_media_type=context_media_type,
                source=source,
                target=target,
                media=media,
                task_mode=mode,
                system_prompt=system_prompt if mode == "transform" else None,
                context_before=_copy_cues(before) if before else [],
                context_after=_copy_cues(after) if after else [],
            )

            def batch_activity(message: str) -> None:
                active_messages[bi] = message
                activity(message)

            r = await self.process_batch(
                b,
                batch_index=bi,
                model=model,
                temperature=temperature,
                config_override=config_override,
                _rate_limit_lock=rate_limit_lock,
                _activity_callback=batch_activity,
                _overlap_context=effective_overlap if mode == "transform" else None,
            )
            return bi, bl, r

        # Roots are admitted on a rolling basis: at most parallel_count in flight,
        # refilled in index order as soon as a slot frees, so one stalled request
        # does not idle the other slots. The fixed cohorts of parallel_count roots
        # remain the unit of the early stop: a cohort whose every result timed out
        # without output stops the job, and the cohort after it is only admitted
        # once one of its results has proved that cannot happen.
        pending = deque(indexed_batches)
        # A request may repeat a position; a translation is applied to every line
        # carrying it, so completed lines count lines, not distinct positions.
        line_counts = Counter(str(line["index"]) for line in lines)
        running: dict[asyncio.Task, tuple[int, list]] = {}
        cohort_sizes = [
            len(indexed_batches[i : i + parallel_count])
            for i in range(0, len(indexed_batches), parallel_count)
        ]
        cohort_done: dict[int, int] = defaultdict(int)
        cohort_disproved: set[int] = set()
        stopped = False
        stopped_by: ErrorKind | None = None

        logger.info(
            f"Processing {len(batches)} batches, up to {parallel_count} in flight - "
            f"source={source_language}, target={target_language}, "
            f"model={model_to_use}, temperature={temperature or 'default'}"
        )

        try:
            while True:
                admitted = 0
                while pending and len(running) < parallel_count and not stopped:
                    batch_index, batch_lines = pending[0]
                    cohort = batch_index // parallel_count
                    if cohort and (cohort - 1) not in cohort_disproved:
                        break
                    pending.popleft()
                    # Roots admitted together are staggered by half a second so they do
                    # not hit the provider as a burst; a single refill of a freed slot
                    # replaces a request that just finished and starts at once.
                    stagger = admitted * 0.5
                    admitted += 1
                    logger.info(f"Batch {batch_index + 1} admitted ({len(running) + 1} in flight)")
                    task = asyncio.ensure_future(_run_batch(batch_index, batch_lines, stagger))
                    running[task] = (batch_index, batch_lines)
                if not running:
                    break
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    running.pop(task)
                    batch_index, batch_lines, result = task.result()
                    batch_results.append(result)
                    progress.total_tokens += result.tokens_used
                    progress.total_cost += result.cost
                    requested = {str(line["index"]) for line in batch_lines}
                    for translation in result.translations:
                        index = str(translation["index"])
                        if index in requested and index not in translated_indices:
                            all_translations.append(translation)
                            translated_indices.add(index)
                    progress.completed_lines = sum(
                        line_counts[index] for index in translated_indices
                    )
                    if not result.success:
                        progress.failed_batches += 1
                        logger.error(f"Batch {batch_index + 1} failed: {result.error}")
                    progress.completed_batches += 1
                    active_messages.pop(batch_index, None)
                    progress.message = next(reversed(active_messages.values()), "")
                    if progress_callback:
                        progress_callback(progress)

                    if on_root_result is not None:
                        await on_root_result(result, batch_lines)
                    if ends_dispatch(result):
                        stopped_by = most_severe([stopped_by, result.error_kind])
                        stopped = True

                    cohort = batch_index // parallel_count
                    cohort_done[cohort] += 1
                    if not (result.timed_out and not result.translations):
                        cohort_disproved.add(cohort)
                    elif (
                        cohort_done[cohort] == cohort_sizes[cohort]
                        and cohort not in cohort_disproved
                    ):
                        stopped = True
        finally:
            # Parent cancellation and callback errors must finish child cleanup
            # before workers release the provider or persistent progress store.
            for task in running:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*running, return_exceptions=True)

        if stopped_by is not None and pending:
            activity(f"Stopped after {stopped_by}; {len(pending)} batches were not sent")
        elif stopped and pending:
            activity("Provider requests timed out without usable output; remaining batches stopped")

        # A position that a request repeats can land in two roots. When one root
        # answers it and the other leaves it out, the other fails on its own
        # count although every line it asked for has a translation by now. Never
        # after an early stop: roots that were never sent still hold lines nobody
        # translated, and a result read as a success would hide them.
        lines_of = dict(indexed_batches)
        for result in [] if pending else batch_results:
            if result.success:
                continue
            asked = {str(line["index"]) for line in lines_of[result.batch_index]}
            if asked <= translated_indices:
                result.success = True
                result.error = None
                result.timed_out = False
                progress.failed_batches -= 1

        # Sort batch_results by batch_index to maintain order
        batch_results.sort(key=lambda r: r.batch_index)

        return BatchProcessingResult(
            all_translations=all_translations,
            total_tokens=progress.total_tokens,
            model_used=model_to_use,
            batch_results=batch_results,
            progress=progress,
            stopped_by=stopped_by,
        )

    async def process_batches_stream(
        self,
        lines: list[dict[str, str]],
        source_language: str,
        target_language: str,
        context_title: str | None = None,
        context_media_type: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        batch_size: int | None = None,
        config_override: Optional["TranslationConfig"] = None,
        source: Language | None = None,
        target: Language | None = None,
        media: MediaContext | None = None,
        task_mode: TaskMode = "translate",
        system_prompt: str | None = None,
        chunk_size: int | None = None,
        overlap_context: int = 0,
        context_lines: list[dict[str, str]] | None = None,
    ) -> AsyncGenerator[tuple[BatchResult, BatchProgress]]:
        """
        Process batches and yield results as they complete.

        This is useful for streaming progress updates.

        Args:
            lines: List of subtitle lines to translate
            source_language: Source language code
            target_language: Target language code
            context_title: Optional media title for context
            context_media_type: Optional media type (Episode/Movie)
            model: Optional model override
            temperature: Optional temperature override
            batch_size: Optional batch size override
            config_override: Optional per-request configuration override
            source: Optional named source language, with its script
            target: Optional named target language, with its script
            media: Optional media context handed to the prompt as reference data

        Yields:
            Tuples of (BatchResult, BatchProgress) for each completed batch
        """
        if config_override is None or config_override._smartfast_session_id is None:
            config_override = (config_override or TranslationConfig()).for_operation()
        if self.meter is not None:
            config_override._usage_meter = self.meter
        mode, overlap = _validate_task_options(
            task_mode,
            system_prompt,
            chunk_size,
            overlap_context,
            str(getattr(self.provider, "provider_name", "unknown")),
        )
        effective_overlap = overlap if mode == "transform" else 0
        await self._warm_model_capabilities()
        batches = self.create_batches(
            lines,
            batch_size,
            model=config_override.model or model,
            chunk_size=chunk_size,
            output_ceiling_override=getattr(config_override, "_output_ceiling_override", None),
        )
        root_contexts: dict[int, tuple[list[dict[str, str]], list[dict[str, str]]]] = {}
        if mode == "transform" and effective_overlap > 0 and batches:
            source_context = (
                _split_off_blank(context_lines)[0] if context_lines is not None else lines
            )
            context_window = _copy_cues(source_context)
            line_positions = _locate_in_context(lines, context_window)
            cursor = 0
            for bi, bl in enumerate(batches):
                root_contexts[bi] = _sub_batch_context(
                    context_window, line_positions, cursor, len(bl), effective_overlap, bl
                )
                cursor += len(bl)

        progress = BatchProgress(
            total_batches=len(batches),
            total_lines=len(lines),
        )

        translated_indices: set[str] = set()
        line_counts = Counter(str(line["index"]) for line in lines)
        for i, batch_lines in enumerate(batches):
            before, after = root_contexts.get(i, ([], []))
            batch = TranslationBatch(
                lines=_copy_cues(batch_lines) if mode == "transform" else batch_lines,
                source_language=source_language,
                target_language=target_language,
                context_title=context_title,
                context_media_type=context_media_type,
                source=source,
                target=target,
                media=media,
                task_mode=mode,
                system_prompt=system_prompt if mode == "transform" else None,
                context_before=_copy_cues(before) if before else [],
                context_after=_copy_cues(after) if after else [],
            )

            result = await self.process_batch(
                batch,
                batch_index=i,
                model=model,
                temperature=temperature,
                config_override=config_override,
                _overlap_context=effective_overlap if mode == "transform" else None,
            )

            progress.total_tokens += result.tokens_used
            progress.total_cost += result.cost
            requested = {str(line["index"]) for line in batch_lines}
            translated_indices.update(
                str(t["index"]) for t in result.translations if str(t["index"]) in requested
            )
            # Lines sharing a position are all covered by its translation.
            progress.completed_lines = sum(line_counts[index] for index in translated_indices)
            if not result.success:
                progress.failed_batches += 1

            progress.completed_batches += 1

            yield result, progress
            if ends_dispatch(result):
                # Sending the next batch to a connection that just said stop only repeats the
                # failure (a quota, a rate limit with a long Retry-After, a bad key).
                return

