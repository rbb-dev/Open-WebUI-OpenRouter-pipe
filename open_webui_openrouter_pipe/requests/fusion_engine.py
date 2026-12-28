from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import math
import re
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from ..api.gateway.responses_adapter import _drop_backlog_latch
from ..core.circuit_breaker import CircuitBreaker
from ..core.config import _PIPE_METADATA_KEY, NO_CONTENT_AFTER_TOOLS_FALLBACK
from ..core.errors import OpenRouterAPIError
from ..core.fusion_defaults import (
    DEFAULT_FUSION_JUDGE_SYSTEM_PROMPT,
    DEFAULT_FUSION_PANEL_SYSTEM_PROMPT,
    DEFAULT_FUSION_SYNTHESIS_SYSTEM_PROMPT,
    PANEL_FAILED_ANSWER,
    FusionRunPlan,
)
from ..core.logging_system import SessionLogger
from ..core.utils import CONTINUED_REPLY, join_answer_and_card, merge_usage_stats
from ..storage.owui_files import is_temporary_chat
from ..structured_task.schema import build_response_format_for_model

logger = logging.getLogger(__name__)


def _render_captured_files(files: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for entry in files:
        url = entry.get("url")
        if not isinstance(url, str) or not url or url.startswith("data:"):
            continue
        if entry.get("type") == "image":
            lines.append(f"![tool image]({url})")
        else:
            lines.append(f"[tool file]({url})")
    return "\n".join(lines)


def _member_failure_reason(exc: Exception) -> str:
    if isinstance(exc, OpenRouterAPIError):
        return "the model call failed"
    if isinstance(exc, (TypeError, ValueError)):
        return "the model response could not be processed"
    return "the model call failed before completing"


def _member_refused_before_send() -> str:
    return "the pipe refused this member before sending its request, and did not say why"


def _member_faulted_after_send() -> str:
    return "the request was sent and the model call then failed"


_LOG_DRAIN_TIMEOUT_SECONDS = 1.0


async def _await_own_records_processed(rid: str) -> None:
    while SessionLogger.records_in_flight(rid):
        await asyncio.sleep(0)


async def _drop_member_log_buffer(rid: str) -> None:
    if SessionLogger.log_queue is not None:
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await asyncio.wait_for(
                _await_own_records_processed(rid), _LOG_DRAIN_TIMEOUT_SECONDS
            )
    SessionLogger.release(rid)


def _inner_metadata(metadata: Any) -> dict[str, Any]:
    base = dict(metadata) if isinstance(metadata, dict) else {}
    outer_chat_id = base.get("chat_id")
    for key in ("chat_id", "message_id", "model", "_pipe_exposed_to_origin",
                "_pipe_builtin_ask_user_names", "_pipe_open_webui_owned_names"):
        base.pop(key, None)
    raw_pipe_meta = base.get(_PIPE_METADATA_KEY)
    pipe_meta = copy.deepcopy(raw_pipe_meta) if isinstance(raw_pipe_meta, dict) else {}
    pipe_meta["fusion_inner"] = True
    pipe_meta["temporary_chat"] = is_temporary_chat(outer_chat_id)
    base[_PIPE_METADATA_KEY] = pipe_meta
    return base


def member_server_tools(
    server_tools_config: tuple[dict[str, Any], list[dict[str, Any]]] | None,
    turn_tools: Any,
) -> Any:
    tools_cfg = server_tools_config[0] if server_tools_config is not None else None
    if not tools_cfg:
        return turn_tools
    merged = copy.deepcopy(tools_cfg)
    if isinstance(turn_tools, dict):
        merged.update(copy.deepcopy(turn_tools))
    return merged


async def read_installed_web_tools_config(
    pipe: Any, user_id: str
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    try:
        return await pipe._ensure_filter_manager().collect_installed_web_tools_config(user_id)
    except Exception:
        pipe.logger.warning(
            "Could not read the installed web tools configuration; fusion inner calls "
            "will run without them",
            exc_info=True,
        )
        return None


class FusionMemberResult(NamedTuple):
    model: str
    content: str
    usage: dict[str, Any] | None
    failed: bool
    fail_reason: str | None
    sources: tuple[dict[str, str], ...] = ()
    notices: tuple[str, ...] = ()
    truncated: str | None = None
    delivered: str = ""


class FusionCollector:
    def __init__(self, model: str, live_queue: asyncio.Queue | None = None):
        self.model = model
        self.live_queue = live_queue
        self.usage: dict[str, Any] | None = None
        self.sources: list[dict[str, str]] = []
        self.notices: list[str] = []
        self.delivered: list[str] = []

    async def __call__(self, event: Any) -> None:
        if not isinstance(event, dict):
            return
        etype = event.get("type")
        raw = event.get("data")
        data = raw if isinstance(raw, dict) else {}
        if etype == "chat:message:delta":
            text = data.get("content")
            if isinstance(text, str) and text:
                self.delivered.append(text)
                if self.live_queue is not None:
                    await self.live_queue.put(("delta", self.model, text))
        elif etype == "fusion_inner:reasoning.delta":
            text = data.get("delta")
            if isinstance(text, str) and text and self.live_queue is not None:
                await self.live_queue.put(("reasoning", self.model, text))
        elif etype == "chat:completion":
            usage = data.get("usage")
            if isinstance(usage, dict) and usage:
                self.usage = usage
        elif etype == "source":
            info = data.get("source")
            if isinstance(info, dict):
                url = info.get("url")
                if isinstance(url, str) and url.strip():
                    title = info.get("name")
                    self.sources.append({
                        "url": url.strip(),
                        "title": title.strip() if isinstance(title, str) and title.strip() else url.strip(),
                    })
        elif etype == "pipe:member.notice":
            text = data.get("content")
            if isinstance(text, str) and text:
                self.notices.append(text)


_UNSET: Any = object()


@dataclass(slots=True)
class FusionInnerInvocation:
    orchestrator: Any
    messages: list
    outer_model_id: str
    user: dict
    request: Any
    event_call: Any
    metadata: Any
    tools: Any
    valves: Any
    session: Any
    pipe_identifier: str
    allowlist_norm_ids: set = field(default_factory=set)
    enforced_norm_ids: set = field(default_factory=set)
    catalog_norm_ids: set = field(default_factory=set)
    features: dict = field(default_factory=dict)
    user_id: str = ""
    disable_native_websearch: Any = None
    user_valves: Any = None
    rejected_user_valves: list = field(default_factory=list)
    user_zdr_decision: Any = None
    user_model: Any = _UNSET
    user_model_resolved: bool = False
    attachment_bytes: dict = field(default_factory=dict)
    input_file_sizes: dict = field(default_factory=dict)
    no_usable_member: bool = False
    tool_breaker: Any = None


async def run_fusion_member(
    pipe: Any,
    invocation: FusionInnerInvocation,
    *,
    model: str,
    messages: list,
    system_prompt: str,
    max_tool_calls: int,
    live_queue: asyncio.Queue | None,
    server_tools_config: tuple[dict[str, Any], list[dict[str, Any]]] | None = None,
    temperature: float | None = None,
    response_format: dict[str, Any] | None = None,
) -> FusionMemberResult:
    inner_body: dict[str, Any] = {
        "model": model,
        "stream": True,
        "messages": [{"role": "system", "content": system_prompt}, *[dict(m) for m in messages]],
    }
    if temperature is not None:
        inner_body["temperature"] = temperature
    if response_format is not None:
        inner_body["response_format"] = response_format
    if invocation.disable_native_websearch is not None:
        inner_body["disable_native_websearch"] = invocation.disable_native_websearch
    inner_valves = build_inner_valves(invocation.valves, max_tool_calls=max_tool_calls)
    inner_metadata = _inner_metadata(invocation.metadata)
    pipe_meta = inner_metadata[_PIPE_METADATA_KEY]
    turn_tools = pipe_meta.get("server_tools")
    turn_stop = pipe_meta.get("stop_server_tools_when")
    pipe_meta.pop("direct_uploads_warnings", None)
    effective_tools = member_server_tools(server_tools_config, turn_tools)
    if effective_tools is not turn_tools:
        pipe_meta["server_tools"] = effective_tools
    if server_tools_config is not None:
        stop_when = server_tools_config[1]
        if stop_when and not isinstance(turn_stop, list):
            pipe_meta["stop_server_tools_when"] = copy.deepcopy(stop_when)
    identifier_metadata = {
        **inner_metadata,
        "chat_id": (invocation.metadata or {}).get("chat_id"),
    }
    inner_rid = f"fusion-inner-{uuid.uuid4().hex[:12]}"
    request_token = SessionLogger.request_id.set(inner_rid)
    continued_token = CONTINUED_REPLY.set(None)
    outer_ctx = pipe._TOOL_CONTEXT.get()
    ctx = None
    token = None
    captured_files: list[dict[str, Any]] = []

    async def _files_only_emitter(event: Any) -> None:
        if not isinstance(event, dict) or event.get("type") != "files":
            return
        data = event.get("data")
        files = data.get("files") if isinstance(data, dict) else None
        if isinstance(files, list):
            captured_files.extend(f for f in files if isinstance(f, dict))

    if outer_ctx is not None:
        from ..tools.tool_executor import _request_address_budget, _ToolExecutionContext

        _request_address_budget(outer_ctx)
        ctx = _ToolExecutionContext(
            queue=asyncio.Queue(maxsize=50),
            per_request_semaphore=outer_ctx.per_request_semaphore,
            global_semaphore=outer_ctx.global_semaphore,
            timeout=outer_ctx.timeout,
            batch_timeout=outer_ctx.batch_timeout,
            idle_timeout=outer_ctx.idle_timeout,
            user_id=invocation.user_id,
            event_emitter=_files_only_emitter,
            request=outer_ctx.request,
            user=outer_ctx.user,
            resolved_user=invocation.user_model,
            resolved_user_done=invocation.user_model_resolved,
            metadata=identifier_metadata,
            request_id=SessionLogger.request_id.get() or "",
            fusion_inner=True,
            tool_breaker=invocation.tool_breaker,
            tool_call_budget=max_tool_calls,
            messages=outer_ctx.messages,
            parallel_tools=invocation.valves.MAX_PARALLEL_TOOLS_PER_REQUEST,
            address_verdicts=outer_ctx.address_verdicts,
            address_budget=outer_ctx.address_budget,
        )
        token = pipe._TOOL_CONTEXT.set(ctx)
    collector = FusionCollector(model, live_queue)
    sink: dict[str, Any] = {}
    try:
        result = await invocation.orchestrator.process_request(
            inner_body,
            invocation.user,
            invocation.request,
            collector,
            invocation.event_call,
            identifier_metadata,
            invocation.tools,
            None,
            None,
            inner_valves,
            invocation.session,
            model,
            invocation.pipe_identifier,
            set(invocation.allowlist_norm_ids),
            set(invocation.enforced_norm_ids),
            set(invocation.catalog_norm_ids),
            dict(invocation.features or {}),
            user_id=invocation.user_id,
            outcome_sink=sink,
            user_valves=invocation.user_valves,
            rejected_user_valves=list(invocation.rejected_user_valves),
            user_zdr_decision=invocation.user_zdr_decision,
            resolved_user_model=invocation.user_model,
            resolved_user_done=invocation.user_model_resolved,
            attachment_bytes=invocation.attachment_bytes,
            input_file_sizes=invocation.input_file_sizes,
        )
        content = result if isinstance(result, str) else ""
        if captured_files:
            rendered_files = _render_captured_files(captured_files)
            if rendered_files:
                content = (
                    f"{content}\n\n{rendered_files}" if content.strip() else rendered_files
                )
        if "error_occurred" not in sink:
            logger.warning(
                "fusion member %s was refused before its request was sent; the rendered "
                "card was: %s", model, content,
            )
            narrowed = sink.get("member_refusal_reason")
            return FusionMemberResult(
                model=model, content="", usage=collector.usage, failed=True,
                fail_reason=narrowed if isinstance(narrowed, str) and narrowed
                else _member_refused_before_send(),
                sources=tuple(collector.sources),
                notices=tuple(collector.notices),
            )
        empty_result = not content.strip() or content == NO_CONTENT_AFTER_TOOLS_FALLBACK
        faulted = bool(sink.get("error_occurred")) or bool(sink.get("member_ended_early"))
        failed = bool(sink.get("error_occurred")) or empty_result
        reason = sink.get("reason") if failed else None
        if failed and not isinstance(reason, str):
            reason = _member_faulted_after_send() if faulted else "the model returned no answer"
        truncated = sink.get("answer_truncated")
        truncated = truncated if isinstance(truncated, str) and truncated else None
        return FusionMemberResult(
            model=model, content=content, usage=collector.usage,
            failed=failed, fail_reason=reason if isinstance(reason, str) else None,
            sources=tuple(collector.sources),
            notices=tuple(collector.notices),
            truncated=truncated,
            delivered="".join(collector.delivered),
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("fusion member %s failed", model, exc_info=True)
        return FusionMemberResult(
            model=model, content="", usage=collector.usage,
            failed=True, fail_reason=_member_failure_reason(exc),
            sources=tuple(collector.sources),
            notices=tuple(collector.notices),
        )
    finally:
        _drop_backlog_latch(SessionLogger.request_id.get() or "")
        CONTINUED_REPLY.reset(continued_token)
        SessionLogger.request_id.reset(request_token)
        if token is not None:
            pipe._TOOL_CONTEXT.reset(token)
        if ctx is not None:
            pipe._ensure_tool_executor()._withdraw_unstarted_calls(ctx)
            for worker in ctx.workers:
                worker.cancel()
            await asyncio.gather(*ctx.workers, return_exceptions=True)
        await asyncio.shield(_drop_member_log_buffer(inner_rid))


def build_inner_valves(valves: Any, *, max_tool_calls: int) -> Any:
    loops = min(int(max_tool_calls), int(valves.MAX_FUNCTION_CALL_LOOPS))
    return valves.model_copy(update={
        "MAX_FUNCTION_CALL_LOOPS": loops,
        "COSTS_REDIS_DUMP": False,
    })


ANALYSIS_KEYS = frozenset(
    {"consensus", "contradictions", "partial_coverage", "unique_insights", "blind_spots"}
)

_STR_ARRAY = {"type": "array", "items": {"type": "string"}}

ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "consensus": _STR_ARRAY,
        "contradictions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "stances": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "model": {"type": "string"},
                                "stance": {"type": "string"},
                            },
                            "required": ["model", "stance"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["topic", "stances"],
                "additionalProperties": False,
            },
        },
        "partial_coverage": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "models": _STR_ARRAY,
                    "point": {"type": "string"},
                },
                "required": ["models", "point"],
                "additionalProperties": False,
            },
        },
        "unique_insights": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "model": {"type": "string"},
                    "insight": {"type": "string"},
                },
                "required": ["model", "insight"],
                "additionalProperties": False,
            },
        },
        "blind_spots": _STR_ARRAY,
    },
    "required": sorted(ANALYSIS_KEYS),
    "additionalProperties": False,
}


def build_analysis_response_format(judge_model: str) -> dict[str, Any]:
    return build_response_format_for_model(
        name="fusion_analysis", schema=copy.deepcopy(ANALYSIS_SCHEMA), model_id=judge_model
    )


def parse_analysis(text: str) -> dict[str, Any] | None:
    stripped = (text or "").strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
    stripped = re.sub(r"\s*```$", "", stripped)
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(stripped[start:end + 1])
    except (RecursionError, TypeError, ValueError):
        return None
    if not isinstance(obj, dict) or set(obj) != ANALYSIS_KEYS:
        return None
    return obj


def resolve_fusion_prompt(valve_value: Any, default: str) -> str:
    text = valve_value if isinstance(valve_value, str) else ""
    return text.strip() and text or default


def item_text(item: Any) -> str | None:
    if not isinstance(item, dict):
        return None
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            text for p in content
            if isinstance(p, dict) and isinstance(text := p.get("text"), str)
        ]
        if parts:
            return "\n".join(parts)
    return None


def latest_user_text(input_items: Any) -> str:
    if isinstance(input_items, str):
        return input_items
    if not isinstance(input_items, list):
        return ""
    for item in reversed(input_items):
        if not isinstance(item, dict) or item.get("role") != "user":
            continue
        return item_text(item) or ""
    return ""


_MEMORY_CONTEXT_RE = re.compile(r"\n?<memory_context>\n.*\n</memory_context>\s*\Z", re.DOTALL)


def without_memory_context(text: str) -> str:
    return _MEMORY_CONTEXT_RE.sub("", text)


def messages_without_memory_context(messages: list[Any]) -> list[Any]:
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        cleaned: Any = content
        if isinstance(content, str):
            cleaned = without_memory_context(content)
        elif isinstance(content, list):
            cleaned = []
            for part in content:
                text = part.get("text") if isinstance(part, dict) else None
                if isinstance(text, str) and (kept := without_memory_context(text)) != text:
                    if kept:
                        cleaned.append({**part, "text": kept})
                    continue
                cleaned.append(part)
        return [*messages[:index], {**message, "content": cleaned}, *messages[index + 1:]]
    return messages


def asks_for_help(text: str) -> bool:
    return without_memory_context(text).strip().lower() == "help"


def _panel_gate(pipe: Any) -> Any:
    from ..pipe import _get_process_limits

    return _get_process_limits().for_id(getattr(pipe, "id", "")).panel_semaphore


def degrade_note(result: FusionMemberResult) -> str:
    reason = (result.fail_reason or "no usable answer").strip()
    return f"*(panel member failed: {reason})*"


def member_delivered_text(result: FusionMemberResult) -> str:
    if result.truncated:
        return f"{result.content}\n\n{synthesis_truncated_note(result)}"
    if not result.failed:
        return result.content
    delivered = result.delivered.strip()
    if not delivered:
        return degrade_note(result)
    return join_answer_and_card(delivered, degrade_note(result))


def synthesis_degrade_note(result: FusionMemberResult) -> str:
    reason = (result.fail_reason or "no usable answer").strip()
    return f"*(final answer cut off: {reason})*"


def synthesis_truncated_note(result: FusionMemberResult) -> str:
    return f"*(cut off before it finished: {result.truncated})*"


def _member_draft(res: FusionMemberResult) -> str:
    if res.truncated:
        return f"{res.content}\n\n{synthesis_truncated_note(res)}"
    return degrade_note(res) if res.failed else res.content


def build_judge_input(question: str, results: list[FusionMemberResult]) -> list[dict[str, Any]]:
    blocks: list[str] = []
    for res in results:
        blocks.append(f"## PANEL ANSWER — model id: {res.model}\n\n{member_delivered_text(res)}")
    payload = (
        f"# USER QUESTION\n\n{question}\n\n# PANEL ANSWERS\n\n" + "\n\n".join(blocks)
    )
    return [{"role": "user", "content": [{"type": "input_text", "text": payload}]}]


def build_synthesis_material(results: list[FusionMemberResult], analysis: dict[str, Any] | None) -> str:
    blocks: list[str] = []
    for res in results:
        blocks.append(
            f"### DRAFT — internal model id: {res.model}\n\n{member_delivered_text(res)}"
        )
    analysis_text = json.dumps(analysis, ensure_ascii=False) if analysis else "(absent)"
    return (
        "[BACKGROUND MATERIAL — prepared before this turn; not visible to the user]\n\n"
        "## DRAFTS\n\n" + "\n\n".join(blocks) + "\n\n## ANALYSIS\n\n" + analysis_text
    )


def aggregate_sources(results: list[FusionMemberResult]) -> list[dict[str, str]]:
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for res in results:
        for src in res.sources:
            url = src.get("url") or ""
            url = url.removesuffix("?utm_source=openai")
            if not url or url in seen:
                continue
            seen.add(url)
            title = src.get("title") or url
            if title == src.get("url"):
                title = url
            out.append({"url": url, "title": title})
    return out


async def run_internal_fusion(
    pipe: Any,
    *,
    invocation: FusionInnerInvocation,
    plan: FusionRunPlan,
) -> AsyncGenerator[dict[str, Any], None]:
    valves = invocation.valves
    invocation.tool_breaker = CircuitBreaker(
        threshold=valves.BREAKER_MAX_FAILURES, window_seconds=math.inf
    )
    panel_prompt = resolve_fusion_prompt(
        getattr(valves, "FUSION_PANEL_SYSTEM_PROMPT", ""), DEFAULT_FUSION_PANEL_SYSTEM_PROMPT
    )
    judge_prompt = resolve_fusion_prompt(
        getattr(valves, "FUSION_JUDGE_SYSTEM_PROMPT", ""), DEFAULT_FUSION_JUDGE_SYSTEM_PROMPT
    )
    synthesis_prompt = resolve_fusion_prompt(
        getattr(valves, "FUSION_SYNTHESIS_SYSTEM_PROMPT", ""), DEFAULT_FUSION_SYNTHESIS_SYSTEM_PROMPT
    )
    web_tools_config = await read_installed_web_tools_config(pipe, invocation.user_id)
    item_id = f"st_fusion_internal_{uuid.uuid4().hex[:12]}"
    total_usage: dict[str, Any] = {}
    live_queue: asyncio.Queue = asyncio.Queue()
    member_tasks: list[asyncio.Task] = []
    seen_notices: set[str] = set()

    def _fresh_notices(model: str, res: FusionMemberResult, stage: str) -> list[dict[str, Any]]:
        fresh: list[dict[str, Any]] = []
        for notice in res.notices:
            if notice in seen_notices:
                continue
            seen_notices.add(notice)
            fresh.append({
                "type": "pipe:member.notice",
                "data": {"content": f"{model} ({stage}): {notice}"},
            })
        return fresh

    async def _upstream_call(coro: Any) -> Any:
        gate = _panel_gate(pipe)
        if gate is None:
            return await coro
        await gate.acquire()
        try:
            return await coro
        finally:
            gate.release()

    async def _member_wrapper(member_model: str) -> None:
        try:
            res = await _upstream_call(
                run_fusion_member(
                    pipe,
                    invocation,
                    model=member_model,
                    messages=invocation.messages,
                    system_prompt=panel_prompt,
                    max_tool_calls=plan.max_tool_calls,
                    live_queue=live_queue,
                    server_tools_config=web_tools_config,
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("fusion member %s failed", member_model, exc_info=True)
            res = FusionMemberResult(
                model=member_model, content="", usage=None,
                failed=True, fail_reason=_member_failure_reason(exc),
            )
        await live_queue.put(("member_done", member_model, res))

    try:
        yield {"type": "response.created",
               "response": {"id": f"resp_{item_id}", "model": invocation.outer_model_id,
                            "created_at": time.time()}}
        yield {"type": "response.in_progress", "response": {}}
        yield {"type": "response.output_item.added", "output_index": 0,
               "item": {"id": item_id, "type": "openrouter:fusion", "status": "in_progress"}}
        yield {"type": "response.fusion_call.in_progress", "output_index": 0, "item_id": item_id}
        for member_model in plan.panel_models:
            yield {"type": "response.fusion_call.panel.added", "output_index": 0,
                   "item_id": item_id, "model": member_model}

        for member_model in plan.panel_models:
            member_tasks.append(asyncio.create_task(_member_wrapper(member_model)))

        results: dict[str, FusionMemberResult] = {}
        done_members = 0
        while done_members < len(member_tasks):
            kind, member_model, payload = await live_queue.get()
            if kind == "delta":
                yield {"type": "response.fusion_call.panel.delta", "output_index": 0,
                       "item_id": item_id, "model": member_model, "delta": payload}
            elif kind == "reasoning":
                yield {"type": "response.fusion_call.panel.reasoning.delta", "output_index": 0,
                       "item_id": item_id, "model": member_model, "delta": payload}
            elif kind == "member_done":
                done_members += 1
                results[member_model] = payload
                if payload.usage:
                    total_usage = merge_usage_stats(total_usage, payload.usage)
                for notice in _fresh_notices(member_model, payload, "panel member"):
                    yield notice
                content = member_delivered_text(payload)
                yield {"type": "response.fusion_call.panel.completed", "output_index": 0,
                       "item_id": item_id, "model": member_model, "content": content}

        ordered = [results[m] for m in dict.fromkeys(plan.panel_models) if m in results]
        usable = [r for r in ordered if not r.failed]
        invocation.no_usable_member = not usable
        if not usable:
            pipe._circuit_breaker.record_failure(invocation.user_id)
        analysis: dict[str, Any] | None = None
        judge_res: FusionMemberResult | None = None
        repair_res: FusionMemberResult | None = None
        synth_result: FusionMemberResult | None = None
        question = latest_user_text(invocation.messages)

        if usable:
            yield {"type": "response.fusion_call.analysis.in_progress", "output_index": 0,
                   "item_id": item_id, "judge_model": plan.judge_model}
            judge_queue: asyncio.Queue = asyncio.Queue()

            async def _judge_wrapper(judge_messages: list) -> None:
                try:
                    res = await _upstream_call(
                        run_fusion_member(
                            pipe,
                            invocation,
                            model=plan.judge_model,
                            messages=judge_messages,
                            system_prompt=judge_prompt,
                            max_tool_calls=plan.max_tool_calls,
                            live_queue=judge_queue,
                            server_tools_config=web_tools_config,
                            temperature=0.0,
                            response_format=build_analysis_response_format(plan.judge_model),
                        )
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "fusion member %s failed", plan.judge_model, exc_info=True
                    )
                    res = FusionMemberResult(
                        model=plan.judge_model, content="", usage=None,
                        failed=True, fail_reason=_member_failure_reason(exc),
                    )
                await judge_queue.put(("member_done", plan.judge_model, res))

            judge_task = asyncio.create_task(_judge_wrapper(build_judge_input(question, ordered)))
            member_tasks.append(judge_task)
            while judge_res is None:
                kind, _judge_model, payload = await judge_queue.get()
                if kind == "reasoning":
                    yield {"type": "response.fusion_call.analysis.reasoning.delta",
                           "output_index": 0, "item_id": item_id,
                           "model": plan.judge_model, "delta": payload}
                elif kind == "member_done":
                    judge_res = payload
            for notice in _fresh_notices(plan.judge_model, judge_res, "judge"):
                yield notice
            if judge_res.usage:
                total_usage = merge_usage_stats(total_usage, judge_res.usage)
            analysis = parse_analysis(judge_res.content) if not judge_res.failed else None
            if analysis is None and not judge_res.failed:
                repair_task = asyncio.create_task(_judge_wrapper(
                    build_judge_input(question, ordered) + [
                        {"role": "assistant", "content": judge_res.content},
                        {"role": "user", "content": (
                            "Your previous output was not a single valid JSON object with exactly "
                            "the five required keys. Emit ONLY the corrected JSON object now — "
                            "no prose, no fences."
                        )},
                    ]
                ))
                member_tasks.append(repair_task)
                while repair_res is None:
                    kind, _judge_model, payload = await judge_queue.get()
                    if kind == "reasoning":
                        yield {"type": "response.fusion_call.analysis.reasoning.delta",
                               "output_index": 0, "item_id": item_id,
                               "model": plan.judge_model, "delta": payload}
                    elif kind == "member_done":
                        repair_res = payload
                for notice in _fresh_notices(plan.judge_model, repair_res, "judge"):
                    yield notice
                if repair_res.usage:
                    total_usage = merge_usage_stats(total_usage, repair_res.usage)
                analysis = parse_analysis(repair_res.content) if not repair_res.failed else None
            if analysis is not None:
                yield {"type": "response.fusion_call.analysis.completed", "output_index": 0,
                       "item_id": item_id, "analysis": analysis}

        yield {"type": "response.fusion_call.completed", "output_index": 0, "item_id": item_id}
        done_item: dict[str, Any] = {
            "id": item_id, "type": "openrouter:fusion", "status": "completed",
            "responses": [
                {"model": r.model, "content": member_delivered_text(r)}
                for r in ordered
            ],
        }
        if analysis is not None:
            done_item["analysis"] = analysis
        run_sources = aggregate_sources(
            ordered + [r for r in (judge_res, repair_res) if r is not None]
        )
        if run_sources:
            done_item["sources"] = run_sources
        yield {"type": "response.output_item.done", "output_index": 0, "item": done_item}

        synth_text = ""
        if not usable:
            yield {"type": "response.output_item.added", "output_index": 1,
                   "item": {"type": "message"}}
            yield {"type": "response.output_text.done", "output_index": 1,
                   "text": PANEL_FAILED_ANSWER, "no_usable_member": True}
        else:
            material = build_synthesis_material(ordered, analysis)
            synth_messages = [
                {"role": "system", "content": material},
                *[dict(m) for m in invocation.messages],
            ]
            yield {"type": "response.fusion_call.synthesis.in_progress",
                   "output_index": 0, "item_id": item_id, "model": plan.synthesis_model}
            synth_queue: asyncio.Queue = asyncio.Queue()

            async def _synth_wrapper() -> None:
                try:
                    res = await _upstream_call(
                        run_fusion_member(
                            pipe,
                            invocation,
                            model=plan.synthesis_model,
                            messages=synth_messages,
                            system_prompt=synthesis_prompt,
                            max_tool_calls=plan.max_tool_calls,
                            live_queue=synth_queue,
                            server_tools_config=web_tools_config,
                        )
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "fusion member %s failed", plan.synthesis_model, exc_info=True
                    )
                    res = FusionMemberResult(
                        model=plan.synthesis_model, content="", usage=None,
                        failed=True, fail_reason=_member_failure_reason(exc),
                    )
                await synth_queue.put(("member_done", plan.synthesis_model, res))

            synth_task = asyncio.create_task(_synth_wrapper())
            member_tasks.append(synth_task)
            opened = False
            while synth_result is None:
                kind, _model, payload = await synth_queue.get()
                if kind == "delta":
                    if not opened:
                        yield {"type": "response.output_item.added", "output_index": 1,
                               "item": {"type": "message"}}
                        opened = True
                    synth_text += payload
                    yield {"type": "response.output_text.delta", "output_index": 1,
                           "delta": payload}
                elif kind == "reasoning":
                    yield {"type": "response.fusion_call.synthesis.reasoning.delta",
                           "output_index": 0, "item_id": item_id,
                           "model": plan.synthesis_model, "delta": payload}
                elif kind == "member_done":
                    synth_result = payload
            for notice in _fresh_notices(plan.synthesis_model, synth_result, "final answer"):
                yield notice
            if synth_result.usage:
                total_usage = merge_usage_stats(total_usage, synth_result.usage)
            if not synth_result.failed and synth_result.content and not synth_result.truncated:
                final_text = synth_result.content
            elif not synth_result.truncated and synth_text:
                final_text = join_answer_and_card(
                    synth_text, synthesis_degrade_note(synth_result)
                )
                yield {"type": "response.output_text.delta", "output_index": 1,
                       "delta": final_text[len(synth_text):]}
            elif synth_result.truncated:
                final_text = join_answer_and_card(
                    synth_result.content, synthesis_truncated_note(synth_result)
                )
                yield {"type": "response.output_text.delta", "output_index": 1,
                       "delta": synthesis_truncated_note(synth_result)}
            else:
                final_text = (
                    "The final synthesis step failed, but the panel answers above are "
                    "complete and usable."
                )
                if not opened:
                    yield {"type": "response.output_item.added", "output_index": 1,
                           "item": {"type": "message"}}
                    opened = True
                yield {"type": "response.output_text.delta", "output_index": 1,
                       "delta": final_text}
            if not opened:
                yield {"type": "response.output_item.added", "output_index": 1,
                       "item": {"type": "message"}}
            yield {"type": "response.output_text.done", "output_index": 1, "text": final_text}

        synth_usage = synth_result.usage if synth_result is not None else None
        synth_prompt = (synth_usage or {}).get("prompt_tokens")
        if synth_prompt is None:
            synth_prompt = (synth_usage or {}).get("input_tokens")
        synth_completion = (synth_usage or {}).get("completion_tokens")
        if synth_completion is None:
            synth_completion = (synth_usage or {}).get("output_tokens")
        if synth_prompt is not None:
            total_usage["prompt_tokens"] = synth_prompt
        else:
            total_usage.pop("prompt_tokens", None)
        if synth_completion is not None:
            total_usage["completion_tokens"] = synth_completion
        else:
            total_usage.pop("completion_tokens", None)

        completed_response: dict[str, Any] = {
            "model": invocation.outer_model_id, "output": [], "usage": total_usage,
        }
        terminal_sources = aggregate_sources(
            [*ordered, *(r for r in (judge_res, repair_res, synth_result) if r is not None)]
        )
        if terminal_sources:
            completed_response["sources"] = terminal_sources
        yield {"type": "response.completed", "response": completed_response}
    finally:
        for task in member_tasks:
            if not task.done():
                task.cancel()
        if member_tasks:
            await asyncio.gather(*member_tasks, return_exceptions=True)
