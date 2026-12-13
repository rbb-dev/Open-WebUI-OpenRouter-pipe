
import asyncio
import base64
import copy
import json
import time
from typing import Any, cast
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from open_webui_openrouter_pipe import EncryptedStr, Pipe
from open_webui_openrouter_pipe.core.config import NO_CONTENT_AFTER_TOOLS_FALLBACK, _PIPE_METADATA_KEY, Valves
from open_webui_openrouter_pipe.core.errors import OpenRouterAPIError
from open_webui_openrouter_pipe.core.fusion_defaults import (
    DEFAULT_FUSION_JUDGE_SYSTEM_PROMPT,
    DEFAULT_FUSION_PANEL_SYSTEM_PROMPT,
    DEFAULT_FUSION_SYNTHESIS_SYSTEM_PROMPT,
    FusionRunPlan,
)
from open_webui_openrouter_pipe.requests.fusion_engine import (
    ANALYSIS_SCHEMA,
    FusionCollector,
    FusionInnerInvocation,
    FusionMemberResult,
    aggregate_sources,
    build_analysis_response_format,
    _inner_metadata,
    build_inner_valves,
    parse_analysis,
    resolve_fusion_prompt,
    run_fusion_member,
)

VALID_ANALYSIS = {"consensus": ["c"], "contradictions": [], "partial_coverage": [],
                  "unique_insights": [], "blind_spots": []}


@pytest_asyncio.fixture
async def orchestrator_and_pipe():
    import logging

    from open_webui_openrouter_pipe.requests.orchestrator import RequestOrchestrator

    pipe = Pipe()
    # A usable key: every reader of `API_KEY` goes through
    # `Pipe._resolve_openrouter_api_key`, which refuses an unset one, so a keyless pipe
    # refuses the member call before it reaches the transport these arms stub.
    pipe.valves.API_KEY = EncryptedStr("sk-test-key")
    logger = logging.getLogger("test_fusion_engine")
    logger.setLevel(logging.DEBUG)
    orchestrator = RequestOrchestrator(pipe, logger)
    yield orchestrator, pipe
    await pipe.close()


class TestBuildInnerMetadata:
    def test_marker_set_and_ids_dropped(self):
        outer = {
            "chat_id": "chat-1", "message_id": "msg-1", "session_id": "sess-1",
            "model": {"id": "openrouter.openrouter/fusion"},
            _PIPE_METADATA_KEY: {"server_tools": {"web_search": {}}},
            "other": "keep",
        }
        inner = _inner_metadata(outer)
        assert inner[_PIPE_METADATA_KEY]["fusion_inner"] is True
        assert "chat_id" not in inner and "message_id" not in inner and "model" not in inner
        assert inner["other"] == "keep"

    def test_outer_untouched_deep(self):
        outer: dict[str, Any] = {_PIPE_METADATA_KEY: {"server_tools": {"web_search": {}}}, "chat_id": "c"}
        inner = _inner_metadata(outer)
        inner[_PIPE_METADATA_KEY]["server_tools"]["web_fetch"] = {}
        assert "web_fetch" not in outer[_PIPE_METADATA_KEY]["server_tools"]

    def test_none_metadata(self):
        assert _inner_metadata(None)[_PIPE_METADATA_KEY]["fusion_inner"] is True

    def test_unpicklable_shared_objects_survive(self):
        import threading

        lock = threading.Lock()
        outer = {
            "chat_id": "c",
            "tools": {"t": {"callable": lambda: None, "client": lock}},
            "mcp_clients": [lock],
            "files": [{"id": "f1"}],
        }
        inner = _inner_metadata(outer)
        assert inner[_PIPE_METADATA_KEY]["fusion_inner"] is True
        assert "chat_id" not in inner
        assert inner["tools"] is outer["tools"]
        assert inner["mcp_clients"] is outer["mcp_clients"]
        assert inner["files"] is outer["files"]

    @pytest.mark.asyncio
    async def test_live_future_in_metadata_survives(self):
        from types import SimpleNamespace

        fut = asyncio.get_running_loop().create_future()
        holder = SimpleNamespace(session_future=fut)
        outer = {"tools": {"m": {"client": holder}}}
        inner = _inner_metadata(outer)
        assert inner["tools"]["m"]["client"] is holder
        fut.cancel()

    def test_per_member_bases_isolated_without_touching_shared(self):
        shared_tools = {"t": {"spec": {"name": "t"}}}
        outer = {"tools": shared_tools, _PIPE_METADATA_KEY: {"server_tools": {"web_search": {}}}}
        first = _inner_metadata(outer)
        second = _inner_metadata(outer)
        first[_PIPE_METADATA_KEY]["server_tools"]["web_fetch"] = {}
        first["extra"] = 1
        assert "web_fetch" not in second[_PIPE_METADATA_KEY]["server_tools"]
        assert "web_fetch" not in outer[_PIPE_METADATA_KEY]["server_tools"]
        assert "extra" not in outer
        assert "extra" not in second
        assert outer["tools"] is shared_tools
        assert first["tools"] is shared_tools
        assert second["tools"] is shared_tools


class TestBuildInnerValves:
    def test_loop_cap_and_cost_dump(self):
        valves = Valves(MAX_FUNCTION_CALL_LOOPS=25, COSTS_REDIS_DUMP=True)
        inner = build_inner_valves(valves, max_tool_calls=8)
        assert inner.MAX_FUNCTION_CALL_LOOPS == 8
        assert inner.COSTS_REDIS_DUMP is False
        assert valves.MAX_FUNCTION_CALL_LOOPS == 25

    def test_admin_cap_wins_when_lower(self):
        assert build_inner_valves(Valves(MAX_FUNCTION_CALL_LOOPS=3), max_tool_calls=16).MAX_FUNCTION_CALL_LOOPS == 3


class TestFusionCollector:
    @pytest.mark.asyncio
    async def test_content_reasoning_usage_sources(self):
        q: asyncio.Queue = asyncio.Queue()
        col = FusionCollector("m/x", q)
        await col({"type": "chat:message:delta", "data": {"content": "he"}})
        await col({"type": "fusion_inner:reasoning.delta", "data": {"delta": "think"}})
        await col({"type": "chat:completion", "data": {"usage": {"cost": 0.1}}})
        await col({"type": "source", "data": {"source": {"url": "https://a.example", "name": "A"}}})
        await col("junk")
        assert col.usage == {"cost": 0.1}
        assert col.sources == [{"url": "https://a.example", "title": "A"}]
        items = []
        while not q.empty():
            items.append(q.get_nowait())
        assert items == [("delta", "m/x", "he"), ("reasoning", "m/x", "think")]


class TestParseAnalysis:
    def test_plain_and_fenced(self):
        assert parse_analysis(json.dumps(VALID_ANALYSIS)) == VALID_ANALYSIS
        assert parse_analysis("```json\n" + json.dumps(VALID_ANALYSIS) + "\n```") == VALID_ANALYSIS

    def test_wrong_keys_and_junk(self):
        bad = dict(VALID_ANALYSIS, extra=1)
        assert parse_analysis(json.dumps(bad)) is None
        assert parse_analysis("no json") is None
        assert parse_analysis("") is None


class TestAggregateSources:
    def test_dedupe_and_utm_strip(self):
        r1 = FusionMemberResult("a", "x", None, False, None,
                                ({"url": "https://a.example?utm_source=openai", "title": "A"},))
        r2 = FusionMemberResult("b", "y", None, False, None,
                                ({"url": "https://a.example", "title": "A2"},
                                 {"url": "https://c.example", "title": "C"}))
        assert aggregate_sources([r1, r2]) == [
            {"url": "https://a.example", "title": "A"},
            {"url": "https://c.example", "title": "C"},
        ]

def _prepare_pipe(pipe):
    pipe._artifact_store._db_fetch = AsyncMock(return_value=None)
    pipe._ensure_tool_executor()._build_direct_tool_server_registry = Mock(return_value={})


def _invocation(orchestrator, pipe, valves, *, messages=None, enforced=None, catalog=None):
    # The single funnel for every valve this file builds. The member leg reads `API_KEY`
    # through `Pipe._resolve_openrouter_api_key`, which refuses an unset one, so a
    # keyless valve refuses the call before it reaches the transport these arms stub --
    # and this file builds its valves with `Valves(...)` rather than from the fixture's.
    if not str(valves.API_KEY or "").strip():
        object.__setattr__(valves, "API_KEY", EncryptedStr("sk-test-key"))
    return FusionInnerInvocation(
        orchestrator=orchestrator,
        messages=messages or [{"role": "user", "content": "What is OpenRouter?"}],
        outer_model_id="openrouter/fusion",
        user={"id": "u1"},
        request=None,
        event_call=None,
        metadata={"chat_id": "outer-chat", "message_id": "outer-msg"},
        tools={},
        session=cast(Any, object()),
        pipe_identifier="test-pipe",
        valves=valves,
        allowlist_norm_ids=set(),
        enforced_norm_ids=set(enforced or set()),
        catalog_norm_ids=set(catalog or set()),
        features={},
        user_id="u1",
    )


def _capture_stream(captured, events=None, fail_first_with=None, pre_events=None):
    state = {"calls": 0}

    async def fake_stream(self, session, request_body, **kwargs):
        state["calls"] += 1
        captured.append(dict(request_body))
        if fail_first_with is not None and state["calls"] == 1:
            for pre in pre_events or []:
                yield pre
            raise fail_first_with
        for event in events or [
            {"type": "response.created", "response": {"model": request_body.get("model")}},
            {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message"}},
            {"type": "response.output_text.delta", "output_index": 0, "delta": "member answer"},
            {"type": "response.output_text.done", "output_index": 0, "text": "member answer"},
            {"type": "response.completed",
             "response": {"output": [], "usage": {"cost": 0.2, "total_tokens": 9},
                          "model": request_body.get("model")}},
        ]:
            yield event

    return fake_stream


class TestRunFusionMemberReentry:
    async def _run(self, orchestrator_and_pipe, monkeypatch, *,
                   model="openai/gpt-5", registry=None, enforced=None,
                   catalog=None, fail_first_with=None, supports_fc=False,
                   valves=None, server_tools_config=None, pre_events=None):
        orchestrator, pipe = orchestrator_and_pipe
        _prepare_pipe(pipe)
        captured: list[dict] = []
        monkeypatch.setattr(Pipe, "send_openrouter_streaming_request",
                            _capture_stream(captured, fail_first_with=fail_first_with,
                                            pre_events=pre_events))
        if supports_fc:
            from open_webui_openrouter_pipe.models.registry import ModelFamily
            monkeypatch.setattr(ModelFamily, "supports",
                                classmethod(lambda cls, cap, m: cap == "function_calling"))
        # A usable key by default: the member leg reads `API_KEY` through
        # `Pipe._resolve_openrouter_api_key`, which refuses an unset one, so a keyless
        # valve refuses the call before it reaches the transport these arms stub. Applied
        # to a caller-supplied valve too, which is what keeps every arm of this class on
        # the same footing whatever it built its own `Valves(...)` from.
        valves = valves if valves is not None else Valves()
        if not str(valves.API_KEY or "").strip():
            object.__setattr__(valves, "API_KEY", EncryptedStr("sk-test-key"))
        inv = _invocation(orchestrator, pipe, valves,
                          enforced=enforced, catalog=catalog)
        if registry is not None:
            inv.tools = registry
        if server_tools_config is None:
            server_tools_config = (
                {"web_search": {"max_results": 5, "search_context_size": "medium"},
                 "web_fetch": {"engine": "auto"}},
                [],
            )
        result = await run_fusion_member(
            pipe, inv, model=model,
            messages=inv.messages, system_prompt="PANEL PROMPT",
            max_tool_calls=8, live_queue=None,
            server_tools_config=server_tools_config,
        )
        return result, captured

    @pytest.mark.asyncio
    async def test_member_payload_carries_web_server_tools(
        self, orchestrator_and_pipe, monkeypatch
    ):
        result, captured = await self._run(orchestrator_and_pipe, monkeypatch)
        assert result.failed is False
        assert captured, "no outbound request captured"
        tools = captured[0].get("tools") or []
        tool_types = [t.get("type") for t in tools]
        assert "openrouter:web_search" in tool_types
        assert "openrouter:web_fetch" in tool_types
        ws = next(t for t in tools if t.get("type") == "openrouter:web_search")
        assert ws.get("parameters", {}).get("max_results") == 5

    @pytest.mark.asyncio
    async def test_no_web_tools_when_filter_inactive(
        self, orchestrator_and_pipe, monkeypatch
    ):
        result, captured = await self._run(
            orchestrator_and_pipe, monkeypatch, server_tools_config=({}, []),
        )
        assert result.failed is False
        tool_types = [t.get("type") for t in (captured[0].get("tools") or [])]
        assert "openrouter:web_search" not in tool_types

    @pytest.mark.asyncio
    async def test_function_tool_specs_reach_member_payload(
        self, orchestrator_and_pipe, monkeypatch
    ):
        async def mytool(**kwargs):
            return "ok"

        registry = {"mytool": {"type": "function", "callable": mytool,
                               "spec": {"name": "mytool", "parameters": {"type": "object", "properties": {}}}}}
        result, captured = await self._run(
            orchestrator_and_pipe, monkeypatch,
            registry=registry, supports_fc=True,
        )
        assert result.failed is False
        names = [t.get("name") for t in (captured[0].get("tools") or [])]
        assert "mytool" in names

    @pytest.mark.asyncio
    async def test_reasoning_effort_ladder_heals_member(
        self, orchestrator_and_pipe, monkeypatch
    ):
        message = "Invalid reasoning.effort value 'xhigh'. Supported values are: 'low', 'medium', 'high'."
        error = OpenRouterAPIError(
            status=400,
            reason="Bad Request",
            upstream_message=message,
            provider_raw={"error": {"param": "reasoning.effort", "code": "unsupported_value",
                                    "type": "invalid_request_error", "message": message}},
        )
        from open_webui_openrouter_pipe.models.registry import ModelFamily

        monkeypatch.setattr(ModelFamily, "supported_parameters",
                            classmethod(lambda cls, m: frozenset({"reasoning"})))
        valves = Valves(REASONING_EFFORT="xhigh")
        result, captured = await self._run(
            orchestrator_and_pipe, monkeypatch,
            model="~google/gemini-flash-latest", fail_first_with=error, valves=valves,
        )
        assert captured[0].get("reasoning", {}).get("effort") == "xhigh"
        assert captured[-1].get("reasoning", {}).get("effort") != "xhigh"
        assert len(captured) >= 2
        assert result.failed is False
        assert result.content == "member answer"

    @pytest.mark.asyncio
    async def test_restriction_rejects_without_bypass(
        self, orchestrator_and_pipe, monkeypatch
    ):
        """The refusal reads as a sentence, not as the rendered card behind it.

        This arm has no provider failure to report: the member never got out, so what
        `process_request` returned is an error card -- markdown heading, bold emphasis,
        and whatever the template was given. A reason built from that string reaches the
        panel item, the judge and the synthesiser, so the reason is the pipe's own
        sentence and the card is named in the log instead.
        """
        result, captured = await self._run(
            orchestrator_and_pipe, monkeypatch,
            enforced={"other/model"}, catalog={"other/model"},
        )
        assert result.failed is True
        assert captured == []
        reason = result.fail_reason or ""
        assert reason, "a refused member is reported as failed with no reason at all"
        assert "###" not in reason, f"the reason is still a rendered card: {reason!r}"
        assert "**" not in reason, f"the reason is still a rendered card: {reason!r}"
        assert reason == reason.strip() and "\n" not in reason, repr(reason)

    @pytest.mark.asyncio
    async def test_request_id_restored_and_snapshots_suppressed(
        self, orchestrator_and_pipe, monkeypatch
    ):
        import open_webui_openrouter_pipe.streaming.streaming_core as sc_mod
        from open_webui_openrouter_pipe.core.logging_system import SessionLogger

        snapshots: list[Any] = []

        async def spy(*a, **k):
            snapshots.append((a, k))

        monkeypatch.setattr(sc_mod, "maybe_dump_costs_snapshot", spy)
        valves = Valves(COSTS_REDIS_DUMP=True)
        SessionLogger.request_id.set("outer-req-1")
        result, _captured = await self._run(orchestrator_and_pipe, monkeypatch, valves=valves)
        assert result.failed is False
        assert SessionLogger.request_id.get() == "outer-req-1"
        for args, kwargs in snapshots:
            valves_arg = kwargs.get("valves") or next(
                (a for a in args if hasattr(a, "COSTS_REDIS_DUMP")), None)
            assert valves_arg is not None and valves_arg.COSTS_REDIS_DUMP is False


class TestMemberFailureReasons:
    @pytest.mark.asyncio
    async def test_member_failure_reason_sanitized_and_logged(self, orchestrator_and_pipe, caplog):
        import logging as _logging

        _orchestrator, pipe = orchestrator_and_pipe

        class _Orch:
            async def process_request(self, body, *args, **kwargs):
                raise TypeError("cannot pickle '_asyncio.Future' object")

        inv = _invocation(_Orch(), pipe, Valves())
        with caplog.at_level(_logging.WARNING):
            result = await run_fusion_member(
                pipe, inv, model="m/x", messages=[{"role": "user", "content": "q"}],
                system_prompt="P", max_tool_calls=4, live_queue=None,
                server_tools_config=None,
            )
        assert result.failed is True
        reason = result.fail_reason or ""
        assert "TypeError" not in reason
        assert "pickle" not in reason
        assert "interrupted" not in reason
        assert reason == "the model response could not be processed"
        assert any("fusion member" in record.message for record in caplog.records)

    @pytest.mark.asyncio
    async def test_empty_answer_maps_to_no_answer_reason(self, orchestrator_and_pipe):
        _orchestrator, pipe = orchestrator_and_pipe

        class _Orch:
            async def process_request(self, body, *args, **kwargs):
                kwargs["outcome_sink"]["error_occurred"] = False
                return ""

        inv = _invocation(_Orch(), pipe, Valves())
        result = await run_fusion_member(
            pipe, inv, model="m/x", messages=[{"role": "user", "content": "q"}],
            system_prompt="P", max_tool_calls=4, live_queue=None,
            server_tools_config=None,
        )
        assert result.failed is True
        assert result.fail_reason == "the model returned no answer"

    @pytest.mark.asyncio
    async def test_api_error_maps_to_call_failed(self, orchestrator_and_pipe):
        _orchestrator, pipe = orchestrator_and_pipe

        class _Orch:
            async def process_request(self, body, *args, **kwargs):
                raise OpenRouterAPIError(status=502, reason="upstream said no")

        inv = _invocation(_Orch(), pipe, Valves())
        result = await run_fusion_member(
            pipe, inv, model="m/x", messages=[{"role": "user", "content": "q"}],
            system_prompt="P", max_tool_calls=4, live_queue=None,
            server_tools_config=None,
        )
        assert result.failed is True
        assert result.fail_reason == "the model call failed"
        assert "upstream said no" not in (result.fail_reason or "")

    @pytest.mark.asyncio
    async def test_generic_exception_maps_to_before_completing(self, orchestrator_and_pipe):
        _orchestrator, pipe = orchestrator_and_pipe

        class _Orch:
            async def process_request(self, body, *args, **kwargs):
                raise RuntimeError("socket exploded at 10.0.0.7")

        inv = _invocation(_Orch(), pipe, Valves())
        result = await run_fusion_member(
            pipe, inv, model="m/x", messages=[{"role": "user", "content": "q"}],
            system_prompt="P", max_tool_calls=4, live_queue=None,
            server_tools_config=None,
        )
        assert result.failed is True
        assert result.fail_reason == "the model call failed before completing"
        assert "socket" not in (result.fail_reason or "")


class TestMemberFileCapture:
    def _outer_ctx(self):
        import asyncio as _asyncio
        from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

        return _ToolExecutionContext(
            queue=_asyncio.Queue(maxsize=10),
            per_request_semaphore=_asyncio.Semaphore(2),
            global_semaphore=None,
            timeout=5.0,
            batch_timeout=5.0,
            idle_timeout=None,
            user_id="u1",
            event_emitter=None,
        )

    @pytest.mark.asyncio
    async def test_mcp_files_render_into_member_content(self, orchestrator_and_pipe):
        _orchestrator, pipe = orchestrator_and_pipe

        class _Orch:
            async def process_request(self, body, *args, **kwargs):
                ctx = pipe._TOOL_CONTEXT.get()
                await ctx.event_emitter({"type": "files", "data": {"files": [
                    {"type": "image", "url": "http://x/img.png"},
                    {"type": "file", "url": "http://x/doc.pdf"},
                ]}})
                await ctx.event_emitter({"type": "status", "data": {"description": "ignored-status"}})
                await ctx.event_emitter({"type": "message", "data": {"files": [
                    {"type": "image", "url": "http://x/leak.png"},
                ]}})
                kwargs["outcome_sink"]["error_occurred"] = False
                return "answer text"

        token = pipe._TOOL_CONTEXT.set(self._outer_ctx())
        try:
            inv = _invocation(_Orch(), pipe, Valves())
            result = await run_fusion_member(
                pipe, inv, model="m/x", messages=[{"role": "user", "content": "q"}],
                system_prompt="P", max_tool_calls=4, live_queue=None,
                server_tools_config=None,
            )
        finally:
            pipe._TOOL_CONTEXT.reset(token)
        assert result.failed is False
        assert "answer text" in result.content
        assert "![tool image](http://x/img.png)" in result.content
        assert "[tool file](http://x/doc.pdf)" in result.content
        assert "ignored-status" not in result.content

    @pytest.mark.asyncio
    async def test_files_only_member_not_marked_empty(self, orchestrator_and_pipe):
        _orchestrator, pipe = orchestrator_and_pipe

        class _Orch:
            async def process_request(self, body, *args, **kwargs):
                ctx = pipe._TOOL_CONTEXT.get()
                await ctx.event_emitter({"type": "files", "data": {"files": [
                    {"type": "image", "url": "http://x/only.png"},
                ]}})
                kwargs["outcome_sink"]["error_occurred"] = False
                return ""

        token = pipe._TOOL_CONTEXT.set(self._outer_ctx())
        try:
            inv = _invocation(_Orch(), pipe, Valves())
            result = await run_fusion_member(
                pipe, inv, model="m/x", messages=[{"role": "user", "content": "q"}],
                system_prompt="P", max_tool_calls=4, live_queue=None,
                server_tools_config=None,
            )
        finally:
            pipe._TOOL_CONTEXT.reset(token)
        assert result.failed is False
        assert "![tool image](http://x/only.png)" in result.content


class TestInnerMessageCopies:
    @pytest.mark.asyncio
    async def test_member_body_shares_content_objects(self, orchestrator_and_pipe):
        _orchestrator, pipe = orchestrator_and_pipe
        captured: list[dict] = []

        class _Orch:
            async def process_request(self, body, *args, **kwargs):
                captured.append(body)
                kwargs["outcome_sink"]["error_occurred"] = False
                return "answer"

        content_blocks = [{"type": "text", "text": "hello"}]
        messages = [{"role": "user", "content": content_blocks}]
        inv = _invocation(_Orch(), pipe, Valves(), messages=messages)
        result = await run_fusion_member(
            pipe, inv, model="openai/gpt-5", messages=messages,
            system_prompt="P", max_tool_calls=4, live_queue=None,
            server_tools_config=None,
        )
        assert result.failed is False
        body_messages = captured[0]["messages"]
        assert body_messages[0]["role"] == "system"
        assert body_messages[1] is not messages[0]
        assert body_messages[1]["content"] is content_blocks

    @pytest.mark.asyncio
    async def test_synthesis_messages_share_content_objects(self, monkeypatch, pipe_instance_async):
        import open_webui_openrouter_pipe.requests.fusion_engine as fe

        seen: list[Any] = []

        async def fake(pipe, invocation, **kw):
            seen.append(kw.get("messages"))
            model = kw["model"]
            if model == "j/x":
                return FusionMemberResult(
                    model=model, content=json.dumps(VALID_ANALYSIS), usage=None,
                    failed=False, fail_reason=None,
                )
            return FusionMemberResult(
                model=model, content="draft", usage=None, failed=False, fail_reason=None,
            )

        monkeypatch.setattr(fe, "run_fusion_member", fake)
        from open_webui_openrouter_pipe.filters.filter_manager import FilterManager
        monkeypatch.setattr(FilterManager, "collect_installed_web_tools_config",
                            AsyncMock(return_value=None))
        content_blocks = [{"type": "text", "text": "Q?"}]
        inv = FusionInnerInvocation(
            orchestrator=Mock(), messages=[{"role": "user", "content": content_blocks}],
            outer_model_id="openrouter/fusion", user={"id": "u"}, request=None,
            event_call=None, metadata={}, tools={}, valves=pipe_instance_async.valves,
            session=object(), pipe_identifier="p", user_id="u",
        )
        plan = FusionRunPlan(("m/a",), "j/x", "j/x", 8)
        async for _ev in fe.run_internal_fusion(pipe_instance_async, invocation=inv, plan=plan):
            pass
        synth_messages = seen[-1]
        assert synth_messages is not None
        assert synth_messages[0]["role"] == "system"
        assert synth_messages[1] is not inv.messages[0]
        assert synth_messages[1]["content"] is content_blocks
        assert synth_messages[-1]["role"] == "user"


class TestRunInternalFusion:
    def _fake_member(self, behaviors):
        calls = []

        async def fake(pipe, invocation, **kw):
            model = kw["model"]
            calls.append(kw)
            queue = kw.get("live_queue")
            spec = behaviors.get(model) or behaviors.get("*") or {}
            for kind, text in spec.get("live", []):
                if queue is not None:
                    await queue.put((kind, model, text))
            return FusionMemberResult(
                model=model, content=spec.get("content", ""), usage=spec.get("usage"),
                failed=spec.get("failed", False), fail_reason=spec.get("reason"),
            )

        return fake, calls

    async def _collect(self, pipe, monkeypatch, behaviors, panel=("m/a", "m/b")):
        import open_webui_openrouter_pipe.requests.fusion_engine as fe

        fake, calls = self._fake_member(behaviors)
        monkeypatch.setattr(fe, "run_fusion_member", fake)
        from open_webui_openrouter_pipe.filters.filter_manager import FilterManager
        monkeypatch.setattr(FilterManager, "collect_installed_web_tools_config",
                            AsyncMock(return_value=None))
        plan = FusionRunPlan(tuple(panel), "j/x", "j/x", 8)
        inv = FusionInnerInvocation(
            orchestrator=Mock(), messages=[{"role": "user", "content": "Q?"}],
            outer_model_id="openrouter/fusion", user={"id": "u"}, request=None,
            event_call=None, metadata={}, tools={}, valves=pipe.valves,
            session=object(), pipe_identifier="p", user_id="u",
        )
        events = []
        async for ev in fe.run_internal_fusion(pipe, invocation=inv, plan=plan):
            events.append(ev)
        return events, calls

    @staticmethod
    def _types(events):
        return [e["type"] for e in events]

    @pytest.mark.asyncio
    async def test_happy_path_sequence_and_usage(self, monkeypatch, pipe_instance_async):
        behaviors = {
            "m/a": {"live": [("delta", "hi a")], "content": "answer A", "usage": {"cost": 0.1}},
            "m/b": {"live": [("reasoning", "think b"), ("delta", "hi b")],
                    "content": "answer B", "usage": {"cost": 0.2}},
            "j/x": {"content": json.dumps(VALID_ANALYSIS), "usage": {"cost": 0.3}},
        }
        events, calls = await self._collect(pipe_instance_async, monkeypatch, behaviors)
        types = self._types(events)
        assert types[0] == "response.created"
        assert types.count("response.fusion_call.panel.added") == 2
        assert types.count("response.fusion_call.panel.completed") == 2
        assert "response.fusion_call.panel.delta" in types
        assert "response.fusion_call.panel.reasoning.delta" in types
        analysis_done = [e for e in events if e["type"] == "response.fusion_call.analysis.completed"]
        assert analysis_done and analysis_done[0]["analysis"] == VALID_ANALYSIS
        assert types[-1] == "response.completed"
        usage = events[-1]["response"]["usage"]
        assert round(usage.get("cost", 0), 6) == round(0.1 + 0.2 + 0.3 + 0.3, 6)
        judge_calls = [c for c in calls if c.get("temperature") == 0.0]
        assert judge_calls and judge_calls[0]["response_format"]["type"] == "json_schema"
        synth_calls = [c for c in calls if "BACKGROUND MATERIAL" in str(c.get("messages"))]
        assert synth_calls

    @pytest.mark.asyncio
    async def test_fusion_usage_counts_the_synthesis_call(self, monkeypatch, pipe_instance_async):
        member_usage = {"prompt_tokens": 4000, "completion_tokens": 100, "total_tokens": 4100, "cost": 1}
        judge_usage = {"prompt_tokens": 9000, "completion_tokens": 200, "total_tokens": 9200, "cost": 1}
        synth_usage = {"prompt_tokens": 12000, "completion_tokens": 400, "total_tokens": 12400, "cost": 2}

        async def fake(pipe, invocation, **kw):
            model = kw["model"]
            if model in ("m/a", "m/b"):
                return FusionMemberResult(
                    model=model, content="draft", usage=dict(member_usage),
                    failed=False, fail_reason=None,
                )
            if kw.get("temperature") == 0.0:
                return FusionMemberResult(
                    model=model, content=json.dumps(VALID_ANALYSIS),
                    usage=dict(judge_usage), failed=False, fail_reason=None,
                )
            return FusionMemberResult(
                model=model, content="The answer.", usage=dict(synth_usage),
                failed=False, fail_reason=None,
            )

        import open_webui_openrouter_pipe.requests.fusion_engine as fe

        monkeypatch.setattr(fe, "run_fusion_member", fake)
        from open_webui_openrouter_pipe.filters.filter_manager import FilterManager
        monkeypatch.setattr(FilterManager, "collect_installed_web_tools_config",
                            AsyncMock(return_value=None))
        plan = FusionRunPlan(("m/a", "m/b"), "j/x", "j/x", 8)
        inv = FusionInnerInvocation(
            orchestrator=Mock(), messages=[{"role": "user", "content": "Q?"}],
            outer_model_id="openrouter/fusion", user={"id": "u"}, request=None,
            event_call=None, metadata={}, tools={}, valves=pipe_instance_async.valves,
            session=object(), pipe_identifier="p", user_id="u",
        )
        events = []
        async for ev in fe.run_internal_fusion(pipe_instance_async, invocation=inv, plan=plan):
            events.append(ev)
        completed = [e for e in events if e["type"] == "response.completed"]
        usage = completed[-1]["response"]["usage"]
        assert usage["prompt_tokens"] == 12000
        assert usage["completion_tokens"] == 400
        assert usage["total_tokens"] == 29800
        assert usage["cost"] == 5

    @staticmethod
    def _prompt_text(call):
        """The prompt a member was actually sent, read out of the content parts.

        `str(call["messages"])` would repr-escape the newlines, and every offset in the
        strings below is computed against the real ones -- a test written against the repr
        passes on a correctly built prompt and fails on a broken one, backwards.

        The judge's blocks are in its single user turn and the synthesis drafts are in the
        material block, which leads the body as a second `system` message, so the text is
        joined across the whole message list rather than read off its last entry: a helper
        pinned to the last message silently stopped finding the drafts when the material
        moved to the front.
        """
        parts: list[str] = []
        for message in call["messages"]:
            content = message.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.extend(
                    part["text"] for part in content if isinstance(part, dict) and "text" in part
                )
        return "\n".join(parts)

    @staticmethod
    def _blocks(prompt, label, *, before_analysis=False):
        """`(model id, body)` for every `label`-delimited block, in the order they appear."""
        if before_analysis:
            prompt = prompt.split("\n\n## ANALYSIS\n\n", 1)[0]
        chunks = prompt.split(label)[1:]
        return [
            (chunk.split("\n", 1)[0].strip(), chunk.split("\n", 1)[1].strip())
            for chunk in chunks
        ]

    @pytest.mark.asyncio
    async def test_all_members_fail_skips_judge(self, monkeypatch, pipe_instance_async):
        events, calls = await self._collect(pipe_instance_async, monkeypatch,
                                            {"*": {"failed": True, "reason": "dead"}})
        types = self._types(events)
        assert "response.fusion_call.analysis.in_progress" not in types
        text_done = [e for e in events if e["type"] == "response.output_text.done"]
        assert text_done and "failed" in text_done[-1]["text"]
        assert types[-1] == "response.completed"
        assert len(calls) == 2

    @pytest.mark.asyncio
    async def test_judge_failure_omits_analysis_but_synthesizes(self, monkeypatch, pipe_instance_async):
        behaviors = {
            "m/a": {"content": "answer A", "usage": {"cost": 0.1}},
            "m/b": {"content": "answer B", "usage": {"cost": 0.1}},
            "j/x": {"content": "NOT JSON", "usage": {"cost": 0.2}},
        }
        events, calls = await self._collect(pipe_instance_async, monkeypatch, behaviors)
        types = self._types(events)
        assert "response.fusion_call.analysis.in_progress" in types
        assert "response.fusion_call.analysis.completed" not in types
        assert len([c for c in calls if c.get("temperature") == 0.0]) == 2
        assert types[-1] == "response.completed"
        usage = events[-1]["response"]["usage"]
        assert round(usage.get("cost", 0), 6) == round(0.1 + 0.1 + 0.2 + 0.2 + 0.2, 6)

    @pytest.mark.asyncio
    async def test_duplicate_plan_members_no_hang(self, monkeypatch, pipe_instance_async):
        behaviors = {"m/a": {"content": "answer"}, "j/x": {"content": json.dumps(VALID_ANALYSIS)}}
        events, _calls = await asyncio.wait_for(
            self._collect(pipe_instance_async, monkeypatch, behaviors, panel=("m/a", "m/a")),
            timeout=10,
        )
        assert events[-1]["type"] == "response.completed"

    @pytest.mark.asyncio
    async def test_no_function_call_or_native_reasoning_leaks(self, monkeypatch, pipe_instance_async):
        behaviors = {"m/a": {"content": "c"}, "j/x": {"content": json.dumps(VALID_ANALYSIS)}}
        events, _calls = await self._collect(pipe_instance_async, monkeypatch, behaviors, panel=("m/a",))
        for ev in events:
            etype = ev.get("type", "")
            assert "function_call" not in etype
            assert not etype.startswith("response.reasoning")
            item = ev.get("item")
            if isinstance(item, dict):
                assert item.get("type") != "function_call"


class TestInstalledWebToolsConfig:
    def _fake_functions(self, monkeypatch, *, content, is_active=True,
                        stored_valves=None, stored_user=None):
        import types

        import open_webui.models.functions as fx

        row = types.SimpleNamespace(is_active=is_active, content=content)

        monkeypatch.setattr(fx.Functions, "get_function_by_id",
                            AsyncMock(return_value=row), raising=False)
        monkeypatch.setattr(fx.Functions, "get_function_valves_by_id",
                            AsyncMock(return_value=stored_valves or {}), raising=False)
        monkeypatch.setattr(fx.Functions, "get_user_valves_by_id_and_user_id",
                            AsyncMock(return_value=stored_user or {}), raising=False)

    def _rendered_source(self, pipe):
        return pipe._ensure_filter_manager().render_openrouter_web_tools_filter_source()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stored_by", ["this release", "a release with a plain def inlet"])
    async def test_installed_filter_config_extracted(self, stored_by, monkeypatch, pipe_instance_async):
        pipe = pipe_instance_async
        source = self._rendered_source(pipe)
        if stored_by != "this release":
            source = source.replace("    async def inlet(", "    def inlet(")
        self._fake_functions(monkeypatch, content=source,
                             stored_valves={"WEB_SEARCH_MAX_RESULTS": 7})
        cfg = await pipe._ensure_filter_manager().collect_installed_web_tools_config("u1")
        assert cfg is not None
        server_tools, _stop = cfg
        assert server_tools["web_search"]["max_results"] == 7
        assert "web_fetch" not in server_tools

    @pytest.mark.asyncio
    async def test_user_enabled_web_fetch_included(self, monkeypatch, pipe_instance_async):
        pipe = pipe_instance_async
        source = self._rendered_source(pipe)
        self._fake_functions(monkeypatch, content=source,
                             stored_user={"WEB_FETCH": True})
        cfg = await pipe._ensure_filter_manager().collect_installed_web_tools_config("u1")
        assert cfg is not None
        server_tools, _stop = cfg
        assert "web_fetch" in server_tools
        assert server_tools["web_fetch"].get("engine")

    @pytest.mark.asyncio
    async def test_user_toggle_off_respected(self, monkeypatch, pipe_instance_async):
        pipe = pipe_instance_async
        source = self._rendered_source(pipe)
        self._fake_functions(monkeypatch, content=source,
                             stored_user={"WEB_SEARCH": False})
        cfg = await pipe._ensure_filter_manager().collect_installed_web_tools_config("u1")
        assert cfg is not None
        server_tools, _stop = cfg
        assert "web_search" not in server_tools

    @pytest.mark.asyncio
    async def test_inactive_filter_returns_none(self, monkeypatch, pipe_instance_async):
        pipe = pipe_instance_async
        self._fake_functions(monkeypatch, content=self._rendered_source(pipe), is_active=False)
        cfg = await pipe._ensure_filter_manager().collect_installed_web_tools_config("u1")
        assert cfg is None

class TestOwuiSurfaceInheritance:
    def test_metadata_channels_survive_into_inner_calls(self):
        outer = {
            "chat_id": "c1", "message_id": "m1",
            "model": {"id": "openrouter.openrouter/fusion"},
            "files": [{"id": "f1", "type": "file"}],
            "tool_servers": [{"url": "http://srv/openapi.json"}],
            "tool_ids": ["my_toolkit"],
            "features": {"web_search": False},
            "variables": {"x": "1"},
        }
        inner = _inner_metadata(outer)
        assert inner["files"] == [{"id": "f1", "type": "file"}]
        assert inner["tool_servers"] == [{"url": "http://srv/openapi.json"}]
        assert inner["tool_ids"] == ["my_toolkit"]
        assert inner["variables"] == {"x": "1"}
        assert "chat_id" not in inner and "message_id" not in inner and "model" not in inner

    @pytest.mark.asyncio
    async def test_direct_tool_server_registry_engaged_for_members(
        self, orchestrator_and_pipe, monkeypatch
    ):
        orchestrator, pipe = orchestrator_and_pipe
        _prepare_pipe(pipe)
        captured: list[dict] = []
        monkeypatch.setattr(Pipe, "send_openrouter_streaming_request", _capture_stream(captured))
        registry_calls: list[Any] = []
        executor = pipe._ensure_tool_executor()

        def spy_registry(*a, **k):
            registry_calls.append((a, k))
            return {}

        executor._build_direct_tool_server_registry = spy_registry
        inv = _invocation(orchestrator, pipe, Valves())
        inv.metadata = {"chat_id": "c1", "tool_servers": [{"url": "http://srv"}]}
        result = await run_fusion_member(
            pipe, inv, model="a/b", messages=inv.messages, system_prompt="SP",
            max_tool_calls=8, live_queue=None,
            server_tools_config=({}, []),
        )
        assert result.failed is False
        assert registry_calls, "direct tool-server registry was not engaged for the inner call"


class TestInterruptionNoticeSuppression:
    @pytest.mark.asyncio
    async def test_inner_cut_stream_keeps_partial_without_notice(
        self, orchestrator_and_pipe, monkeypatch
    ):
        orchestrator, pipe = orchestrator_and_pipe
        _prepare_pipe(pipe)
        cut_stream = [
            {"type": "response.created", "response": {"model": "a/b"}},
            {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message"}},
            {"type": "response.output_text.delta", "output_index": 0, "delta": "partial answer"},
        ]
        captured: list[dict] = []
        monkeypatch.setattr(Pipe, "send_openrouter_streaming_request",
                            _capture_stream(captured, events=cut_stream))
        inv = _invocation(orchestrator, pipe, Valves())
        result = await run_fusion_member(
            pipe, inv, model="a/b", messages=inv.messages, system_prompt="SP",
            max_tool_calls=8, live_queue=None,
            server_tools_config=({}, []),
        )
        assert result.failed is False
        assert result.content == "partial answer"
        assert "interrupted" not in result.content.lower()


class TestStageLiveFeedbackEvents:
    def _fake_staged(self, behaviors):
        calls = []

        async def fake(pipe, invocation, **kw):
            calls.append(kw)
            model = kw["model"]
            if kw.get("temperature") == 0.0:
                spec = behaviors.get("judge") or {}
            elif "BACKGROUND MATERIAL" in str(kw.get("messages")):
                spec = behaviors.get("synth") or {}
            else:
                spec = behaviors.get(model) or {}
            queue = kw.get("live_queue")
            for kind, text in spec.get("live", []):
                if queue is not None:
                    await queue.put((kind, model, text))
            return FusionMemberResult(
                model=model, content=spec.get("content", ""), usage=spec.get("usage"),
                failed=spec.get("failed", False), fail_reason=spec.get("reason"),
            )

        return fake, calls

    async def _collect(self, pipe, monkeypatch, behaviors, panel=("m/a",)):
        import open_webui_openrouter_pipe.requests.fusion_engine as fe
        from open_webui_openrouter_pipe.filters.filter_manager import FilterManager

        fake, calls = self._fake_staged(behaviors)
        monkeypatch.setattr(fe, "run_fusion_member", fake)
        monkeypatch.setattr(FilterManager, "collect_installed_web_tools_config",
                            AsyncMock(return_value=None))
        plan = FusionRunPlan(tuple(panel), "j/x", "j/x", 8)
        inv = FusionInnerInvocation(
            orchestrator=Mock(), messages=[{"role": "user", "content": "Q?"}],
            outer_model_id="openrouter/fusion", user={"id": "u"}, request=None,
            event_call=None, metadata={}, tools={}, valves=pipe.valves,
            session=object(), pipe_identifier="p", user_id="u",
        )
        events = []
        async for ev in fe.run_internal_fusion(pipe, invocation=inv, plan=plan):
            events.append(ev)
        return events, calls

    @pytest.mark.asyncio
    async def test_judge_reasoning_streams_and_content_deltas_dropped(
        self, monkeypatch, pipe_instance_async
    ):
        behaviors = {
            "m/a": {"content": "answer A"},
            "judge": {"live": [("reasoning", "weighing the drafts"), ("delta", "{\"cons")],
                      "content": json.dumps(VALID_ANALYSIS)},
            "synth": {"content": "final answer"},
        }
        events, _calls = await self._collect(pipe_instance_async, monkeypatch, behaviors)
        types = [e["type"] for e in events]
        jr = [e for e in events if e["type"] == "response.fusion_call.analysis.reasoning.delta"]
        assert jr and jr[0]["delta"] == "weighing the drafts"
        assert jr[0]["model"] == "j/x"
        assert jr[0]["output_index"] == 0
        assert types.index("response.fusion_call.analysis.reasoning.delta") < types.index(
            "response.fusion_call.analysis.completed")
        panel_deltas = [e for e in events if e["type"] == "response.fusion_call.panel.delta"]
        assert all("cons" not in (e.get("delta") or "") for e in panel_deltas)

    @pytest.mark.asyncio
    async def test_synthesis_in_progress_and_reasoning_stream(
        self, monkeypatch, pipe_instance_async
    ):
        behaviors = {
            "m/a": {"content": "answer A"},
            "judge": {"content": json.dumps(VALID_ANALYSIS)},
            "synth": {"live": [("reasoning", "composing"), ("delta", "final ")],
                      "content": "final answer"},
        }
        events, _calls = await self._collect(pipe_instance_async, monkeypatch, behaviors)
        types = [e["type"] for e in events]
        assert "response.fusion_call.synthesis.in_progress" in types
        sip = next(e for e in events if e["type"] == "response.fusion_call.synthesis.in_progress")
        assert sip["model"] == "j/x"
        assert types.index("response.fusion_call.synthesis.in_progress") > types.index(
            "response.output_item.done")
        assert types.index("response.fusion_call.synthesis.in_progress") < types.index(
            "response.output_text.done")
        sr = [e for e in events if e["type"] == "response.fusion_call.synthesis.reasoning.delta"]
        assert sr and sr[0]["delta"] == "composing" and sr[0]["model"] == "j/x"
        deltas = [e for e in events if e["type"] == "response.output_text.delta"]
        assert deltas and deltas[0]["output_index"] == 1

    @pytest.mark.asyncio
    async def test_all_fail_emits_no_synthesis_stage_events(
        self, monkeypatch, pipe_instance_async
    ):
        behaviors = {"m/a": {"failed": True, "reason": "dead"}}
        events, _calls = await self._collect(pipe_instance_async, monkeypatch, behaviors)
        types = [e["type"] for e in events]
        assert "response.fusion_call.synthesis.in_progress" not in types
        assert "response.fusion_call.synthesis.reasoning.delta" not in types
        assert types[-1] == "response.completed"


class TestMemberFileCaptureRobustness:
    @pytest.mark.asyncio
    async def test_malformed_files_events_do_not_crash_or_capture(self, orchestrator_and_pipe):
        import asyncio as _asyncio
        from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

        _orchestrator, pipe = orchestrator_and_pipe

        inner_contexts: list = []

        class _Orch:
            async def process_request(self, body, *args, **kwargs):
                ctx = pipe._TOOL_CONTEXT.get()
                inner_contexts.append(ctx)
                await ctx.event_emitter({"type": "files"})
                await ctx.event_emitter({"type": "files", "data": "x"})
                await ctx.event_emitter({"type": "files", "data": {"files": "x"}})
                await ctx.event_emitter({"type": "files", "data": {"files": [
                    {"type": "image", "url": "http://x/ok.png"},
                    "not-a-dict",
                    {"type": "image"},
                ]}})
                kwargs["outcome_sink"]["error_occurred"] = False
                return "body"

        outer_ctx = _ToolExecutionContext(
            queue=_asyncio.Queue(maxsize=10),
            per_request_semaphore=_asyncio.Semaphore(2),
            global_semaphore=None,
            timeout=5.0,
            batch_timeout=5.0,
            idle_timeout=None,
            user_id="u1",
            event_emitter=None,
            sync_tools_on_threads=False,
        )
        token = pipe._TOOL_CONTEXT.set(outer_ctx)
        try:
            inv = _invocation(_Orch(), pipe, Valves())
            result = await run_fusion_member(
                pipe, inv, model="m/x", messages=[{"role": "user", "content": "q"}],
                system_prompt="P", max_tool_calls=4, live_queue=None,
                server_tools_config=None,
            )
        finally:
            pipe._TOOL_CONTEXT.reset(token)
        assert result.failed is False
        assert "![tool image](http://x/ok.png)" in result.content
        assert result.content.count("](") == 1
        assert inner_contexts[0].sync_tools_on_threads is False

    @pytest.mark.asyncio
    async def test_data_urls_excluded_from_member_content(self, orchestrator_and_pipe):
        import asyncio as _asyncio
        from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

        _orchestrator, pipe = orchestrator_and_pipe

        class _Orch:
            async def process_request(self, body, *args, **kwargs):
                ctx = pipe._TOOL_CONTEXT.get()
                await ctx.event_emitter({"type": "files", "data": {"files": [
                    {"type": "image", "url": "data:image/png;base64," + "A" * 5000},
                    {"type": "image", "url": "/api/v1/files/abc/content"},
                ]}})
                kwargs["outcome_sink"]["error_occurred"] = False
                return "answer"

        outer_ctx = _ToolExecutionContext(
            queue=_asyncio.Queue(maxsize=10),
            per_request_semaphore=_asyncio.Semaphore(2),
            global_semaphore=None,
            timeout=5.0,
            batch_timeout=5.0,
            idle_timeout=None,
            user_id="u1",
            event_emitter=None,
        )
        token = pipe._TOOL_CONTEXT.set(outer_ctx)
        try:
            inv = _invocation(_Orch(), pipe, Valves())
            result = await run_fusion_member(
                pipe, inv, model="m/x", messages=[{"role": "user", "content": "q"}],
                system_prompt="P", max_tool_calls=4, live_queue=None,
                server_tools_config=None,
            )
        finally:
            pipe._TOOL_CONTEXT.reset(token)
        assert result.failed is False
        assert "data:image" not in result.content
        assert "![tool image](/api/v1/files/abc/content)" in result.content


_OPEN_WEBUI_ASK_USER = "Open WebUI's ask_user"
_OPEN_WEBUI_SEARCH_TOOLS = "Open WebUI's search_tools"
_OPEN_WEBUI_CALL_TOOL = "Open WebUI's call_tool dispatcher"


def _is_first_request(request_body: dict) -> bool:
    return not any(
        isinstance(item, dict) and item.get("type") == "function_call_output" for item in request_body.get("input") or []
    )


def _panel_model_that_asks_the_user(captured: list[dict]):
    """A model that first calls whichever tool is offered as Open WebUI's ask_user (or a tool named ask_user when none
    is), then answers."""

    async def fake_stream(self, session, request_body, **_kwargs):
        captured.append(dict(request_body))
        if not _is_first_request(request_body):
            yield {"type": "response.output_text.delta", "delta": "member answer"}
            yield {"type": "response.completed", "response": {"output": [], "usage": {}}}
            return
        tools = request_body.get("tools") or []
        offered = [tool.get("name") for tool in tools if tool.get("description") == _OPEN_WEBUI_ASK_USER]
        if not offered:
            offered = [
                tool.get("name") for tool in tools
                if isinstance(tool.get("name"), str) and "ask_user" in tool.get("name")
            ]
        call = {"type": "function_call", "call_id": f"call-{len(captured)}", "name": offered[0] if offered else "ask_user",
                "arguments": "{}", "status": "completed"}
        yield {"type": "response.output_item.done", "item": call}
        yield {"type": "response.completed", "response": {"output": [call], "usage": {}}}

    return fake_stream


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("renamed", "outer_names_in_metadata"),
    [(False, True), (True, False)],
    ids=["keyed-as-open-webui-keys-it", "merged-back-from-open-webui-metadata"],
)
async def test_no_model_in_a_fusion_turn_is_offered_or_runs_open_webuis_ask_user(
    orchestrator_and_pipe, monkeypatch, renamed, outer_names_in_metadata
):
    # Panel models run at the same time and the browser shows one ask_user dialog at a time, so no model inside a
    # Fusion turn is offered ask_user (the user's decision, 2026-09-15), nor Open WebUI's search_tools and call_tool,
    # whose descriptions describe a manifest and a dispatcher the member is never given (the user's decision,
    # 2026-10-16). Every other tool stays.
    from open_webui_openrouter_pipe import _ToolExecutionContext
    from open_webui_openrouter_pipe.models.registry import ModelFamily
    from open_webui_openrouter_pipe.tools.tool_registry import _build_collision_safe_tool_specs_and_registry

    orchestrator, pipe = orchestrator_and_pipe
    _prepare_pipe(pipe)
    monkeypatch.setattr(ModelFamily, "supports", classmethod(lambda cls, cap, m: cap == "function_calling"))
    captured: list[dict] = []
    monkeypatch.setattr(Pipe, "send_openrouter_streaming_request", _panel_model_that_asks_the_user(captured))

    asked: list[str] = []

    async def ask_user(**_kwargs):
        asked.append("asked")
        await asyncio.sleep(0.05)
        return json.dumps({"status": "answered", "answers": {}})

    async def lookup(**_kwargs):
        return "found"

    async def search_tools(**_kwargs):
        return "[]"

    no_parameters = {"type": "object", "properties": {}}
    open_webui_tools = {
        "ask_user": {"tool_id": "builtin:ask_user", "type": "builtin", "callable": ask_user,
                     "spec": {"name": "ask_user", "description": _OPEN_WEBUI_ASK_USER, "parameters": no_parameters}},
        "lookup": {"tool_id": "local_lookup", "callable": lookup,
                   "spec": {"name": "lookup", "description": "Look it up", "parameters": no_parameters}},
        "search_tools": {"tool_id": "builtin:search_tools", "type": "builtin", "callable": search_tools,
                         "spec": {"name": "search_tools", "description": _OPEN_WEBUI_SEARCH_TOOLS,
                                  "parameters": no_parameters}},
        "call_tool": {"tool_id": "builtin:call_tool", "type": "builtin",
                      "spec": {"name": "call_tool", "description": _OPEN_WEBUI_CALL_TOOL,
                               "parameters": no_parameters}},
    }
    direct = {"ask_user": {"direct": True, "callable": lookup,
                           "spec": {"name": "ask_user", "description": "A tool server's own ask_user",
                                    "parameters": no_parameters}}} if renamed else None
    _, outer_registry, outer_names = _build_collision_safe_tool_specs_and_registry(
        request_tool_specs=None, owui_registry=open_webui_tools, direct_registry=direct, builtin_registry=None,
        extra_tools=None, strictify=False, owui_tool_passthrough=False, logger=None,
    )
    assert ("ask_user" in outer_registry) is not renamed, sorted(outer_registry)

    invocation = _invocation(orchestrator, pipe, Valves())
    invocation.tools = outer_registry
    invocation.metadata = {"chat_id": "outer-chat", "message_id": "outer-msg", "tools": open_webui_tools}
    if outer_names_in_metadata:
        invocation.metadata["_pipe_exposed_to_origin"] = outer_names
    outer_context = _ToolExecutionContext(
        queue=asyncio.Queue(maxsize=50), per_request_semaphore=asyncio.Semaphore(5), global_semaphore=None,
        timeout=30.0, batch_timeout=60.0, idle_timeout=None, user_id="u1", event_emitter=None,
    )
    token = pipe._TOOL_CONTEXT.set(outer_context)
    try:
        results = await asyncio.gather(*(
            run_fusion_member(
                pipe, invocation, model=model, messages=invocation.messages, system_prompt="PANEL PROMPT",
                max_tool_calls=4, live_queue=None, server_tools_config=({}, []),
            )
            for model in ("openai/gpt-5", "openai/gpt-5-mini")
        ))
    finally:
        pipe._TOOL_CONTEXT.reset(token)

    assert [result.failed for result in results] == [False, False]
    assert asked == []
    first_requests = [body for body in captured if _is_first_request(body)]
    assert len(first_requests) == 2
    for body in first_requests:
        offered = [tool.get("description") for tool in body.get("tools") or [] if tool.get("type") == "function"]
        assert _OPEN_WEBUI_ASK_USER not in offered, offered
        assert _OPEN_WEBUI_SEARCH_TOOLS not in offered, offered
        assert _OPEN_WEBUI_CALL_TOOL not in offered, offered
        assert "Look it up" in offered, offered
        assert ("A tool server's own ask_user" in offered) is renamed, offered


_MARKER_ULID = "01ARZ3NDEKTSV4RRFFQ6"


def _outer_tool_context(pipe):
    from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

    return _ToolExecutionContext(
        queue=asyncio.Queue(maxsize=10),
        per_request_semaphore=asyncio.Semaphore(2),
        global_semaphore=None,
        timeout=5.0,
        batch_timeout=5.0,
        idle_timeout=None,
        user_id="u1",
        event_emitter=None,
    )


@pytest.mark.asyncio
async def test_the_tool_search_offer_filter_and_the_member_manifest_and_dispatchers(
    orchestrator_and_pipe, monkeypatch
):
    """Under the Tool Search gate the held-back specs leave the offer but stay runnable, in both modes, and a
    Fusion member's input carries its panel prompt alone with neither dispatcher.

    The member arm runs the real member path: its history holds a manifest-only system message, and the
    strip must remove the item outright -- an emptied message left behind would satisfy a weaker
    manifest-free check but not the equal one.
    """
    from open_webui_openrouter_pipe import _ToolExecutionContext
    from open_webui_openrouter_pipe.tools.tool_registry import (
        CALL_TOOL_TOOL_ID,
        OWUI_OWNS_KEY,
        _build_collision_safe_tool_specs_and_registry,
    )

    async def runs(**_kwargs):
        return "ok"

    no_parameters = {"type": "object", "properties": {}}
    deferred = {"tool_id": "local_big", "callable": runs,
                "spec": {"name": "big_tool", "description": "Big tool.", "parameters": no_parameters}}
    dispatcher = {"tool_id": CALL_TOOL_TOOL_ID, "type": "builtin",
                  "spec": {"name": "call_tool", "description": _OPEN_WEBUI_CALL_TOOL, "parameters": no_parameters}}
    dispatcher_spec = {
        "type": "function",
        "name": "call_tool",
        "description": _OPEN_WEBUI_CALL_TOOL,
        "parameters": no_parameters,
    }
    for passthrough in (False, True):
        tools, exec_registry, exposed_to_origin = _build_collision_safe_tool_specs_and_registry(
            request_tool_specs=[dict(dispatcher_spec)],
            owui_registry={"big_tool": dict(deferred), "call_tool": dict(dispatcher)},
            direct_registry=None,
            builtin_registry=None,
            extra_tools=None,
            strictify=False,
            owui_tool_passthrough=passthrough,
            logger=None,
            deferred_tool_names=frozenset({"big_tool"}),
            register_call_tool_runner=True,
        )
        offered = [tool.get("name") for tool in tools]
        assert "big_tool" not in offered, (passthrough, offered)
        assert "call_tool" in offered, (passthrough, offered)
        assert "big_tool" in exec_registry and "big_tool" in exposed_to_origin, (passthrough, exec_registry)
        if passthrough:
            assert "call_tool" not in exec_registry, exec_registry
        else:
            assert exec_registry["call_tool"].get(OWUI_OWNS_KEY) is not True, exec_registry["call_tool"]
            assert callable(exec_registry["big_tool"]["callable"]), exec_registry["big_tool"]

    orchestrator, pipe = orchestrator_and_pipe
    _prepare_pipe(pipe)
    from open_webui_openrouter_pipe.models.registry import ModelFamily

    monkeypatch.setattr(ModelFamily, "supports", classmethod(lambda cls, cap, m: cap == "function_calling"))
    captured: list[dict] = []

    async def member_stream(self, session, request_body, **_kwargs):
        captured.append(copy.deepcopy(request_body))
        yield {"type": "response.output_text.delta", "delta": "member answer"}
        yield {"type": "response.completed", "response": {"output": [], "usage": {}}}

    monkeypatch.setattr(Pipe, "send_openrouter_streaming_request", member_stream)

    async def lookup(**_kwargs):
        return "found"

    member_tools = {
        "lookup": {"tool_id": "local_lookup", "callable": lookup,
                   "spec": {"name": "lookup", "description": "Look it up", "parameters": no_parameters}},
        "search_tools": {"tool_id": "builtin:search_tools", "type": "builtin", "callable": lookup,
                         "spec": {"name": "search_tools", "description": _OPEN_WEBUI_SEARCH_TOOLS,
                                  "parameters": no_parameters}},
        "call_tool": {"tool_id": "builtin:call_tool", "type": "builtin",
                      "spec": {"name": "call_tool", "description": _OPEN_WEBUI_CALL_TOOL,
                               "parameters": no_parameters}},
    }
    _, outer_registry, _ = _build_collision_safe_tool_specs_and_registry(
        request_tool_specs=None, owui_registry=copy.deepcopy(member_tools), direct_registry=None,
        builtin_registry=None, extra_tools=None, strictify=False, owui_tool_passthrough=False, logger=None,
    )
    invocation = _invocation(
        orchestrator, pipe, Valves(),
        messages=[
            {"role": "system", "content": (
                "<available_tools>\n<tool>\n<name>big_tool</name>\n"
                "<description>Big tool.</description>\n</tool>\n</available_tools>"
            )},
            {"role": "user", "content": "What is OpenRouter?"},
        ],
    )
    invocation.tools = outer_registry
    invocation.metadata = {"chat_id": "outer-chat", "message_id": "outer-msg", "tools": member_tools}
    outer_context = _ToolExecutionContext(
        queue=asyncio.Queue(maxsize=50), per_request_semaphore=asyncio.Semaphore(5), global_semaphore=None,
        timeout=30.0, batch_timeout=60.0, idle_timeout=None, user_id="u1", event_emitter=None,
    )
    token = pipe._TOOL_CONTEXT.set(outer_context)
    try:
        result = await run_fusion_member(
            pipe, invocation, model="openai/gpt-5", messages=invocation.messages,
            system_prompt="PANEL PROMPT", max_tool_calls=4, live_queue=None, server_tools_config=({}, []),
        )
    finally:
        pipe._TOOL_CONTEXT.reset(token)

    assert result.failed is False, result
    assert len(captured) == 1, captured
    body = captured[0]
    system_texts = [
        part.get("text")
        for item in body.get("input") or []
        if isinstance(item, dict) and item.get("role") in {"system", "developer"}
        for part in (item.get("content") or [])
        if isinstance(part, dict) and part.get("type") in {"text", "input_text"}
    ]
    assert system_texts == ["PANEL PROMPT"], system_texts
    offered = [tool.get("description") for tool in body.get("tools") or [] if tool.get("type") == "function"]
    assert "Look it up" in offered, offered
    assert _OPEN_WEBUI_SEARCH_TOOLS not in offered, offered


@pytest.mark.asyncio
async def test_one_fusion_turn_reads_the_chat_row_once_for_the_owner_check(
    orchestrator_and_pipe, monkeypatch
):
    """The outer call resolves the chat owner once; every inner stage carries the verdict.

    The outer call, each panel member, the judge and the synthesis all re-enter the request
    path, and without a carried verdict each one repeated the ownership probe, the whole
    chat-row read and the owner's saved-answer read -- and an owner answer saved mid-turn
    could split one reply across two different privacy decisions.
    """
    import aiohttp
    import open_webui.models.chats as owc
    import open_webui.models.functions as owf
    import open_webui.models.users as owu
    from aioresponses import aioresponses

    from open_webui_openrouter_pipe.filters.filter_manager import FilterManager
    from open_webui_openrouter_pipe.requests import orchestrator as orchestrator_module
    from tests.test_request_orchestrator import _consume_stream, _smart_callback

    _orchestrator, pipe = orchestrator_and_pipe
    reads = {"owner_row": 0}

    async def valve_rows(_id, user_id, db=None):
        return {"REQUEST_ZDR": False}

    monkeypatch.setattr(owf.Functions, "get_user_valves_by_id_and_user_id", staticmethod(valve_rows))

    async def counted_owner(chat_id, whole_chat):
        reads["owner_row"] += 1
        return "owner_1"

    async def not_owner(chat_id, user_id, db=None):
        return False

    class _OwnerUser:
        def model_dump(self):
            return {"id": "owner_1"}

    async def owner_user(user_id, db=None):
        return _OwnerUser()

    monkeypatch.setattr(orchestrator_module, "read_chat_owner_id", counted_owner)
    monkeypatch.setattr(owc.Chats, "is_chat_owner", staticmethod(not_owner), raising=False)
    monkeypatch.setattr(owu.Users, "get_user_by_id", staticmethod(owner_user), raising=False)
    monkeypatch.setattr(
        FilterManager, "collect_installed_web_tools_config", AsyncMock(return_value=None)
    )

    pipe.valves.ENABLE_OPENROUTER_FUSION = True
    pipe.valves.FUSION_BACKEND = "internal"
    pipe.valves.ZDR_ENFORCE = False
    pipe.valves.ALLOW_USER_ZDR_OVERRIDE = True
    pipe.valves.BASE_URL = "https://openrouter.ai/api/v1"

    captured: list[dict] = []

    async def emitter(event):
        return None

    with aioresponses() as http:
        http.post(
            "https://openrouter.ai/api/v1/responses",
            callback=_smart_callback(captured, "Response"),
            repeat=True,
        )
        http.get(
            "https://openrouter.ai/api/v1/models",
            payload={"data": [{"id": "openai/gpt-4o-mini", "name": "GPT-4o Mini"}]},
            repeat=True,
        )
        http.get(
            "https://openrouter.ai/api/v1/endpoints/zdr",
            payload={"data": [{"model_id": "openai/gpt-4o-mini"}]},
            repeat=True,
        )

        async with aiohttp.ClientSession() as session:
            result = await _orchestrator.process_request(
                body={
                    "model": "openrouter/fusion",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
                __user__={"id": "user_123"},
                __request__=None,
                __event_emitter__=emitter,
                __event_call__=None,
                __metadata__={
                    "model": {"id": "openrouter/fusion"},
                    "chat_id": "fusion-owner-check",
                },
                __tools__=None,
                __task__=None,
                __task_body__=None,
                valves=pipe.valves,
                session=session,
                openwebui_model_id="openrouter/fusion",
                pipe_identifier="test-pipe",
                allowlist_norm_ids=set(),
                enforced_norm_ids=set(),
                catalog_norm_ids=set(),
                features={},
            )

            await _consume_stream(result)

    assert reads["owner_row"] == 1, (
        f"the chat row was read {reads['owner_row']} times for the owner check in one "
        "fusion turn: the outer call resolves it once and every inner stage must carry "
        "that verdict instead of looking again."
    )
    assert captured, "no model call happened, so the count proves nothing about the stages"


async def _turn_through_the_orchestrator(orchestrator, pipe, *, body, catalogue, role="user"):
    import aiohttp
    from aioresponses import aioresponses

    from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
    from tests.test_request_orchestrator import _smart_callback

    pipe.valves.BASE_URL = "https://openrouter.ai/api/v1"
    captured: list[dict] = []

    async def emitter(event):
        return None

    with aioresponses() as http:
        http.post(
            "https://openrouter.ai/api/v1/responses",
            callback=_smart_callback(captured, "Response"),
            repeat=True,
        )
        http.get(
            "https://openrouter.ai/api/v1/models",
            payload={"data": [{"id": model, "name": model} for model in catalogue]},
            repeat=True,
        )
        http.get("https://openrouter.ai/api/v1/endpoints/zdr", payload={"data": []}, repeat=True)
        http.get(
            "https://openrouter.ai/api/v1/presets?offset=0&limit=100",
            payload={"data": [], "total_count": 0},
            repeat=True,
        )
        async with aiohttp.ClientSession() as session:
            await OpenRouterModelRegistry.ensure_loaded(
                session,
                base_url=pipe.valves.BASE_URL,
                api_key="sk-test-key",
                cache_seconds=60,
                logger=pipe.logger,
                valves=pipe.valves,
            )
            result = await orchestrator.process_request(
                body=body,
                __user__={"id": "user_123", "role": role},
                __request__=None,
                __event_emitter__=emitter,
                __event_call__=None,
                __metadata__={
                    "model": {"id": "test-pipe.openrouter.fusion"},
                    "chat_id": "chat-1",
                    "message_id": "m-1",
                },
                __tools__=None,
                __task__=None,
                __task_body__=None,
                valves=pipe.valves,
                session=session,
                openwebui_model_id="test-pipe.openrouter.fusion",
                pipe_identifier="test-pipe",
                allowlist_norm_ids=set(),
                enforced_norm_ids=set(),
                catalog_norm_ids=set(),
                features={},
            )
    return captured, result


@pytest.mark.asyncio
async def test_a_fusion_turn_calls_no_model_the_user_cannot_use_and_names_the_ones_it_refused(
    orchestrator_and_pipe, monkeypatch
):
    import open_webui.utils.models as owui_models

    from open_webui_openrouter_pipe.core.fusion_defaults import (
        DEFAULT_FUSION_PRESET,
        FUSION_PRESET_JUDGES,
        FUSION_PRESET_PANELS,
    )
    from open_webui_openrouter_pipe.models.registry import sanitize_model_id

    orchestrator, pipe = orchestrator_and_pipe
    panel = FUSION_PRESET_PANELS[DEFAULT_FUSION_PRESET]
    judge = FUSION_PRESET_JUDGES[DEFAULT_FUSION_PRESET]
    refused_row = f"test-pipe.{sanitize_model_id(judge)}"

    async def refuse_the_judge(user, model, model_info=None, db=None):
        if model["id"] == refused_row:
            raise Exception("Model not found")

    monkeypatch.setattr(owui_models, "check_model_access", refuse_the_judge)

    captured, result = await _turn_through_the_orchestrator(
        orchestrator,
        pipe,
        body={
            "model": "openrouter/fusion",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        },
        catalogue=["openrouter/fusion", *panel],
    )

    assert captured == [], [call.get("model") for call in captured]
    assert isinstance(result, str) and judge in result, result
    assert all(member not in result for member in panel if member != judge), result


@pytest.mark.asyncio
async def test_a_request_whose_advisor_and_subagent_name_models_the_user_cannot_use_is_stopped_before_it_is_sent(
    orchestrator_and_pipe, monkeypatch
):
    import open_webui.utils.models as owui_models

    from open_webui_openrouter_pipe.models.registry import sanitize_model_id

    orchestrator, pipe = orchestrator_and_pipe
    chat_model = "openai/gpt-4o-mini"
    advisor = "~anthropic/claude-opus-latest"
    worker = "~google/gemini-pro-latest"
    refused_rows = {f"test-pipe.{sanitize_model_id(model)}" for model in (advisor, worker)}

    async def refuse_the_named_models(user, model, model_info=None, db=None):
        if model["id"] in refused_rows:
            raise Exception("Model not found")

    monkeypatch.setattr(owui_models, "check_model_access", refuse_the_named_models)

    captured, result = await _turn_through_the_orchestrator(
        orchestrator,
        pipe,
        body={
            "model": chat_model,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "tools": [
                {"type": "openrouter:advisor", "parameters": {"model": advisor}},
                {"type": "openrouter:subagent", "parameters": {"model": worker}},
            ],
        },
        catalogue=[chat_model, advisor, worker],
    )

    assert captured == [], [call.get("tools") for call in captured]
    assert isinstance(result, str) and advisor in result and worker in result, result


@pytest.mark.asyncio
async def test_a_fusion_member_whose_stored_advisor_names_a_model_the_user_cannot_use_is_not_sent(
    orchestrator_and_pipe, monkeypatch
):
    import open_webui.utils.models as owui_models

    from open_webui_openrouter_pipe.filters.filter_manager import FilterManager
    from open_webui_openrouter_pipe.models.registry import sanitize_model_id

    orchestrator, pipe = orchestrator_and_pipe
    member = "openai/gpt-4.1-nano"
    advisor = "~anthropic/claude-opus-latest"
    refused_rows: set[str] = set()

    async def refuse_the_listed_rows(user, model, model_info=None, db=None):
        if model["id"] in refused_rows:
            raise Exception("Model not found")

    monkeypatch.setattr(owui_models, "check_model_access", refuse_the_listed_rows)
    monkeypatch.setattr(
        FilterManager,
        "collect_installed_web_tools_config",
        AsyncMock(return_value=({"advisor": {"model": advisor}}, [])),
    )
    body = {
        "model": "openrouter/fusion",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
        "plugins": [{"id": "fusion", "analysis_models": [member], "model": member}],
    }

    permitted, _ = await _turn_through_the_orchestrator(
        orchestrator, pipe, body=copy.deepcopy(body), catalogue=["openrouter/fusion", member, advisor]
    )
    assert permitted and all(call.get("tools") for call in permitted), permitted

    refused_rows.add(f"test-pipe.{sanitize_model_id(advisor)}")
    pipe.valves.FUSION_MODEL_ACCESS_TEMPLATE = "fusion card: {reason}"
    pipe.valves.ADVISOR_SUBAGENT_MODEL_ACCESS_TEMPLATE = "advisor card: {reason}"
    refused, answer = await _turn_through_the_orchestrator(
        orchestrator, pipe, body=copy.deepcopy(body), catalogue=["openrouter/fusion", member, advisor]
    )
    assert refused == [], [call.get("tools") for call in refused]
    assert isinstance(answer, str) and answer.startswith("advisor card:") and advisor in answer, answer


@pytest.mark.asyncio
async def test_a_turn_with_the_fusion_filter_on_an_ordinary_model_carries_the_fusion_tool_and_is_checked_for_the_panel_it_names(
    orchestrator_and_pipe, monkeypatch
):
    import open_webui.utils.models as owui_models

    from open_webui_openrouter_pipe.core.fusion_defaults import (
        DEFAULT_FUSION_PRESET,
        FUSION_PRESET_PANELS,
    )
    from open_webui_openrouter_pipe.models.registry import sanitize_model_id
    from tests.test_fusion_filter import _inlet

    orchestrator, pipe = orchestrator_and_pipe
    chat_model = "openai/gpt-4o-mini"
    member = "openai/gpt-4.1-nano"
    default_panel = FUSION_PRESET_PANELS[DEFAULT_FUSION_PRESET]
    refused_rows = {f"test-pipe.{sanitize_model_id(model)}" for model in default_panel}

    async def refuse_the_default_panel(user, model, model_info=None, db=None):
        if model["id"] in refused_rows:
            raise Exception("Model not found")

    monkeypatch.setattr(owui_models, "check_model_access", refuse_the_default_panel)

    body = await _inlet(
        {"model": chat_model, "messages": [{"role": "user", "content": "hi"}], "stream": False},
        valves={"FUSION_ANALYSIS_MODELS": member, "FUSION_JUDGE_MODEL": member},
        allow_non_fusion=True,
    )
    captured, _ = await _turn_through_the_orchestrator(
        orchestrator, pipe, body=body, catalogue=[chat_model, member, *default_panel]
    )

    assert len(captured) == 1, captured
    assert {"type": "openrouter:fusion"} in (captured[0].get("tools") or []), captured[0].get("tools")
    assert any(
        p.get("id") == "fusion" and p.get("analysis_models") == [member] for p in captured[0]["plugins"]
    ), captured[0]["plugins"]
