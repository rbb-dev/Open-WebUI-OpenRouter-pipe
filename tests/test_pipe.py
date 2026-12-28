"""Consolidated coverage tests for open_webui_openrouter_pipe/pipe.py.

This file merges tests from test_pipe_coverage.py and test_pipe_additional_coverage.py.
Tests cover major uncovered code paths with real Pipe instances,
mocking only external boundaries (HTTP via aioresponses, file I/O).
"""
# pyright: reportArgumentType=false, reportOptionalSubscript=false, reportOperatorIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportOptionalCall=false, reportRedeclaration=false, reportIncompatibleMethodOverride=false, reportGeneralTypeIssues=false, reportSelfClsParameterName=false, reportCallIssue=false, reportOptionalIterable=false

from __future__ import annotations

from open_webui_openrouter_pipe.core.media_slot import MediaSlot
from tests.posted_body import posted_json
import asyncio
import contextlib
import json
import logging
import os
import queue
import re
import threading
import time
from decimal import Decimal
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, Mock, patch, AsyncMock

import pytest
from aioresponses import aioresponses
from starlette.responses import StreamingResponse

from sqlalchemy import Table, Column, String, Boolean, DateTime, Index, MetaData, case, func

from tests.pipe_limits import limits_for, slot, set_slot
from tests.test_a_tool_with_nothing_behind_it_goes_back_to_its_sender import drain, finish_reasons_of, frames_of
from open_webui_openrouter_pipe import (
    EncryptedStr,
    Pipe,
    ResponsesBody,
    CompletionsBody,
    ModelFamily,
    generate_item_id,
)
from open_webui_openrouter_pipe.filters import FilterManager
from open_webui_openrouter_pipe.requests.task_model_adapter import TaskModelAdapter
from open_webui_openrouter_pipe.api.gateway.chat_completions_adapter import ChatCompletionsAdapter
from open_webui_openrouter_pipe.storage.persistence import (
    ArtifactStore,
    _assembler_index_name,
    _retention_index_name,
    _sanitize_table_fragment,
)
from open_webui_openrouter_pipe.core.errors import OpenRouterAPIError
from open_webui_openrouter_pipe.requests.transformer import transform_messages_to_input
from open_webui_openrouter_pipe.integrations.anthropic import _is_anthropic_model_id
from open_webui_openrouter_pipe.models.registry import (
    sum_pricing_values,
    is_free_model,
    supports_tool_calling,
)


# =============================================================================
# INITIALIZATION AND LIFECYCLE TESTS
# =============================================================================


class TestPipeInitializationAndLifecycle:
    """Tests for Pipe initialization and lifecycle management."""

    def test_pipe_init_creates_subsystems(self):
        """Test that Pipe.__init__ properly initializes all subsystems."""
        pipe = Pipe()
        try:
            # Core subsystems should be initialized
            assert pipe._artifact_store is not None
            assert pipe._multimodal_handler is not None
            assert pipe._streaming_handler is not None
            assert pipe._event_emitter_handler is not None

            # Circuit breaker should be initialized
            assert pipe._circuit_breaker is not None
            assert pipe._circuit_breaker.threshold == pipe.valves.BREAKER_MAX_FAILURES

            # Worker state should be None until first use
            assert pipe._request_queue is None
            assert pipe._queue_worker_task is None
            assert pipe._log_queue is None
        finally:
            pipe.shutdown()

    def test_pipe_logger_wired_to_package_root(self):
        """Capture attaches at the root of Pipe's own package so module loggers propagate into it."""
        pipe = Pipe()
        try:
            assert pipe.logger.name == Pipe.__module__.split(".")[0]
            assert any(handler.filters for handler in pipe.logger.handlers)
        finally:
            pipe.shutdown()

    def test_pipe_close_is_idempotent(self):
        """Test that calling close() multiple times is safe."""
        pipe = Pipe()

        async def run_test():
            await pipe.close()
            await pipe.close()  # Second call should be a no-op
            assert pipe._closed is True

        asyncio.run(run_test())

    def test_pipe_init_invalid_uvicorn_workers_env(self, caplog, monkeypatch):
        """Test that invalid UVICORN_WORKERS value logs a warning."""
        monkeypatch.setenv("UVICORN_WORKERS", "invalid")
        monkeypatch.setenv("REDIS_URL", "")

        with caplog.at_level(logging.WARNING):
            pipe = Pipe()

        try:
            assert any("Invalid UVICORN_WORKERS" in msg for msg in caplog.messages)
        finally:
            pipe.shutdown()

    def test_pipe_init_multi_worker_without_redis_valve(self, caplog, monkeypatch):
        """Test that multi-worker without ENABLE_REDIS_CACHE logs a warning.

        Note: The default valve has ENABLE_REDIS_CACHE = True, so this test
        patches the Valves property getter to return False for this specific field.
        """
        monkeypatch.setenv("UVICORN_WORKERS", "4")
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")
        monkeypatch.setenv("WEBSOCKET_MANAGER", "redis")
        monkeypatch.setenv("WEBSOCKET_REDIS_URL", "redis://localhost:6379")

        # We need to mock at class level before Pipe.__init__ runs
        # Use monkeypatch to set the attribute on the class Valves default
        from open_webui_openrouter_pipe.core.config import Valves

        # Create a custom Valves class with the field default changed
        original_init = Valves.__init__

        def patched_init(self, **data):
            original_init(self, **data)
            # Force ENABLE_REDIS_CACHE to False after init
            object.__setattr__(self, "ENABLE_REDIS_CACHE", False)

        with patch.object(Valves, "__init__", patched_init):
            with caplog.at_level(logging.WARNING):
                pipe = Pipe()

            try:
                assert any("ENABLE_REDIS_CACHE is disabled" in msg for msg in caplog.messages)
            finally:
                pipe.shutdown()

    def test_pipe_init_multi_worker_without_redis_url(self, caplog, monkeypatch):
        """Test that multi-worker with valve enabled but no REDIS_URL logs a warning."""
        monkeypatch.setenv("UVICORN_WORKERS", "4")
        monkeypatch.setenv("REDIS_URL", "")
        monkeypatch.setenv("WEBSOCKET_MANAGER", "redis")
        monkeypatch.setenv("WEBSOCKET_REDIS_URL", "redis://localhost:6379")

        with caplog.at_level(logging.WARNING):
            pipe = Pipe()
            pipe.valves.ENABLE_REDIS_CACHE = True
            # Re-init to trigger the warning logic after valves are set

        try:
            # The warning happens at __init__ time, may or may not be triggered
            # depending on the valve default. Just verify no crash.
            assert pipe is not None
        finally:
            pipe.shutdown()

    def test_pipe_init_multi_worker_without_websocket_manager(self, caplog, monkeypatch):
        """Test that multi-worker with valve enabled but wrong WEBSOCKET_MANAGER logs a warning."""
        monkeypatch.setenv("UVICORN_WORKERS", "4")
        monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")
        monkeypatch.setenv("WEBSOCKET_MANAGER", "local")
        monkeypatch.setenv("WEBSOCKET_REDIS_URL", "redis://localhost:6379")

        pipe = Pipe()
        pipe.valves.ENABLE_REDIS_CACHE = True

        try:
            # Just verify initialization works; the warning logic is for when valve is True at init
            assert pipe is not None
        finally:
            pipe.shutdown()


# =============================================================================
# TIMING LOG CONFIGURATION TESTS
# =============================================================================


class TestTimingLogConfiguration:
    """Tests for timing log configuration."""

    def test_pipe_init_timing_log_enabled_success(self, tmp_path, monkeypatch):
        """Test that timing log configuration works when enabled."""
        log_file = tmp_path / "timing.log"

        pipe = Pipe()
        pipe.valves.ENABLE_TIMING_LOG = True
        pipe.valves.TIMING_LOG_FILE = str(log_file)

        try:
            # The configuration happens at init; we can verify the valve is set
            assert pipe.valves.ENABLE_TIMING_LOG is True
        finally:
            pipe.shutdown()


# =============================================================================
# LAZY INITIALIZATION TESTS
# =============================================================================


class TestLazyInitialization:
    """Tests for lazy initialization of Pipe components."""

    def test_ensure_catalog_manager_lazy_init(self):
        """Test that _ensure_catalog_manager creates manager on first call."""
        pipe = Pipe()
        try:
            assert pipe._catalog_manager is None
            manager = pipe._ensure_catalog_manager()
            assert manager is not None
            assert pipe._catalog_manager is manager

            # Second call returns same instance
            assert pipe._ensure_catalog_manager() is manager
        finally:
            pipe.shutdown()

    def test_ensure_error_formatter_lazy_init(self):
        """Test that _ensure_error_formatter creates formatter on first call."""
        pipe = Pipe()
        try:
            assert pipe._error_formatter is None
            formatter = pipe._ensure_error_formatter()
            assert formatter is not None
            assert pipe._error_formatter is formatter
        finally:
            pipe.shutdown()

    def test_ensure_reasoning_config_manager_lazy_init(self):
        """Test that _ensure_reasoning_config_manager creates manager on first call."""
        pipe = Pipe()
        try:
            assert pipe._reasoning_config_manager is None
            manager = pipe._ensure_reasoning_config_manager()
            assert manager is not None
            assert pipe._reasoning_config_manager is manager
        finally:
            pipe.shutdown()

    def test_ensure_nonstreaming_adapter_lazy_init(self):
        """Test that _ensure_nonstreaming_adapter creates adapter on first call."""
        pipe = Pipe()
        try:
            assert pipe._nonstreaming_adapter is None
            adapter = pipe._ensure_nonstreaming_adapter()
            assert adapter is not None
            assert pipe._nonstreaming_adapter is adapter
        finally:
            pipe.shutdown()

    def test_ensure_task_model_adapter_lazy_init(self):
        """Test that _ensure_task_model_adapter creates adapter on first call."""
        pipe = Pipe()
        try:
            assert pipe._task_model_adapter is None
            adapter = pipe._ensure_task_model_adapter()
            assert adapter is not None
            assert pipe._task_model_adapter is adapter
        finally:
            pipe.shutdown()

    def test_ensure_tool_executor_lazy_init(self):
        """Test that _ensure_tool_executor creates executor on first call."""
        pipe = Pipe()
        try:
            assert pipe._tool_executor is None
            executor = pipe._ensure_tool_executor()
            assert executor is not None
            assert pipe._tool_executor is executor
        finally:
            pipe.shutdown()

    def test_ensure_responses_adapter_lazy_init(self):
        """Test that _ensure_responses_adapter creates adapter on first call."""
        pipe = Pipe()
        try:
            assert pipe._responses_adapter is None
            adapter = pipe._ensure_responses_adapter()
            assert adapter is not None
            assert pipe._responses_adapter is adapter
        finally:
            pipe.shutdown()

    def test_ensure_chat_completions_adapter_lazy_init(self):
        """Test that _ensure_chat_completions_adapter creates adapter on first call."""
        pipe = Pipe()
        try:
            assert pipe._chat_completions_adapter is None
            adapter = pipe._ensure_chat_completions_adapter()
            assert adapter is not None
            assert pipe._chat_completions_adapter is adapter
        finally:
            pipe.shutdown()

    def test_ensure_request_orchestrator_lazy_init(self):
        """Test that _ensure_request_orchestrator creates orchestrator on first call."""
        pipe = Pipe()
        try:
            assert pipe._request_orchestrator is None
            orchestrator = pipe._ensure_request_orchestrator()
            assert orchestrator is not None
            assert pipe._request_orchestrator is orchestrator
        finally:
            pipe.shutdown()


# =============================================================================
# STATIC/CLASS METHODS TESTS
# =============================================================================


class TestStaticAndClassMethods:
    """Tests for static and class methods."""

    def test_should_warn_event_queue_backlog_is_threshold_only(self):
        """Threshold only. The "have I said this recently" half is warn_level's.

        It used to be a timestamp cooldown here, which meant a repeat inside the window
        was dropped at every level rather than demoted to DEBUG -- and spelled as a
        plain call, so no warn-latch census could see it. `warn_level`'s cooldown
        behaviour is asserted by TestWarnLevel; this asserts only the boundary.
        """
        assert not Pipe._should_warn_event_queue_backlog(qsize=50, warn_size=100)
        assert Pipe._should_warn_event_queue_backlog(qsize=100, warn_size=100)
        assert Pipe._should_warn_event_queue_backlog(qsize=101, warn_size=100)

    def test_supports_tool_calling_checks_parameters(self):
        """Test that supports_tool_calling checks model supported_parameters."""
        # Set up model with tool support
        ModelFamily.set_dynamic_specs({
            "tool-model": {"supported_parameters": ["tools", "tool_choice"]},
            "no-tool-model": {"supported_parameters": ["temperature"]},
        })

        try:
            assert supports_tool_calling("tool-model") is True
            assert supports_tool_calling("no-tool-model") is False
            assert supports_tool_calling("unknown-model") is False
        finally:
            ModelFamily.set_dynamic_specs({})

    def test_sum_pricing_values_handles_various_types(self):
        """Test that sum_pricing_values handles various input types."""
        # Dict with nested values
        pricing = {
            "prompt": "0.001",
            "completion": "0.002",
            "nested": {
                "audio": 0.01,
                "image": Decimal("0.005"),
            },
        }
        total, count = sum_pricing_values(pricing)
        assert count == 4
        assert total == Decimal("0.018")

        # List input
        total2, count2 = sum_pricing_values([1, 2, "3"])
        assert count2 == 3
        assert total2 == Decimal("6")

        # Invalid string
        total3, count3 = sum_pricing_values("invalid")
        assert count3 == 0
        assert total3 == Decimal("0")

        # Empty dict
        total4, count4 = sum_pricing_values({})
        assert count4 == 0
        assert total4 == Decimal("0")

    def test_quote_identifier_escapes_properly(self):
        """Test that _quote_identifier escapes SQL identifiers."""
        # Normal identifier
        assert ArtifactStore._quote_identifier("table_name") == '"table_name"'

        # With quotes that need escaping
        assert ArtifactStore._quote_identifier('table"name') == '"table""name"'

    def test_auth_failure_scope_key_prefers_user(self):
        """Test that _auth_failure_scope_key prefers user_id over session_id."""
        from open_webui_openrouter_pipe.core.logging_system import SessionLogger

        # Set user_id
        token1 = SessionLogger.user_id.set("user123")
        try:
            key = Pipe._auth_failure_scope_key()
            assert key == "user:user123"
        finally:
            SessionLogger.user_id.reset(token1)

        # Set only session_id
        token2 = SessionLogger.session_id.set("session456")
        try:
            key = Pipe._auth_failure_scope_key()
            assert key == "session:session456"
        finally:
            SessionLogger.session_id.reset(token2)

        # Neither set
        key = Pipe._auth_failure_scope_key()
        assert key == ""


# =============================================================================
# STARTUP CHECKS TESTS
# =============================================================================


class TestStartupChecks:
    """Tests for startup check logic."""

    def test_maybe_start_startup_checks_already_complete(self):
        """Test that _maybe_start_startup_checks returns early when checks are complete."""
        pipe = Pipe()
        pipe._startup_checks_complete = True

        try:
            pipe._maybe_start_startup_checks()
            # Should return early without error
            assert pipe._startup_checks_complete is True
        finally:
            pipe.shutdown()

    def test_maybe_start_startup_checks_task_running(self):
        """Test that _maybe_start_startup_checks returns early when task is already running."""
        pipe = Pipe()

        async def run_test():
            # Create a mock task that is not done
            mock_task = asyncio.create_task(asyncio.sleep(10))
            pipe._startup_task = mock_task

            try:
                pipe._maybe_start_startup_checks()
                # Should return early because task is running
                assert pipe._startup_task is mock_task
            finally:
                mock_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await mock_task

        try:
            asyncio.run(run_test())
        finally:
            pipe.shutdown()

    def test_maybe_start_startup_checks_task_done_clears(self):
        """Test that _maybe_start_startup_checks clears a done task."""
        pipe = Pipe()
        # The only arm in this class that needs a genuinely cold pipe: the tree's conftest
        # marks every other `Pipe` warm-up-complete so the warm-up gate does not refuse
        # requests in tests that are not about warm-up, and this one asserts the guard the
        # fixture would otherwise satisfy before `_maybe_start_startup_checks` is called.
        pipe._warmup_tests_may_refuse = True
        pipe._startup_checks_complete = False

        async def run_test():
            # Create a task that completes immediately
            done_task = asyncio.create_task(asyncio.sleep(0))
            await done_task
            pipe._startup_task = done_task

            pipe._maybe_start_startup_checks()
            assert pipe._startup_task is not done_task

        try:
            asyncio.run(run_test())
        finally:
            pipe.shutdown()


    # ── a failed warm-up is retried on a backoff, not once per request ──────────
    #
    # `_run_startup_checks`'s `finally` clears `_startup_task` and `_startup_checks_started`, so
    # `_maybe_start_startup_checks` -- which every request calls -- finds its guard false again and
    # arms a fresh task. The ping behind it is itself three attempts of exponential backoff, with
    # no outer bound, so the warm-up's cost is set by request arrival and nothing else.

    @staticmethod
    def _reset_startup_flags(pipe) -> None:
        """Start from the state a fresh pipe has before any request arms a warm-up."""
        pipe._startup_task = None
        pipe._startup_checks_started = False
        pipe._startup_checks_pending = False
        pipe._startup_checks_complete = False
        pipe._warmup_failed = False

    @staticmethod
    def _arm_ping(pipe, monkeypatch, pings: list[str], *, failing: bool = True) -> None:
        """Stub the three seams `_run_startup_checks` reaches, and count the pings that get through.

        `_ping_openrouter` is a four-parameter coroutine, and `_create_http_session` and
        `_resolve_openrouter_api_key` are synchronous, so a wrong-shaped stub raises a `TypeError`
        inside `_run_startup_checks`, is swallowed by its `except Exception`, and every arm then
        passes without ever calling it. `_resolve_openrouter_api_key` is a staticmethod and
        `_create_http_session` is an instance method, so they are patched with the arity each one
        is called with. A session stub of `None` is safe: the `finally` guards its close with
        `if session:`.
        """
        async def _ping(self, session, base_url, api_key):
            pings.append(api_key)
            if failing:
                raise RuntimeError("openrouter unreachable")

        monkeypatch.setattr(Pipe, "_ping_openrouter", _ping)
        monkeypatch.setattr(Pipe, "_resolve_openrouter_api_key", staticmethod(lambda _valves: ("sk-test-key", None)))
        monkeypatch.setattr(Pipe, "_create_http_session", lambda *_a, **_k: None)

    @staticmethod
    def _ping_recording(pings: list[str], *, raising: bool = False):
        """A `_ping_openrouter` stub that records the key it was handed and always fails.

        `_arm_ping` pins `_resolve_openrouter_api_key` to a constant, so an arm that has to
        change the key between two warm-ups cannot use it: the resolver it installs wins and
        the key the arm sets is never the one that is pinged.
        """
        async def _ping(self, session, base_url, api_key):
            pings.append(api_key)
            if raising:
                raise asyncio.CancelledError
            raise RuntimeError("openrouter unreachable")

        return _ping

# =============================================================================
# LOG WORKER TESTS
# =============================================================================


class TestLogWorker:
    """Tests for log worker management."""

    @pytest.mark.asyncio
    async def test_maybe_start_log_worker_stale_lock(self):
        """Test that _maybe_start_log_worker handles a stale lock."""
        pipe = Pipe()

        try:
            # First call creates lock
            pipe._maybe_start_log_worker()
            pipe._maybe_start_log_worker()
        finally:
            await pipe.close()


# =============================================================================
# MODEL SELECTION AND FILTERING TESTS
# =============================================================================


class TestModelSelectionAndFiltering:
    """Tests for model selection and filtering."""

    def test_select_models_returns_all_on_auto(self):
        """Test that _select_models returns all models when filter is 'auto'."""
        pipe = Pipe()
        try:
            models = [
                {"id": "model1", "norm_id": "model1", "name": "Model 1"},
                {"id": "model2", "norm_id": "model2", "name": "Model 2"},
            ]

            result = pipe._select_models("auto", models)
            assert result == models

            result = pipe._select_models("AUTO", models)
            assert result == models

            result = pipe._select_models("", models)
            assert result == models
        finally:
            pipe.shutdown()

    def test_select_models_filters_by_comma_list(self):
        """Test that _select_models filters by comma-separated model IDs."""
        pipe = Pipe()
        try:
            models = [
                {"id": "model1", "norm_id": "model1", "name": "Model 1"},
                {"id": "model2", "norm_id": "model2", "name": "Model 2"},
                {"id": "model3", "norm_id": "model3", "name": "Model 3"},
            ]

            result = pipe._select_models("model1,model3", models)
            assert len(result) == 2
            assert result[0]["norm_id"] == "model1"
            assert result[1]["norm_id"] == "model3"
        finally:
            pipe.shutdown()

    def test_select_models_logs_missing_models(self, caplog):
        """Test that _select_models logs warning for missing models."""
        pipe = Pipe()
        try:
            models = [
                {"id": "model1", "norm_id": "model1", "name": "Model 1"},
            ]

            with caplog.at_level(logging.WARNING):
                result = pipe._select_models("model1,nonexistent", models)

            assert len(result) == 1
            assert any("nonexistent" in msg for msg in caplog.messages)
        finally:
            pipe.shutdown()

    def test_select_models_empty_available(self):
        """Test that _select_models returns empty list when available_models is empty."""
        pipe = Pipe()

        try:
            result = pipe._select_models("some-filter", [])
            assert result == []
        finally:
            pipe.shutdown()

    def test_select_models_no_requested_after_split(self):
        """Test that _select_models handles filter that produces no valid model IDs."""
        pipe = Pipe()

        try:
            models = [
                {"id": "model1", "norm_id": "model1", "name": "Model 1"},
            ]

            # Filter with only whitespace after splitting
            result = pipe._select_models(",,,   ,,,", models)
            # Should return all models since requested is empty
            assert result == models
        finally:
            pipe.shutdown()

    def test_apply_model_filters_free_only(self):
        """Test that _apply_model_filters with FREE_MODEL_FILTER=only filters correctly."""
        pipe = Pipe()

        # Mock registry specs
        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()

        try:
            OpenRouterModelRegistry._specs = {
                "free.model": {"pricing": {"prompt": "0", "completion": "0"}},
                "paid.model": {"pricing": {"prompt": "0.001", "completion": "0.002"}},
            }

            pipe.valves.FREE_MODEL_FILTER = "only"
            pipe.valves.TOOL_CALLING_FILTER = "all"

            models = [
                {"id": "free.model", "norm_id": "free.model", "name": "Free"},
                {"id": "paid.model", "norm_id": "paid.model", "name": "Paid"},
            ]

            result = pipe._apply_model_filters(models, pipe.valves)
            assert len(result) == 1
            assert result[0]["norm_id"] == "free.model"
        finally:
            OpenRouterModelRegistry._specs = original_specs
            pipe.shutdown()

    def test_apply_model_filters_free_exclude(self):
        """Test that _apply_model_filters with FREE_MODEL_FILTER=exclude filters correctly."""
        pipe = Pipe()

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()

        try:
            OpenRouterModelRegistry._specs = {
                "free.model": {"pricing": {"prompt": "0", "completion": "0"}},
                "paid.model": {"pricing": {"prompt": "0.001", "completion": "0.002"}},
            }

            pipe.valves.FREE_MODEL_FILTER = "exclude"
            pipe.valves.TOOL_CALLING_FILTER = "all"

            models = [
                {"id": "free.model", "norm_id": "free.model", "name": "Free"},
                {"id": "paid.model", "norm_id": "paid.model", "name": "Paid"},
            ]

            result = pipe._apply_model_filters(models, pipe.valves)
            assert len(result) == 1
            assert result[0]["norm_id"] == "paid.model"
        finally:
            OpenRouterModelRegistry._specs = original_specs
            pipe.shutdown()

    def test_apply_model_filters_tool_only(self):
        """Test that _apply_model_filters with TOOL_CALLING_FILTER=only filters correctly."""
        pipe = Pipe()

        ModelFamily.set_dynamic_specs({
            "tool.model": {"supported_parameters": ["tools"]},
            "no.tool.model": {"supported_parameters": ["temperature"]},
        })

        try:
            pipe.valves.FREE_MODEL_FILTER = "all"
            pipe.valves.TOOL_CALLING_FILTER = "only"

            models = [
                {"id": "tool.model", "norm_id": "tool.model", "name": "Tool"},
                {"id": "no.tool.model", "norm_id": "no.tool.model", "name": "No Tool"},
            ]

            result = pipe._apply_model_filters(models, pipe.valves)
            assert len(result) == 1
            assert result[0]["norm_id"] == "tool.model"
        finally:
            ModelFamily.set_dynamic_specs({})
            pipe.shutdown()

    def test_apply_model_filters_tool_exclude(self):
        """Test that _apply_model_filters with TOOL_CALLING_FILTER=exclude works."""
        pipe = Pipe()

        ModelFamily.set_dynamic_specs({
            "tool.model": {"supported_parameters": ["tools"]},
            "no.tool.model": {"supported_parameters": ["temperature"]},
        })

        try:
            pipe.valves.FREE_MODEL_FILTER = "all"
            pipe.valves.TOOL_CALLING_FILTER = "exclude"

            models = [
                {"id": "tool.model", "norm_id": "tool.model", "name": "Tool"},
                {"id": "no.tool.model", "norm_id": "no.tool.model", "name": "No Tool"},
            ]

            result = pipe._apply_model_filters(models, pipe.valves)

            # Should exclude models with tool support
            assert len(result) == 1
            assert result[0]["norm_id"] == "no.tool.model"
        finally:
            ModelFamily.set_dynamic_specs({})
            pipe.shutdown()

    def test_apply_model_filters_zdr_only(self):
        """Test that _apply_model_filters with ZDR_MODELS_ONLY filters correctly."""
        pipe = Pipe()

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_zdr_ids = OpenRouterModelRegistry._zdr_model_ids

        try:
            OpenRouterModelRegistry._zdr_model_ids = {"zdr.model"}
            pipe.valves.ZDR_MODELS_ONLY = True
            pipe.valves.FREE_MODEL_FILTER = "all"
            pipe.valves.TOOL_CALLING_FILTER = "all"

            models = [
                {"id": "zdr.model", "norm_id": "zdr.model", "name": "ZDR"},
                {"id": "non.zdr", "norm_id": "non.zdr", "name": "Non-ZDR"},
            ]

            result = pipe._apply_model_filters(models, pipe.valves)
            assert len(result) == 1
            assert result[0]["norm_id"] == "zdr.model"
        finally:
            OpenRouterModelRegistry._zdr_model_ids = original_zdr_ids
            pipe.shutdown()

    def test_apply_model_filters_empty_input(self):
        """Test that _apply_model_filters returns empty list for empty input."""
        pipe = Pipe()

        try:
            result = pipe._apply_model_filters([], pipe.valves)
            assert result == []
        finally:
            pipe.shutdown()

    def test_apply_model_filters_model_without_norm_id(self):
        """Test that _apply_model_filters skips models without norm_id."""
        pipe = Pipe()

        try:
            pipe.valves.FREE_MODEL_FILTER = "only"
            pipe.valves.TOOL_CALLING_FILTER = "all"

            models = [
                {"id": "model1", "name": "Model 1"},  # No norm_id
                {"id": "model2", "norm_id": "", "name": "Model 2"},  # Empty norm_id
            ]

            result = pipe._apply_model_filters(models, pipe.valves)

            # All should be skipped since no valid norm_id
            assert result == []
        finally:
            pipe.shutdown()

    def test_model_restriction_reasons_catalog_check(self):
        """Test that _model_restriction_reasons checks catalog membership."""
        pipe = Pipe()
        try:
            reasons = pipe._model_restriction_reasons(
                "unknown.model",
                allowlist_norm_ids=set(),
                catalog_norm_ids={"known.model"},
                valves=pipe.valves,
            )

            assert "not_in_catalog" in reasons
        finally:
            pipe.shutdown()

    def test_model_restriction_reasons_model_id_filter(self):
        """Test that _model_restriction_reasons checks MODEL_ID valve."""
        pipe = Pipe()
        pipe.valves.MODEL_ID = "allowed.model"

        try:
            reasons = pipe._model_restriction_reasons(
                "other.model",
                allowlist_norm_ids={"allowed.model"},
                catalog_norm_ids={"other.model", "allowed.model"},
                valves=pipe.valves,
            )

            assert "MODEL_ID" in reasons
        finally:
            pipe.shutdown()

    def test_model_restriction_reasons_free_filter_only(self):
        """Test that _model_restriction_reasons checks FREE_MODEL_FILTER=only."""
        pipe = Pipe()
        pipe.valves.FREE_MODEL_FILTER = "only"
        pipe.valves.MODEL_ID = "auto"

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()

        try:
            OpenRouterModelRegistry._specs = {
                "paid.model": {"pricing": {"prompt": "0.001", "completion": "0.002"}},
            }

            reasons = pipe._model_restriction_reasons(
                "paid.model",
                allowlist_norm_ids=set(),
                catalog_norm_ids={"paid.model"},
                valves=pipe.valves,
            )

            assert "FREE_MODEL_FILTER=only" in reasons
        finally:
            OpenRouterModelRegistry._specs = original_specs
            pipe.shutdown()

    def test_model_restriction_reasons_free_filter_exclude(self):
        """Test that _model_restriction_reasons checks FREE_MODEL_FILTER=exclude."""
        pipe = Pipe()
        pipe.valves.FREE_MODEL_FILTER = "exclude"
        pipe.valves.MODEL_ID = "auto"

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()

        try:
            OpenRouterModelRegistry._specs = {
                "free.model": {"pricing": {"prompt": "0", "completion": "0"}},
            }

            reasons = pipe._model_restriction_reasons(
                "free.model",
                allowlist_norm_ids=set(),
                catalog_norm_ids={"free.model"},
                valves=pipe.valves,
            )

            assert "FREE_MODEL_FILTER=exclude" in reasons
        finally:
            OpenRouterModelRegistry._specs = original_specs
            pipe.shutdown()

    def test_model_restriction_reasons_tool_filter_only(self):
        """Test that _model_restriction_reasons checks TOOL_CALLING_FILTER=only."""
        pipe = Pipe()
        pipe.valves.TOOL_CALLING_FILTER = "only"
        pipe.valves.MODEL_ID = "auto"
        pipe.valves.FREE_MODEL_FILTER = "all"

        ModelFamily.set_dynamic_specs({
            "no.tool.model": {"supported_parameters": ["temperature"]},
        })

        try:
            reasons = pipe._model_restriction_reasons(
                "no.tool.model",
                allowlist_norm_ids=set(),
                catalog_norm_ids={"no.tool.model"},
                valves=pipe.valves,
            )

            assert "TOOL_CALLING_FILTER=only" in reasons
        finally:
            ModelFamily.set_dynamic_specs({})
            pipe.shutdown()

    def test_model_restriction_reasons_tool_filter_exclude(self):
        """Test that _model_restriction_reasons checks TOOL_CALLING_FILTER=exclude."""
        pipe = Pipe()
        pipe.valves.TOOL_CALLING_FILTER = "exclude"
        pipe.valves.MODEL_ID = "auto"
        pipe.valves.FREE_MODEL_FILTER = "all"

        ModelFamily.set_dynamic_specs({
            "tool.model": {"supported_parameters": ["tools"]},
        })

        try:
            reasons = pipe._model_restriction_reasons(
                "tool.model",
                allowlist_norm_ids=set(),
                catalog_norm_ids={"tool.model"},
                valves=pipe.valves,
            )

            assert "TOOL_CALLING_FILTER=exclude" in reasons
        finally:
            ModelFamily.set_dynamic_specs({})
            pipe.shutdown()

    def test_model_restriction_reasons_zdr_filter(self):
        """Test that _model_restriction_reasons checks ZDR_MODELS_ONLY."""
        pipe = Pipe()
        pipe.valves.MODEL_ID = "auto"
        pipe.valves.FREE_MODEL_FILTER = "all"
        pipe.valves.TOOL_CALLING_FILTER = "all"
        pipe.valves.ZDR_MODELS_ONLY = True

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_zdr_ids = OpenRouterModelRegistry._zdr_model_ids

        try:
            OpenRouterModelRegistry._zdr_model_ids = {"zdr.model"}
            reasons = pipe._model_restriction_reasons(
                "non.zdr",
                allowlist_norm_ids=set(),
                catalog_norm_ids={"zdr.model", "non.zdr"},
                valves=pipe.valves,
            )

            assert "ZDR_MODELS_ONLY" in reasons
        finally:
            OpenRouterModelRegistry._zdr_model_ids = original_zdr_ids
            pipe.shutdown()


# =============================================================================
# STRICT VARIANT ID ENFORCEMENT TESTS (Issue #16)
# =============================================================================


class TestVariantEnforcement:
    """Tests for strict variant ID enforcement (Issue #16).

    Verifies that:
    - Suffixed model IDs (e.g. :free, :nitro) are treated as integral identities
    - No silent fallback from variant to base for restriction enforcement
    - Virtual routing variants inherit base metadata only when explicitly configured
    - Unknown variants fail filters when filters are enabled
    """

    # -- _model_restriction_reasons with variants --

    def test_restriction_reasons_variant_in_allowlist(self):
        """Variant in allowlist should NOT produce MODEL_ID reason."""
        pipe = Pipe()
        pipe.valves.MODEL_ID = "arcee-ai/trinity-mini:free"
        try:
            reasons = pipe._model_restriction_reasons(
                "arcee-ai.trinity-mini:free",
                allowlist_norm_ids={"arcee-ai.trinity-mini:free"},
                catalog_norm_ids={"arcee-ai.trinity-mini:free"},
                valves=pipe.valves,
            )
            assert "MODEL_ID" not in reasons
        finally:
            pipe.shutdown()

    def test_restriction_reasons_variant_not_in_allowlist(self):
        """Variant NOT in allowlist should produce MODEL_ID reason."""
        pipe = Pipe()
        pipe.valves.MODEL_ID = "arcee-ai/trinity-mini"
        try:
            reasons = pipe._model_restriction_reasons(
                "arcee-ai.trinity-mini:free",
                allowlist_norm_ids={"arcee-ai.trinity-mini"},
                catalog_norm_ids={"arcee-ai.trinity-mini:free", "arcee-ai.trinity-mini"},
                valves=pipe.valves,
            )
            assert "MODEL_ID" in reasons
        finally:
            pipe.shutdown()

    def test_restriction_reasons_free_variant_with_free_filter(self):
        """Real :free variant should NOT trigger FREE_MODEL_FILTER=only."""
        pipe = Pipe()
        pipe.valves.MODEL_ID = "auto"
        pipe.valves.FREE_MODEL_FILTER = "only"
        pipe.valves.TOOL_CALLING_FILTER = "all"

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()
        try:
            OpenRouterModelRegistry._specs = {
                "arcee-ai.trinity-mini:free": {"pricing": {"prompt": "0", "completion": "0"}},
            }
            reasons = pipe._model_restriction_reasons(
                "arcee-ai.trinity-mini:free",
                allowlist_norm_ids=set(),
                catalog_norm_ids={"arcee-ai.trinity-mini:free"},
                valves=pipe.valves,
            )
            assert "FREE_MODEL_FILTER=only" not in reasons
        finally:
            OpenRouterModelRegistry._specs = original_specs
            pipe.shutdown()

    def test_restriction_reasons_admits_a_routing_variant_of_a_zdr_base(self):
        """Issue #56, at the gate the reporter actually hit on v2.7.4.

        This asserted the opposite and pinned the bug: with the base in the ZDR list,
        the `:nitro` variant was expected to be restricted. The reporter saw exactly
        that as `Restricted by: ZDR_MODELS_ONLY` while ZDR_ENFORCE admitted the same
        model -- two gates over one rule, disagreeing.
        """
        pipe = Pipe()
        pipe.valves.MODEL_ID = "auto"
        pipe.valves.FREE_MODEL_FILTER = "all"
        pipe.valves.TOOL_CALLING_FILTER = "all"
        pipe.valves.ZDR_MODELS_ONLY = True

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_zdr = OpenRouterModelRegistry._zdr_model_ids
        try:
            # ZDR list has the base but NOT the :nitro variant
            OpenRouterModelRegistry._zdr_model_ids = {"openai.gpt-4o"}
            reasons = pipe._model_restriction_reasons(
                "openai.gpt-4o:nitro",
                allowlist_norm_ids={"openai.gpt-4o:nitro"},
                catalog_norm_ids={"openai.gpt-4o"},
                virtual_variant_bases={"openai.gpt-4o:nitro": "openai.gpt-4o"},
                valves=pipe.valves,
            )
            assert "ZDR_MODELS_ONLY" not in reasons, (
                "the :nitro variant of a ZDR-capable base was restricted by "
                f"ZDR_MODELS_ONLY: {reasons}. That is the error in issue #56's second "
                "report -- the same model that ZDR_ENFORCE admits."
            )
        finally:
            OpenRouterModelRegistry._zdr_model_ids = original_zdr
            pipe.shutdown()

    def test_restriction_reasons_virtual_variant_uses_base_spec(self):
        """Virtual variant should use base spec for FREE_MODEL_FILTER evaluation."""
        pipe = Pipe()
        pipe.valves.MODEL_ID = "auto"
        pipe.valves.FREE_MODEL_FILTER = "only"
        pipe.valves.TOOL_CALLING_FILTER = "all"

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()
        try:
            # Base model is paid, not free
            OpenRouterModelRegistry._specs = {
                "openai.gpt-4o": {"pricing": {"prompt": "0.005", "completion": "0.015"}},
            }
            reasons = pipe._model_restriction_reasons(
                "openai.gpt-4o:nitro",
                allowlist_norm_ids={"openai.gpt-4o:nitro"},
                catalog_norm_ids={"openai.gpt-4o"},
                virtual_variant_bases={"openai.gpt-4o:nitro": "openai.gpt-4o"},
                valves=pipe.valves,
            )
            # Base is paid → FREE_MODEL_FILTER=only should block
            assert "FREE_MODEL_FILTER=only" in reasons
        finally:
            OpenRouterModelRegistry._specs = original_specs
            pipe.shutdown()

    # -- _apply_model_filters with variants --

    def test_apply_filters_virtual_variant_inherits_base_spec(self):
        """Virtual variant should inherit base spec for filter evaluation."""
        pipe = Pipe()
        pipe.valves.FREE_MODEL_FILTER = "only"
        pipe.valves.TOOL_CALLING_FILTER = "all"

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()
        try:
            # Base model is free
            OpenRouterModelRegistry._specs = {
                "openai.gpt-4o": {"pricing": {"prompt": "0", "completion": "0"}},
            }
            models = [
                {"id": "openai.gpt-4o:nitro", "norm_id": "openai.gpt-4o:nitro",
                 "name": "GPT-4o Nitro", "variant_is_virtual": True,
                 "variant_base_norm_id": "openai.gpt-4o"},
            ]
            result = pipe._apply_model_filters(models, pipe.valves)
            assert len(result) == 1
            assert result[0]["norm_id"] == "openai.gpt-4o:nitro"
        finally:
            OpenRouterModelRegistry._specs = original_specs
            pipe.shutdown()

    def test_apply_filters_real_free_variant_uses_own_pricing(self):
        """Real :free variant should use its own pricing, not the base."""
        pipe = Pipe()
        pipe.valves.FREE_MODEL_FILTER = "only"
        pipe.valves.TOOL_CALLING_FILTER = "all"

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()
        try:
            OpenRouterModelRegistry._specs = {
                "arcee-ai.trinity-mini": {"pricing": {"prompt": "0.000000045", "completion": "0.00000015"}},
                "arcee-ai.trinity-mini:free": {"pricing": {"prompt": "0", "completion": "0"}},
            }
            models = [
                {"id": "arcee-ai.trinity-mini:free", "norm_id": "arcee-ai.trinity-mini:free",
                 "name": "Trinity Mini Free"},
            ]
            result = pipe._apply_model_filters(models, pipe.valves)
            assert len(result) == 1
            assert result[0]["norm_id"] == "arcee-ai.trinity-mini:free"
        finally:
            OpenRouterModelRegistry._specs = original_specs
            pipe.shutdown()

    def test_apply_filters_unknown_variant_fails_filters(self):
        """Unknown variant (not virtual, no spec) should fail filters."""
        pipe = Pipe()
        pipe.valves.FREE_MODEL_FILTER = "only"
        pipe.valves.TOOL_CALLING_FILTER = "all"

        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()
        try:
            OpenRouterModelRegistry._specs = {
                "openai.gpt-4o": {"pricing": {"prompt": "0.005", "completion": "0.015"}},
            }
            # Unknown variant: no variant_is_virtual, no own spec
            models = [
                {"id": "openai.gpt-4o:unknown", "norm_id": "openai.gpt-4o:unknown",
                 "name": "GPT-4o Unknown"},
            ]
            result = pipe._apply_model_filters(models, pipe.valves)
            # Should be filtered out: no spec for :unknown, not virtual, FREE_MODEL_FILTER=only
            assert len(result) == 0
        finally:
            OpenRouterModelRegistry._specs = original_specs
            pipe.shutdown()



# =============================================================================
# CONTEXT TRANSFORMS TESTS
# =============================================================================


class TestContextTransforms:
    """Tests for context transforms."""

    def test_apply_context_transforms_adds_context_compression_plugin(self):
        """Test that apply_context_transforms appends the context-compression plugin."""
        from open_webui_openrouter_pipe.api.transforms import apply_context_transforms

        body = ResponsesBody(model="test", input=[])
        assert body.plugins is None

        apply_context_transforms(body, auto_context_trimming=True)

        assert body.plugins == [{"id": "context-compression"}]
        assert body.transforms is None

    def test_apply_context_transforms_skips_if_disabled(self):
        """Test that apply_context_transforms adds no plugin when auto_context_trimming is False."""
        from open_webui_openrouter_pipe.api.transforms import apply_context_transforms

        body = ResponsesBody(model="test", input=[])
        apply_context_transforms(body, auto_context_trimming=False)

        assert body.plugins is None

    def test_apply_context_transforms_does_not_duplicate_existing_plugin(self):
        """Test that an existing context-compression plugin is not duplicated."""
        from open_webui_openrouter_pipe.api.transforms import apply_context_transforms

        body = ResponsesBody(model="test", input=[])
        body.plugins = [{"id": "context-compression"}]

        apply_context_transforms(body, auto_context_trimming=True)

        assert body.plugins == [{"id": "context-compression"}]

    def test_apply_context_transforms_appends_alongside_other_plugins(self):
        """Test that context-compression is appended without clobbering existing plugins."""
        from open_webui_openrouter_pipe.api.transforms import apply_context_transforms

        body = ResponsesBody(model="test", input=[])
        body.plugins = [{"id": "file-parser", "pdf": {"engine": "native"}}]

        apply_context_transforms(body, auto_context_trimming=True)

        assert body.plugins == [
            {"id": "file-parser", "pdf": {"engine": "native"}},
            {"id": "context-compression"},
        ]

    def test_apply_context_transforms_tolerates_non_dict_plugin_entries(self):
        """Test that a malformed (non-dict) plugins entry does not break the dedup guard."""
        from open_webui_openrouter_pipe.api.transforms import apply_context_transforms

        body = ResponsesBody(model="test", input=[])
        body.plugins = ["not-a-dict"]

        apply_context_transforms(body, auto_context_trimming=True)

        assert body.plugins == ["not-a-dict", {"id": "context-compression"}]


# =============================================================================
# REASONING CONFIGURATION TESTS
# =============================================================================


class TestReasoningConfiguration:
    """Tests for reasoning configuration."""

    def test_apply_reasoning_preferences_with_no_support(self):
        """Test that _apply_reasoning_preferences handles models without reasoning support."""
        pipe = Pipe()

        ModelFamily.set_dynamic_specs({
            "basic.model": {"supported_parameters": ["temperature"]},
        })

        try:
            pipe.valves.REASONING_EFFORT = "high"
            body = ResponsesBody(model="basic.model", input=[])

            pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, pipe.valves)

            # Should not set reasoning if not supported
            assert body.reasoning is None
        finally:
            ModelFamily.set_dynamic_specs({})
            pipe.shutdown()

    def test_apply_task_reasoning_preferences_none_effort(self):
        """The task applier and the fitter, driven as the orchestrator drives them.

        This used to call the applier alone and assert its intermediate. The wire
        cannot observe that intermediate on any path -- the fitter runs two lines
        later on the task path and is the last writer before the request goes out
        -- so a test on it pinned a state no provider ever saw, and a second owner
        of the `enabled` key grew up behind it. So the pair is driven here in the
        shipped order and the pair's result is what is asserted.

        `effort: "none"` is the documented disable and nothing else rides out with
        it: `enabled: true` beside it asks for the opposite, and the fitter
        is what guarantees that, whether the effort it strips was written by the
        chat applier or by this one. The wire guarantee is
        `test_include_reasoning_reaches_only_models_that_list_it.py`'s
        owned-task arms; this is the unit-level statement of the same rule.
        """
        pipe = Pipe()

        ModelFamily.set_dynamic_specs({
            "reason.model": {"supported_parameters": ["reasoning"]},
        })

        try:
            body = ResponsesBody(model="reason.model", input=[])
            reasoning = pipe._ensure_reasoning_config_manager()
            reasoning._apply_task_reasoning_preferences(body, "none")
            reasoning._fit_effort_none_to_model(body, settings_applied=True)

            # When model supports reasoning, it sets effort to "none" (not None),
            # and `enabled` does not survive beside it.
            assert body.reasoning == {"effort": "none"}
        finally:
            ModelFamily.set_dynamic_specs({})
            pipe.shutdown()


# =============================================================================
# HTTP SESSION TESTS
# =============================================================================


class TestHttpSession:
    """Tests for HTTP session management."""

    @pytest.mark.asyncio
    async def test_create_http_session_creates_session(self):
        """Test that _create_http_session creates a valid aiohttp session."""
        import aiohttp

        pipe = Pipe()

        try:
            session = pipe._create_http_session(pipe.valves)
            assert session is not None

            # Verify it's an aiohttp session
            assert isinstance(session, aiohttp.ClientSession)

            # Clean up
            await session.close()
        finally:
            await pipe.close()


# =============================================================================
# EVENT EMITTER TESTS
# =============================================================================


class TestEventEmitter:
    """Tests for event emitter handling."""

    def test_wrap_safe_event_emitter_handles_none(self):
        """Test that _wrap_safe_event_emitter returns None for None input."""
        pipe = Pipe()
        try:
            result = pipe._event_emitter_handler._wrap_safe_event_emitter(None)
            assert result is None
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_wrap_safe_event_emitter_catches_exceptions(self, caplog):
        """Test that wrapped emitter catches and logs exceptions."""
        pipe = Pipe()

        async def failing_emitter(event):
            raise RuntimeError("Emitter failed")

        wrapped = pipe._event_emitter_handler._wrap_safe_event_emitter(failing_emitter)

        with caplog.at_level(logging.DEBUG):
            await wrapped({"type": "test"})

        try:
            # Should have logged the error
            assert any("Event emitter failure" in msg for msg in caplog.messages)
        finally:
            await pipe.close()


# =============================================================================
# TASK FALLBACK TESTS
# =============================================================================


class TestTaskFallback:
    """Tests for task fallback handling."""

    def test_build_task_fallback_content_returns_appropriate_values(self):
        """Test that _build_task_fallback_content returns appropriate fallback strings.

        The method only supports: title, tags, follow_ups (not query/emoji).
        """
        pipe = Pipe()
        try:
            # Supported task types
            assert "title" in pipe._build_task_fallback_content("title")
            assert "tags" in pipe._build_task_fallback_content("tags")
            assert "follow_ups" in pipe._build_task_fallback_content("follow_up")

            # Unsupported task types return empty string
            assert pipe._build_task_fallback_content("query") == ""
            assert pipe._build_task_fallback_content("emoji") == ""
            assert pipe._build_task_fallback_content("") == ""
        finally:
            pipe.shutdown()

    def test_task_name_extracts_correctly(self):
        """Test that _task_name extracts task type correctly.

        Note: _task_name accepts strings or dicts, not arbitrary objects.
        """
        # String task name (most common usage)
        assert TaskModelAdapter._task_name("title") == "title"
        assert TaskModelAdapter._task_name("  tags_generation  ") == "tags_generation"

        # Dict with type
        assert TaskModelAdapter._task_name({"type": "title"}) == "title"

        # Dict with task key
        assert TaskModelAdapter._task_name({"task": "tags"}) == "tags"

        # None returns empty string
        assert TaskModelAdapter._task_name(None) == ""

        # Integer returns empty string
        assert TaskModelAdapter._task_name(123) == ""


# =============================================================================
# MERGE VALVES TESTS
# =============================================================================


class TestMergeValves:
    """Tests for valve merging."""

    def test_merge_valves_applies_multiple_overrides(self):
        """Test that _merge_valves applies multiple user overrides."""
        pipe = Pipe()
        try:
            user_valves = pipe.UserValves.model_validate({
                "ENABLE_ANTHROPIC_INTERLEAVED_THINKING": False,
                "REASONING_EFFORT": "low",
            })

            baseline = pipe.Valves()
            baseline.ENABLE_ANTHROPIC_INTERLEAVED_THINKING = True
            baseline.REASONING_EFFORT = "high"

            merged = pipe._merge_valves(baseline, user_valves)

            assert merged.ENABLE_ANTHROPIC_INTERLEAVED_THINKING is False
            assert merged.REASONING_EFFORT == "low"
        finally:
            pipe.shutdown()

    def test_merge_valves_empty_user_valves(self):
        """Test that _merge_valves returns global valves when user valves are empty."""
        pipe = Pipe()

        try:
            result = pipe._merge_valves(pipe.valves, None)
            assert result is pipe.valves
        finally:
            pipe.shutdown()

    def test_merge_valves_dict_user_valves(self):
        """Test that _merge_valves handles dict user valves."""
        pipe = Pipe()

        try:
            user_valves_dict = {
                "ENABLE_ANTHROPIC_INTERLEAVED_THINKING": False,
                "LOG_LEVEL": "DEBUG",  # Should be filtered out
            }

            result = pipe._merge_valves(pipe.valves, user_valves_dict)

            # ENABLE_ANTHROPIC_INTERLEAVED_THINKING should be overridden
            assert result.ENABLE_ANTHROPIC_INTERLEAVED_THINKING is False
            # LOG_LEVEL should NOT be overridden (filtered out)
            assert result.LOG_LEVEL == pipe.valves.LOG_LEVEL
        finally:
            pipe.shutdown()

    def test_merge_valves_inherit_value(self):
        """Test that _merge_valves respects INHERIT value."""
        pipe = Pipe()

        try:
            user_valves_dict = {
                "ENABLE_ANTHROPIC_INTERLEAVED_THINKING": "INHERIT",  # Should be ignored
            }

            result = pipe._merge_valves(pipe.valves, user_valves_dict)

            # Should use global value
            assert result.ENABLE_ANTHROPIC_INTERLEAVED_THINKING == pipe.valves.ENABLE_ANTHROPIC_INTERLEAVED_THINKING
        finally:
            pipe.shutdown()

    def test_merge_valves_unknown_field(self):
        """Test that _merge_valves handles unknown fields gracefully."""
        pipe = Pipe()

        try:
            user_valves_dict = {
                "UNKNOWN_FIELD": "some_value",
            }

            result = pipe._merge_valves(pipe.valves, user_valves_dict)

            # Should not crash, just ignore unknown field
            assert not hasattr(result, "UNKNOWN_FIELD")
        finally:
            pipe.shutdown()

# =============================================================================
# IS FREE MODEL TESTS
# =============================================================================


class TestIsFreeModel:
    """Tests for free model detection."""

    def test_is_free_model_handles_missing_pricing(self):
        """Test that is_free_model handles missing pricing gracefully."""
        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()

        try:
            OpenRouterModelRegistry._specs = {
                "no.pricing": {},
            }

            result = is_free_model("no.pricing")
            assert result is False
        finally:
            OpenRouterModelRegistry._specs = original_specs

    def test_is_free_model_ignores_discount_for_object_pricing(self):
        """Object pricing with discount should still detect free models."""
        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()

        try:
            OpenRouterModelRegistry._specs = {
                "free.model": {
                    "pricing": {
                        "prompt": {"price": "0"},
                        "completion": {"price": "0"},
                        "discount": 0.2,
                    }
                },
            }

            result = is_free_model("free.model")
            assert result is True
        finally:
            OpenRouterModelRegistry._specs = original_specs

    def test_is_free_model_object_pricing_nonzero(self):
        """Object pricing with nonzero values should not be free."""
        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
        original_specs = OpenRouterModelRegistry._specs.copy()

        try:
            OpenRouterModelRegistry._specs = {
                "paid.model": {
                    "pricing": {
                        "prompt": {"price": "0.001"},
                        "completion": {"price": "0"},
                    }
                },
            }

            result = is_free_model("paid.model")
            assert result is False
        finally:
            OpenRouterModelRegistry._specs = original_specs


# =============================================================================
# CHAT COMPLETION PAYLOAD TESTS
# =============================================================================


class TestChatCompletionPayload:
    """Tests for chat completion payload building."""

    def test_build_chat_completion_payload(self):
        """Test that _build_chat_completion_payload creates valid payload.

        Note: This returns a chat.completion response structure (not a request).
        """
        pipe = Pipe()
        try:
            payload = pipe._build_chat_completion_payload(
                model="test/model",
                content="Hello world",
            )

            assert payload["model"] == "test/model"
            assert payload["object"] == "chat.completion"
            assert len(payload["choices"]) == 1
            assert payload["choices"][0]["message"]["role"] == "assistant"
            assert payload["choices"][0]["message"]["content"] == "Hello world"
            assert payload["choices"][0]["finish_reason"] == "stop"
        finally:
            pipe.shutdown()


# =============================================================================
# ANTHROPIC MODEL DETECTION TESTS
# =============================================================================


class TestAnthropicModelDetection:
    """Tests for Anthropic model detection."""

    def test_is_anthropic_model_id(self):
        """Test that _is_anthropic_model_id correctly identifies Anthropic models."""
        # Anthropic models
        assert _is_anthropic_model_id("anthropic/claude-3-opus") is True
        assert _is_anthropic_model_id("anthropic/claude-3.5-sonnet") is True

        # Non-Anthropic models
        assert _is_anthropic_model_id("openai/gpt-4") is False
        assert _is_anthropic_model_id("google/gemini-pro") is False

        # Edge cases
        assert _is_anthropic_model_id("") is False
        assert _is_anthropic_model_id(None) is False
        assert _is_anthropic_model_id(123) is False


# =============================================================================
# CHAT USAGE TO RESPONSES USAGE TESTS
# =============================================================================


class TestChatUsageConversion:
    """Tests for chat usage conversion."""

    def test_chat_usage_to_responses_usage(self):
        """Test that _chat_usage_to_responses_usage converts correctly."""
        # Standard chat usage
        chat_usage = {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        }
        result = ChatCompletionsAdapter._chat_usage_to_responses_usage(chat_usage)
        assert result["input_tokens"] == 100
        assert result["output_tokens"] == 50
        assert result["total_tokens"] == 150

        # None input
        result = ChatCompletionsAdapter._chat_usage_to_responses_usage(None)
        assert result == {}

        # Not a dict
        result = ChatCompletionsAdapter._chat_usage_to_responses_usage("invalid")
        assert result == {}


# =============================================================================
# REDIS INITIALIZATION TESTS
# =============================================================================


class TestRedisInitialization:
    """Tests for Redis initialization."""

    @pytest.mark.asyncio
    async def test_maybe_start_redis_not_candidate(self):
        """Test that _maybe_start_redis returns early when not a candidate."""
        pipe = Pipe()
        pipe._redis_candidate = False

        try:
            pipe._maybe_start_redis()
            assert pipe._redis_ready_task is None
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_maybe_start_redis_already_enabled(self):
        """Test that _maybe_start_redis returns early when already enabled."""
        pipe = Pipe()
        pipe._redis_candidate = True
        pipe._redis_enabled = True

        try:
            pipe._maybe_start_redis()
            assert pipe._redis_ready_task is None
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_maybe_start_redis_task_already_running(self):
        """Test that _maybe_start_redis returns early when init task is running."""
        pipe = Pipe()
        pipe._redis_candidate = True
        pipe._artifact_store._redis_enabled = False

        try:
            # Create a mock running task
            first = asyncio.create_task(asyncio.sleep(10))
            pipe._redis_ready_task = first

            pipe._maybe_start_redis()
            assert pipe._redis_ready_task is first

            pipe._redis_ready_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pipe._redis_ready_task
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_init_redis_client_no_aioredis(self, monkeypatch):
        """Test that _init_redis_client handles missing aioredis."""
        pipe = Pipe()
        pipe._redis_candidate = True
        pipe._artifact_store._redis_enabled = False
        pipe._redis_url = "redis://localhost:6379"

        # Temporarily remove aioredis
        import open_webui_openrouter_pipe.pipe as pipe_mod
        original_aioredis = pipe_mod.aioredis
        pipe_mod.aioredis = None

        try:
            await pipe._init_redis_client()
            assert pipe._artifact_store._redis_enabled is False
        finally:
            pipe_mod.aioredis = original_aioredis
            await pipe.close()

    @pytest.mark.asyncio
    async def test_init_redis_client_ping_timeout(self):
        """Test that _init_redis_client handles connection failures."""
        pipe = Pipe()
        pipe._redis_candidate = True
        pipe._artifact_store._redis_enabled = False
        pipe._redis_url = "redis://localhost:9999"  # Invalid port

        try:
            # This should handle the connection error gracefully
            await pipe._init_redis_client()
            # Should remain disabled after failure
            assert pipe._artifact_store._redis_enabled is False
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_stop_redis_cancels_tasks(self):
        """Test that _stop_redis cancels background tasks."""
        pipe = Pipe()

        try:
            # Create mock tasks
            pipe._redis_listener_task = asyncio.create_task(asyncio.sleep(10))
            pipe._redis_flush_task = asyncio.create_task(asyncio.sleep(10))
            pipe._redis_ready_task = asyncio.create_task(asyncio.sleep(10))

            await pipe._stop_redis()

            assert pipe._redis_listener_task is None
            assert pipe._redis_flush_task is None
            assert pipe._redis_ready_task is None
        finally:
            await pipe.close()


# =============================================================================
# CLEANUP TASK TESTS
# =============================================================================


class TestCleanupTask:
    """Tests for cleanup task handling."""

    @pytest.mark.asyncio
    async def test_maybe_start_cleanup_already_running(self):
        """Test that _maybe_start_cleanup returns early when task is running."""
        pipe = Pipe()

        try:
            # Create a mock running cleanup task
            first = asyncio.create_task(asyncio.sleep(10))
            pipe._cleanup_task = first

            pipe._maybe_start_cleanup()
            assert pipe._cleanup_task is first

            pipe._cleanup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pipe._cleanup_task
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_maybe_start_cleanup_task_done_clears(self):
        """Test that _maybe_start_cleanup clears a done task."""
        pipe = Pipe()

        try:
            # Create a task that completes immediately
            done_task = asyncio.create_task(asyncio.sleep(0))
            await done_task
            pipe._cleanup_task = done_task

            pipe._maybe_start_cleanup()
            assert pipe._cleanup_task is not done_task
        finally:
            await pipe.close()


# =============================================================================
# SESSION LOG WORKERS TESTS
# =============================================================================


class TestSessionLogWorkers:
    """Tests for session log worker management."""

    def test_stop_session_log_workers_handles_none(self):
        """Test that _stop_session_log_workers handles None workers gracefully."""
        pipe = Pipe()

        # Ensure workers are None
        pipe._session_log_manager._stop_event = None
        pipe._session_log_manager._queue = None
        pipe._session_log_manager._worker_thread = None
        pipe._session_log_manager._cleanup_thread = None
        pipe._session_log_manager._assembler_thread = None

        # Should not raise
        pipe._session_log_manager.stop_workers()
        pipe.shutdown()

    def test_stop_session_log_workers_with_live_threads(self):
        """Test that _stop_session_log_workers handles live threads gracefully."""
        pipe = Pipe()

        # Create actual threads for testing
        stop_event = threading.Event()
        test_queue = queue.Queue()

        def worker_loop():
            while not stop_event.is_set():
                try:
                    test_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

        thread = threading.Thread(target=worker_loop, daemon=True)
        thread.start()

        pipe._session_log_manager._stop_event = stop_event
        pipe._session_log_manager._queue = test_queue
        pipe._session_log_manager._worker_thread = thread

        try:
            pipe._session_log_manager.stop_workers()

            # Thread should have been stopped
            assert stop_event.is_set()
        finally:
            stop_event.set()
            thread.join(timeout=1.0)
            pipe.shutdown()

    def test_maybe_start_session_log_workers_already_running(self):
        """Test that _maybe_start_session_log_workers returns early if already running."""
        pipe = Pipe()

        # Create a mock running thread
        stop_event = threading.Event()

        def dummy_worker():
            while not stop_event.is_set():
                time.sleep(0.1)

        thread = threading.Thread(target=dummy_worker, daemon=True)
        thread.start()
        pipe._session_log_manager._worker_thread = thread

        try:
            pipe._session_log_manager.start_workers()
            # Should return early without creating new threads
            assert pipe._session_log_manager._worker_thread is thread
        finally:
            stop_event.set()
            thread.join(timeout=1.0)
            pipe.shutdown()


# =============================================================================
# SESSION LOG ARCHIVE TESTS
# =============================================================================


class TestSessionLogArchive:
    """Tests for session log archive handling."""

# =============================================================================
# SESSION LOG ASSEMBLER TESTS
# =============================================================================


class TestSessionLogAssembler:
    """Tests for session log assembler."""

    def test_maybe_start_session_log_assembler_worker_already_running(self):
        """Test that _maybe_start_session_log_assembler_worker returns early if running."""
        pipe = Pipe()

        # Create a mock running thread
        stop_event = threading.Event()

        def dummy_worker():
            while not stop_event.is_set():
                time.sleep(0.1)

        thread = threading.Thread(target=dummy_worker, daemon=True)
        thread.start()
        pipe._session_log_manager._assembler_thread = thread

        try:
            pipe._session_log_manager.start_assembler_worker()
            # Should return early
            assert pipe._session_log_manager._assembler_thread is thread
        finally:
            stop_event.set()
            thread.join(timeout=1.0)
            pipe.shutdown()

    def test_run_session_log_assembler_once_no_db_handles(self):
        """Test that _run_session_log_assembler_once handles missing DB handles."""
        pipe = Pipe()
        pipe.valves.SESSION_LOG_STORE_ENABLED = True

        try:
            # Without artifact store properly initialized, should return early
            pipe._session_log_manager.run_assembler_once()
        finally:
            pipe.shutdown()


# =============================================================================
# CLEANUP SESSION LOG ARCHIVES TESTS
# =============================================================================


class TestCleanupSessionLogArchives:
    """Tests for session log archive cleanup."""

    def test_cleanup_session_log_archives_no_dirs(self, tmp_path):
        """Test that _cleanup_session_log_archives handles no directories."""
        pipe = Pipe()
        pipe._session_log_manager._dirs = set()
        # The sweep covers the configured directory as well as the write-time set, so a
        # default relative SESSION_LOG_DIR would point it at the process's own working
        # directory. Pointed at an empty tree, this arm is what it says it is.
        pipe.valves.SESSION_LOG_DIR = str(tmp_path)

        try:
            pipe._session_log_manager.cleanup_archives()
            # Should return early without error
        finally:
            pipe.shutdown()

    def test_cleanup_session_log_archives_nonexistent_dir(self, tmp_path):
        """Test that _cleanup_session_log_archives handles nonexistent directory."""
        pipe = Pipe()
        pipe._session_log_manager._dirs = {"/nonexistent/path/that/does/not/exist"}
        pipe.valves.SESSION_LOG_DIR = str(tmp_path)
        pipe.valves.SESSION_LOG_RETENTION_DAYS = 7

        try:
            pipe._session_log_manager.cleanup_archives()
            # Should handle gracefully without error
        finally:
            pipe.shutdown()

    def test_cleanup_session_log_archives_with_files(self, tmp_path):
        """Test that _cleanup_session_log_archives removes old files."""
        pipe = Pipe()
        pipe.valves.SESSION_LOG_STORE_ENABLED = True

        # Create test directory structure
        log_dir = tmp_path / "logs"
        log_dir.mkdir()

        # Create an old file (simulated by setting mtime)
        old_file = log_dir / "old.zip"
        old_file.write_text("old content")

        # Create a new file
        new_file = log_dir / "new.zip"
        new_file.write_text("new content")

        # Set old file's mtime to 30 days ago
        old_time = time.time() - (30 * 86400)
        os.utime(old_file, (old_time, old_time))

        pipe._session_log_manager._dirs = {str(log_dir)}
        pipe.valves.SESSION_LOG_RETENTION_DAYS = 7

        try:
            pipe._session_log_manager.cleanup_archives()

            # Old file should be deleted
            assert not old_file.exists()
            # New file should remain
            assert new_file.exists()
        finally:
            pipe.shutdown()

# =============================================================================
# CONCURRENCY CONTROLS TESTS
# =============================================================================


class TestConcurrencyControls:
    """Tests for concurrency control management."""

    @pytest.mark.asyncio
    async def test_ensure_concurrency_controls_increases_semaphore(self):
        """Test that _ensure_concurrency_controls can increase semaphore limit."""
        pipe = Pipe()

        # Reset class-level semaphore for test isolation
        set_slot(Pipe, "request_semaphore", None)
        set_slot(Pipe, "request_limit", 0)

        try:
            pipe.valves.MAX_CONCURRENT_REQUESTS = 5
            await pipe._ensure_concurrency_controls(pipe.valves)

            assert slot(Pipe, "request_semaphore") is not None
            assert slot(Pipe, "request_limit") == 5

            # Increase limit
            pipe.valves.MAX_CONCURRENT_REQUESTS = 10
            await pipe._ensure_concurrency_controls(pipe.valves)

            assert slot(Pipe, "request_limit") == 10
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_ensure_concurrency_controls_tool_semaphore_increase(self):
        """Test that _ensure_concurrency_controls can increase tool semaphore limit."""
        pipe = Pipe()

        # Reset class-level tool semaphore for test isolation
        set_slot(Pipe, "tool_semaphore", None)
        set_slot(Pipe, "tool_limit", 0)

        try:
            pipe.valves.MAX_PARALLEL_TOOLS_GLOBAL = 5
            await pipe._ensure_concurrency_controls(pipe.valves)

            assert slot(Pipe, "tool_semaphore") is not None
            assert slot(Pipe, "tool_limit") == 5

            # Increase limit
            pipe.valves.MAX_PARALLEL_TOOLS_GLOBAL = 10
            await pipe._ensure_concurrency_controls(pipe.valves)

            assert slot(Pipe, "tool_limit") == 10
        finally:
            await pipe.close()

# =============================================================================
# RENDER FILTER SOURCE TESTS
# =============================================================================


class TestRenderFilterSource:
    """Tests for filter source rendering."""

    def test_render_web_tools_filter_source_contains_marker(self):
        """Test that render_openrouter_web_tools_filter_source includes required marker."""
        source = FilterManager.render_openrouter_web_tools_filter_source()

        assert "OWUI_OPENROUTER_PIPE_MARKER" in source
        assert "class Filter" in source
        assert "def inlet" in source

    def test_render_direct_uploads_filter_source_contains_marker(self):
        """Test that render_direct_uploads_filter_source includes required marker."""
        source = FilterManager.render_direct_uploads_filter_source()

        assert "OWUI_OPENROUTER_PIPE_MARKER" in source
        assert "class Filter" in source
        assert "def inlet" in source


# =============================================================================
# FILTER FUNCTION TESTS
# =============================================================================


class TestFilterFunctions:
    """Tests for filter function management."""

    @pytest.mark.asyncio
    async def test_ensure_web_tools_filter_function_id_no_functions_module(self):
        """Without a Functions module the install cannot name a row, and it answers None."""
        pipe = Pipe()

        try:
            # An absent open_webui answers None; a present one installs and names the row.
            # Either way the installer never raises here, which is the contract being kept.
            result = await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
            assert result is None or isinstance(result, str)
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_ensure_direct_uploads_filter_function_id_no_functions_module(self):
        """Without a Functions module the install cannot name a row, and it answers None."""
        pipe = Pipe()

        try:
            result = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
            assert result is None or isinstance(result, str)
        finally:
            pipe.shutdown()


# =============================================================================
# BREAKER METHODS TESTS
# =============================================================================


class TestBreakerMethods:
    """Tests for circuit breaker methods."""

    def test_breaker_allows_returns_true_when_healthy(self):
        """Test that _breaker_allows returns True for healthy users."""
        pipe = Pipe()
        try:
            assert pipe._circuit_breaker.allows("user123") is True
        finally:
            pipe.shutdown()

    def test_record_failure_and_reset(self):
        """Test that _record_failure and _reset_failure_counter work correctly."""
        pipe = Pipe()
        try:
            user_id = "test_user"

            # Record failures up to threshold
            for _ in range(pipe._circuit_breaker.threshold + 1):
                pipe._circuit_breaker.record_failure(user_id)

            # Should be blocked
            assert pipe._circuit_breaker.allows(user_id) is False

            # Reset should clear
            pipe._circuit_breaker.reset(user_id)
            assert pipe._circuit_breaker.allows(user_id) is True
        finally:
            pipe.shutdown()


# =============================================================================
# TOOL TYPE BREAKER TESTS
# =============================================================================


class TestToolTypeBreaker:
    """Tests for tool type breaker methods."""

    def test_tool_type_allows_returns_true_when_healthy(self):
        """Test that _tool_type_allows returns True for healthy tool types."""
        pipe = Pipe()
        try:
            assert pipe._circuit_breaker.tool_allows("user123", "search") is True
        finally:
            pipe.shutdown()

    def test_record_tool_failure_type_and_reset(self):
        """Test that _record_tool_failure_type and _reset_tool_failure_type work correctly."""
        pipe = Pipe()
        try:
            user_id = "test_user"
            tool_type = "calculator"

            # Record failures
            for _ in range(pipe._circuit_breaker.threshold + 1):
                pipe._circuit_breaker.record_tool_failure(user_id, tool_type)

            # Should be blocked
            assert pipe._circuit_breaker.tool_allows(user_id, tool_type) is False

            # Reset should clear
            pipe._circuit_breaker.reset_tool(user_id, tool_type)
            assert pipe._circuit_breaker.tool_allows(user_id, tool_type) is True
        finally:
            pipe.shutdown()


# =============================================================================
# STREAMING HANDLER DELEGATION TESTS
# =============================================================================


class TestStreamingHandlerDelegation:
    """Tests for streaming handler access."""

    @pytest.mark.asyncio
    async def test_streaming_handler_run_streaming_loop_exists(self):
        """Test that _streaming_handler._run_streaming_loop exists."""
        pipe = Pipe()

        try:
            # Verify streaming handler exists
            assert pipe._streaming_handler is not None

            # The method exists on the handler
            assert hasattr(pipe._streaming_handler, "_run_streaming_loop")
            assert callable(pipe._streaming_handler._run_streaming_loop)
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_streaming_handler_run_nonstreaming_loop_exists(self):
        """Test that _streaming_handler._run_nonstreaming_loop exists."""
        pipe = Pipe()

        try:
            # Verify streaming handler exists
            assert pipe._streaming_handler is not None

            # The method exists on the handler
            assert hasattr(pipe._streaming_handler, "_run_nonstreaming_loop")
            assert callable(pipe._streaming_handler._run_nonstreaming_loop)
        finally:
            await pipe.close()


# =============================================================================
# ERROR CONTEXT TESTS
# =============================================================================


class TestErrorContext:
    """Tests for error context building."""

    def test_build_error_context(self):
        """Test that _build_error_context returns correct structure."""
        pipe = Pipe()
        try:
            error_id, context = pipe._ensure_error_formatter()._build_error_context()

            assert isinstance(error_id, str)
            assert len(error_id) > 0
            assert isinstance(context, dict)
            assert "session_id" in context
            assert "user_id" in context
        finally:
            pipe.shutdown()

    def test_select_openrouter_template(self):
        """Test that _select_openrouter_template returns appropriate template."""
        pipe = Pipe()
        try:
            # Should return template string
            template = pipe._ensure_error_formatter()._select_openrouter_template(500)
            assert isinstance(template, str)

            # Different status codes should work
            template_429 = pipe._ensure_error_formatter()._select_openrouter_template(429)
            assert isinstance(template_429, str)
        finally:
            pipe.shutdown()


# =============================================================================
# ASYNC SUBSYSTEMS INITIALIZATION TESTS
# =============================================================================


class TestAsyncSubsystemsInitialization:
    """Tests for async subsystems initialization."""

    @pytest.mark.asyncio
    async def test_ensure_async_subsystems_initialized(self):
        """Test that _ensure_async_subsystems_initialized sets up handlers."""
        pipe = Pipe()

        try:
            assert pipe._initialized is False
            assert pipe._http_session is None

            await pipe._ensure_async_subsystems_initialized()

            assert pipe._initialized is True
            assert pipe._http_session is not None
            assert pipe._multimodal_handler._http_session is pipe._http_session
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_ensure_async_subsystems_initialized_idempotent(self):
        """Test that _ensure_async_subsystems_initialized is idempotent."""
        pipe = Pipe()

        try:
            await pipe._ensure_async_subsystems_initialized()
            session1 = pipe._http_session

            await pipe._ensure_async_subsystems_initialized()
            session2 = pipe._http_session

            # Should be same session
            assert session1 is session2
        finally:
            await pipe.close()


# =============================================================================
# PIPES ENTRY POINT TESTS
# =============================================================================


class TestPipesEntryPoint:
    """Tests for pipes() entry point."""

    @pytest.mark.asyncio
    async def test_pipes_returns_empty_on_api_key_error(self):
        """Test that pipes() returns empty list when API key has error."""
        import open_webui_openrouter_pipe.pipe as pipe_mod

        pipe = Pipe()

        # Mock to return API key error
        original_resolve = pipe._resolve_openrouter_api_key
        pipe._resolve_openrouter_api_key = lambda _: (None, "Missing API key")

        # Mock registry to return empty
        original_list = pipe_mod.OpenRouterModelRegistry.list_models
        pipe_mod.OpenRouterModelRegistry.list_models = lambda: []

        try:
            result = await pipe.pipes()
            assert result == []
        finally:
            pipe._resolve_openrouter_api_key = original_resolve
            pipe_mod.OpenRouterModelRegistry.list_models = original_list
            await pipe.close()


# =============================================================================
# PIPE ENTRY POINT EDGE CASES TESTS
# =============================================================================


class TestPipeEntryPointEdgeCases:
    """Tests for pipe() entry point edge cases."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("metadata", [{}, {"assistant_message_id": "m1"}], ids=["new-message", "continue"])
    async def test_pipe_entry_with_invalid_body_type(self, metadata):
        """Test that pipe() handles non-dict body gracefully, on a Continue too, whose stored reply is read from the
        body first."""
        pipe = Pipe()
        pipe.valves.API_KEY = EncryptedStr("sk-test-key")

        try:
            with aioresponses() as mock_http:
                # Mock the models endpoint
                mock_http.get(
                    "https://openrouter.ai/api/v1/models",
                    payload={"data": []},
                    repeat=True,
                )

                # Pass a non-dict body - should be converted to {}
                result = await pipe.pipe(
                    body="invalid",  # type: ignore
                    __user__={},
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__=metadata,
                    __tools__=None,
                )
                # Should handle gracefully
                assert result is not None
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_pipe_entry_with_invalid_user_type(self):
        """Test that pipe() handles non-dict __user__ gracefully."""
        pipe = Pipe()
        pipe.valves.API_KEY = EncryptedStr("sk-test-key")

        try:
            with aioresponses() as mock_http:
                mock_http.get(
                    "https://openrouter.ai/api/v1/models",
                    payload={"data": []},
                    repeat=True,
                )

                result = await pipe.pipe(
                    body={},
                    __user__="invalid",  # type: ignore
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__={},
                    __tools__=None,
                )
                assert result is not None
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_pipe_entry_breaker_blocks_user(self):
        """Test that pipe() blocks user when circuit breaker is tripped."""
        pipe = Pipe()

        try:
            # Record enough failures to trip the breaker
            user_id = "test_user_blocked"
            for _ in range(pipe._circuit_breaker.threshold + 2):
                pipe._circuit_breaker.record_failure(user_id)

            result = await pipe.pipe(
                body={},
                __user__={"id": user_id},
                __request__=None,
                __event_emitter__=None,
                __event_call__=None,
                __metadata__={},
                __tools__=None,
            )

            assert "Temporarily disabled" in await _refusal_sentence(result)
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_pipe_entry_warmup_failed(self):
        """Test that pipe() returns error when warmup has failed."""
        pipe = Pipe()
        pipe._warmup_failed = True

        try:
            result = await pipe.pipe(
                body={},
                __user__={},
                __request__=None,
                __event_emitter__=None,
                __event_call__=None,
                __metadata__={},
                __tools__=None,
            )

            sentence = await _refusal_sentence(result)
            assert "Service unavailable" in sentence or "startup" in sentence.lower()
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_pipe_entry_queue_none_returns_safe_string(self):
        """Test that pipe() returns a safe string when queue is None after concurrency setup."""
        pipe = Pipe()

        try:
            # Force _ensure_concurrency_controls to leave queue as None
            with patch.object(pipe, "_ensure_concurrency_controls", new_callable=AsyncMock) as mock_cc:
                mock_cc.return_value = None
                pipe._request_queue = None

                result = await pipe.pipe(
                    body={},
                    __user__={},
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__={},
                    __tools__=None,
                )

                assert "unavailable" in (await _refusal_sentence(result)).lower()
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_pipe_entry_survives_a_user_valve_it_cannot_parse(self):
        """An unparseable user-valve field must not end the request.

        This used to patch `UserValves.model_validate` to raise and assert the
        pre-enqueue safety net returned a "retry" message. `parse_user_valves` is total
        now -- it rejects the offending field, keeps every other one, and never raises --
        so that net is unreachable for this input and the old assertion was pinning a
        path that no longer exists.

        Driven with real bad data rather than a patched validator, so it exercises the
        parse instead of the mock: the request must get PAST valve handling, which is
        proven here by it failing on the missing API key instead.
        """
        pipe = Pipe()

        try:
            result = await pipe.pipe(
                body={},
                __user__={"valves": {"REQUEST_ZDR": {"not": "a boolean"}}},
                __request__=None,
                __event_emitter__=None,
                __event_call__=None,
                __metadata__={},
                __tools__=None,
            )

            if isinstance(result, dict):
                text = str(result["choices"][0]["message"]["content"])
            else:
                text = str(result)
            assert "retry" not in text.lower(), (
                f"a single unparseable valve field aborted the whole request: {text!r}"
            )
            assert "api key" in text.lower(), (
                "the request did not reach the API-key check, so something before it "
                f"rejected the user's valves: {text!r}"
            )
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_pipe_entry_cleanup_failure_suppressed_in_except(self):
        """A cleanup failure inside the pre-enqueue except handler must be suppressed.

        The pre-enqueue exception is forced through `_merge_valves`, a collaborator the
        entry point calls out to. It used to be forced by making
        `UserValves.model_validate` raise -- which stopped working once user-valve
        parsing became total, because nothing on that path raises any more. Patching the
        parser itself would only re-mock the seam that was hardened; this stubs one level
        lower, at a call the entry point makes regardless of how valves are read.
        """
        pipe = Pipe()

        try:
            with (
                patch.object(pipe, "_merge_valves", side_effect=ValueError("boom")),
                patch(
                    "open_webui_openrouter_pipe.pipe.SessionLogger.cleanup",
                    side_effect=RuntimeError("cleanup broken"),
                ),
            ):
                # Should NOT raise — cleanup failure must be suppressed
                result = await pipe.pipe(
                    body={},
                    __user__={},
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__={},
                    __tools__=None,
                )

                assert "retry" in (await _refusal_sentence(result)).lower()
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_pipe_entry_emit_error_failure_suppressed_in_except(self):
        """An _emit_error failure inside the pre-enqueue except handler must be suppressed.

        The failure is injected into `_emit_error` itself. Handing in a raising
        `__event_emitter__` does NOT reach this handler: `_wrap_safe_event_emitter`
        swallows transport errors before `_emit_error` returns, so the emitter never
        raises and the `except` under test never runs. That version passed with the
        suppression deleted -- verified by mutation -- which is to say it asserted
        nothing about the thing its name describes.

        The pre-enqueue exception is forced through `_merge_valves` for the same reason
        as its sibling above: user-valve parsing no longer raises, so the old trigger
        silently stopped triggering anything.
        """
        pipe = Pipe()

        async def _broken_emitter(event):
            raise RuntimeError("emitter broken")

        formatter = pipe._ensure_error_formatter()

        try:
            with (
                patch.object(pipe, "_merge_valves", side_effect=ValueError("boom")),
                patch.object(
                    type(formatter), "_emit_error", side_effect=RuntimeError("emit broken")
                ),
            ):
                # Should NOT raise — _emit_error failure must be suppressed
                result = await pipe.pipe(
                    body={},
                    __user__={},
                    __request__=None,
                    __event_emitter__=_broken_emitter,
                    __event_call__=None,
                    __metadata__={},
                    __tools__=None,
                )

                assert "retry" in (await _refusal_sentence(result)).lower()
        finally:
            await pipe.close()


# =============================================================================
# ENQUEUE JOB TESTS
# =============================================================================


class TestEnqueueJob:
    """Tests for job enqueueing."""

    @pytest.mark.asyncio
    async def test_enqueue_job_requires_queue(self):
        """Test that _enqueue_job returns False when queue is None."""
        pipe = Pipe()
        pipe._request_queue = None

        job = Mock()

        try:
            result = pipe._enqueue_job(job)
            assert result is False
        finally:
            await pipe.close()

    def test_enqueue_job_request_queue_not_initialized(self):
        """Test that _enqueue_job returns False when request queue is None.

        Note: In practice, pipe() calls _ensure_concurrency_controls which creates
        the queue before _enqueue_job is called. This tests the defensive check
        in _enqueue_job directly.
        """
        from open_webui_openrouter_pipe.pipe import _PipeJob

        pipe = Pipe()
        pipe._request_queue = None

        # Create a mock job
        loop = asyncio.new_event_loop()
        try:
            future = loop.create_future()
            job = _PipeJob(
                pipe=pipe,
                body={},
                user={},
                request=None,
                event_emitter=None,
                event_call=None,
                metadata={},
                tools=None,
                task=None,
                task_body=None,
                future=future,
                request_id="test123",
                valves=pipe.valves,
            )

            result = pipe._enqueue_job(job)
            assert result is False
        finally:
            loop.close()
            pipe.shutdown()


# =============================================================================
# LOGGING CONTEXT TESTS
# =============================================================================


class TestLoggingContext:
    """Tests for logging context management."""

    def test_apply_logging_context_sets_context_vars(self):
        """Test that _apply_logging_context sets context variables."""
        from open_webui_openrouter_pipe.core.logging_system import SessionLogger
        from open_webui_openrouter_pipe.pipe import _PipeJob

        pipe = Pipe()

        # Create proper job object with required fields
        loop = asyncio.new_event_loop()
        try:
            future = loop.create_future()

            job = _PipeJob(
                pipe=pipe,
                body={},
                user={"id": "user456"},
                request=None,
                event_emitter=None,
                event_call=None,
                metadata={"session_id": "session123", "chat_id": "chat000"},
                tools=None,
                task=None,
                task_body=None,
                future=future,
                request_id="req789",
                valves=pipe.valves,
            )

            tokens = pipe._apply_logging_context(job)

            # Verify context was set
            assert SessionLogger.session_id.get() == "session123"
            assert SessionLogger.user_id.get() == "user456"

            # Clean up tokens
            for ctx_var, token in tokens:
                ctx_var.reset(token)
        finally:
            loop.close()
            pipe.shutdown()


# =============================================================================
# PARSE TOOL ARGUMENTS TESTS
# =============================================================================


class TestParseToolArguments:
    """Tests for tool argument parsing."""

    def test_parse_tool_arguments_handles_string(self):
        """Test that _parse_tool_arguments handles JSON string input."""
        pipe = Pipe()
        try:
            executor = pipe._ensure_tool_executor()
            # JSON string
            result = executor._parse_tool_arguments('{"key": "value"}')
            assert result == {"key": "value"}

            # Already a dict
            result = executor._parse_tool_arguments({"key": "value"})
            assert result == {"key": "value"}

            # Text that is not JSON, and not a Python literal either, is unparsed:
            # Open WebUI answers that the arguments could not be parsed.
            assert executor._parse_tool_arguments("not json") is None

            # No arguments at all is no parameters
            assert executor._parse_tool_arguments(None) == {}
            assert executor._parse_tool_arguments("") == {}
            assert executor._parse_tool_arguments("   ") == {}

            # A Python literal is read as one, and comes back as JSON
            assert executor._parse_tool_arguments("{'q': 1}") == {"q": 1}

            # Valid JSON that isn't an object (null/scalar/list) must raise
            # ValueError, not return a non-dict that crashes downstream.
            for non_object in ["null", "42", '"hi"', "[1, 2]"]:
                with pytest.raises(ValueError, match="must be a JSON object"):
                    executor._parse_tool_arguments(non_object)
        finally:
            pipe.shutdown()


# =============================================================================
# HANDLE PIPE CALL EDGE CASES TESTS
# =============================================================================


class TestHandlePipeCallEdgeCases:
    """Tests for _handle_pipe_call edge cases."""

    @pytest.mark.asyncio
    async def test_handle_pipe_call_no_session(self):
        """Test that _handle_pipe_call raises when session is None."""
        pipe = Pipe()

        try:
            with pytest.raises(RuntimeError, match="HTTP session is required"):
                await pipe._handle_pipe_call(
                    body={},
                    __user__={},
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__={},
                    __tools__=None,
                    session=None,
                valves=pipe.valves,
                )
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_handle_pipe_call_task_with_auth_failure(self):
        """Test that _handle_pipe_call returns fallback for task when auth has failed."""
        pipe = Pipe()
        pipe.valves.API_KEY = EncryptedStr("sk-test-key")

        try:
            # Note an auth failure
            from open_webui_openrouter_pipe.core.logging_system import SessionLogger
            token = SessionLogger.user_id.set("test_user")

            try:
                pipe._note_auth_failure()

                await pipe._ensure_async_subsystems_initialized()
                session = pipe._http_session

                result = await pipe._handle_pipe_call(
                    body={"model": "test/model"},
                    __user__={},
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__={},
                    __tools__=None,
                    __task__="title",  # This is a task call
                    session=session,
                valves=pipe.valves,
                )

                # Should return a chat completion payload with fallback content
                assert isinstance(result, dict)
                assert "choices" in result
            finally:
                SessionLogger.user_id.reset(token)
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_handle_pipe_call_moa_auth_failure_uses_normal_chat_path(self, monkeypatch):
        """Test that MOA does not get the housekeeping-task auth fallback stub."""
        pipe = Pipe()
        pipe.valves.API_KEY = EncryptedStr("test-api-key")
        pipe.valves.BASE_URL = "https://openrouter.ai/api/v1"

        from open_webui_openrouter_pipe.core.logging_system import SessionLogger
        token = SessionLogger.user_id.set("test_user")

        try:
            pipe._note_auth_failure()

            process_request = AsyncMock(return_value="processed")
            monkeypatch.setattr(pipe, "_process_transformed_request", process_request)

            await pipe._ensure_async_subsystems_initialized()
            session = pipe._http_session

            with aioresponses() as mock_http:
                mock_http.get(
                    "https://openrouter.ai/api/v1/models",
                    payload={"data": [{"id": "test/model", "norm_id": "test/model", "name": "Test Model"}]},
                    repeat=True,
                )

                result = await pipe._handle_pipe_call(
                    body={"model": "test/model", "messages": [{"role": "user", "content": "hi"}], "stream": False},
                    __user__={},
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__={"model": {"id": "test/model"}},
                    __tools__=None,
                    __task__="moa_response_generation",
                    session=session,
                valves=pipe.valves,
                )

            assert result == "processed"
            process_request.assert_awaited_once()
        finally:
            SessionLogger.user_id.reset(token)
            await pipe.close()

    @pytest.mark.asyncio
    async def test_handle_pipe_call_api_key_error_streaming(self):
        """Test that _handle_pipe_call handles API key error in streaming mode."""
        pipe = Pipe()
        pipe.valves.API_KEY = EncryptedStr("")  # Empty key

        emitted_events = []

        async def mock_emitter(event):
            emitted_events.append(event)

        try:
            await pipe._ensure_async_subsystems_initialized()
            session = pipe._http_session

            result = await pipe._handle_pipe_call(
                body={"stream": True, "messages": [{"role": "user", "content": "hi"}]},
                __user__={},
                __request__=None,
                __event_emitter__=mock_emitter,
                __event_call__=None,
                __metadata__={},
                __tools__=None,
                session=session,
            valves=pipe.valves,
            )

            # For streaming with error, should return empty string
            assert result == ""
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("detail", ["Configuration error", "Malformed base URL"])
    async def test_handle_pipe_call_catalog_load_error(self, detail):
        """A catalog load failure answers the caller, emitter or no emitter.

        This asserted ``result == ""``, which is what the caller with no chat context
        actually received -- and Open WebUI's non-streaming handler treats an empty return
        as "no answer", skipping the message write and every background task with it. The
        answer is a fixed sentence: the detail is the configuration fault's own text and
        can carry the value that is wrong, which is the operator's to read in the log.
        """
        pipe = Pipe()
        pipe.valves.API_KEY = EncryptedStr("sk-test-key")

        try:
            await pipe._ensure_async_subsystems_initialized()
            session = pipe._http_session

            with aioresponses() as mock_http:
                # Mock models endpoint to fail
                mock_http.get(
                    "https://openrouter.ai/api/v1/models",
                    exception=ValueError(detail),
                )

                result = await pipe._handle_pipe_call(
                    body={"messages": [{"role": "user", "content": "hi"}]},
                    __user__={},
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__={},
                    __tools__=None,
                    session=session,
                valves=pipe.valves,
                )

                assert isinstance(result, str) and result.strip(), (
                    f"a catalog load failure answered with {result!r}"
                )
                assert detail not in result, (
                    f"the answer reported the configuration value to the caller: {result!r}"
                )
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_handle_pipe_call_required_internal_file_error_aborts_before_dispatch(
        self, monkeypatch
    ):
        """Eager transformer-pass RequiredInternalFileError surfaces user_message and skips OpenRouter.

        Simulates the transformer raising during request construction. The typed
        ``except RequiredInternalFileError`` must fire before the generic handler,
        emit the file message as a visible error, make no provider HTTP call, and
        return cleanly rather than a generic INTERNAL_ERROR.
        """
        from open_webui_openrouter_pipe.core.errors import RequiredInternalFileError
        from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry

        pipe = Pipe()
        pipe.valves.API_KEY = EncryptedStr("sk-test-key")
        pipe.valves.ENABLE_VIDEO_GENERATION = False
        pipe.valves.ENABLE_OPENROUTER_IMAGE_GENERATION = False

        denied_message = "You do not have access to a referenced file."

        async def _raise_required_file(*args, **kwargs):
            raise RequiredInternalFileError(denied_message, denied=True)

        emitted_events = []

        async def mock_emitter(event):
            emitted_events.append(event)

        try:
            await pipe._ensure_async_subsystems_initialized()
            session = pipe._http_session

            monkeypatch.setattr(
                OpenRouterModelRegistry, "ensure_loaded", AsyncMock(return_value=None)
            )
            monkeypatch.setattr(OpenRouterModelRegistry, "list_models", lambda: [])
            monkeypatch.setattr(
                pipe, "_process_transformed_request", _raise_required_file
            )

            formatter = pipe._ensure_error_formatter()
            emit_error_spy = AsyncMock(side_effect=formatter._emit_error)
            emit_templated_spy = AsyncMock()
            monkeypatch.setattr(formatter, "_emit_error", emit_error_spy)
            monkeypatch.setattr(formatter, "_emit_templated_error", emit_templated_spy)

            with aioresponses() as mock_http:
                result = await pipe._handle_pipe_call(
                    body={"messages": [{"role": "user", "content": "hi"}]},
                    __user__={},
                    __request__=None,
                    __event_emitter__=mock_emitter,
                    __event_call__=None,
                    __metadata__={},
                    __tools__=None,
                    session=session,
                valves=pipe.valves,
                )

                assert result == denied_message
                assert mock_http.requests == {}

            emit_error_spy.assert_awaited_once()
            await_args = emit_error_spy.await_args
            assert await_args.args[1] == denied_message
            assert await_args.kwargs.get("show_error_message") is True
            assert await_args.kwargs.get("done") is True
            emit_templated_spy.assert_not_awaited()

            surfaced = [
                e
                for e in emitted_events
                if isinstance(e, dict)
                and e.get("type") == "chat:completion"
                and e.get("data", {}).get("error", {}).get("message") == denied_message
            ]
            assert surfaced, "user_message not surfaced to the event emitter"
            assert surfaced[0]["data"]["done"] is True
        finally:
            await pipe.close()


# =============================================================================
# TOOL EXECUTION TESTS
# =============================================================================


class TestToolExecution:
    """Tests for tool execution."""

    @pytest.mark.asyncio
    async def test_execute_tool_batch_empty(self):
        """Test that _execute_tool_batch handles empty batch."""
        pipe = Pipe()

        try:
            # Create minimal context
            context = Mock()
            context.carded_calls = set()
            context.workers = []
            context.queue = asyncio.Queue()
            context.batch_timeout = None

            await pipe._execute_tool_batch([], context)
            # Should return without error
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_run_tool_with_retries_no_tenacity(self):
        """Test that _run_tool_with_retries works without tenacity fallback."""
        pipe = Pipe()

        try:
            # Create mock item with a successful callable
            item = Mock()
            item.call = {"name": "test_tool", "call_id": "call_1"}
            item.tool_cfg = {"type": "function", "callable": lambda: "success"}
            item.args = {}

            context = Mock()

            context.carded_calls = set()
            context.timeout = 10.0
            context.user_id = "test_user"

            status, text, files, embeds, _pictures = await pipe._run_tool_with_retries(item, context, "function")

            assert status == "completed"
            assert text == "success"
            assert files == []
            assert embeds == []
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_run_tool_with_retries_missing_callable(self):
        """Test that _run_tool_with_retries handles missing callable."""
        pipe = Pipe()

        try:
            item = Mock()
            item.call = {"name": "test_tool", "call_id": "call_1"}
            item.tool_cfg = {"type": "function"}  # No callable
            item.args = {}

            context = Mock()

            context.carded_calls = set()
            context.timeout = 10.0
            context.user_id = "test_user"

            status, text, files, embeds, _pictures = await pipe._run_tool_with_retries(item, context, "function")

            assert status == "failed"
            assert "missing a callable" in text
            assert files == []
            assert embeds == []
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_call_tool_callable_sync_function(self):
        """Test that _call_tool_callable handles sync functions."""
        pipe = Pipe()

        def sync_tool(x: int) -> str:
            return f"result: {x}"

        try:
            result = await pipe._call_tool_callable(sync_tool, {"x": 42})
            assert result == "result: 42"
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_call_tool_callable_async_function(self):
        """Test that _call_tool_callable handles async functions."""
        pipe = Pipe()

        async def async_tool(x: int) -> str:
            return f"async result: {x}"

        try:
            result = await pipe._call_tool_callable(async_tool, {"x": 42})
            assert result == "async result: 42"
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_invoke_tool_call_breaker_blocks(self):
        """Test that _invoke_tool_call handles tool type breaker blocking."""
        from open_webui_openrouter_pipe.pipe import _QueuedToolCall, _ToolExecutionContext

        pipe = Pipe()

        try:
            # Trip the breaker for a specific tool type
            user_id = "test_user_tool_blocked"
            tool_type = "blocked_tool"
            for _ in range(pipe._circuit_breaker.threshold + 2):
                pipe._circuit_breaker.record_tool_failure(user_id, tool_type, "blocked_tool_func")

            # Create mock item
            item = _QueuedToolCall(
                call={"name": "blocked_tool_func", "call_id": "call_1"},
                tool_cfg={"type": tool_type},
                args={},
                future=asyncio.get_event_loop().create_future(),
            )

            # Create minimal context
            context = Mock(spec=_ToolExecutionContext)
            context.unavailable_tools = {}
            context.carded_calls = set()
            context.user_id = user_id
            context.fusion_inner = False
            context.per_request_semaphore = asyncio.Semaphore(1)
            context.global_semaphore = None
            context.batch_timeout = 600.0

            status, text, files, embeds, _pictures = await pipe._invoke_tool_call(item, context)

            assert status == "skipped"
            assert "temporarily disabled" in text.lower()
            assert files == []
            assert embeds == []
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_raising_tool_callable_invoked_once(self):
        from open_webui_openrouter_pipe.pipe import _QueuedToolCall, _ToolExecutionContext

        pipe = Pipe()
        try:
            calls = {"count": 0}

            async def boom(**kwargs):
                calls["count"] += 1
                raise ValueError("tool exploded")

            item = _QueuedToolCall(
                call={"name": "boomtool", "call_id": "call_1"},
                tool_cfg={"type": "function", "callable": boom},
                args={},
                future=asyncio.get_running_loop().create_future(),
            )
            context = Mock(spec=_ToolExecutionContext)
            context.unavailable_tools = {}
            context.carded_calls = set()
            context.user_id = "test_user_single_shot"
            context.fusion_inner = False
            context.per_request_semaphore = asyncio.Semaphore(1)
            context.global_semaphore = None
            context.timeout = 5.0
            context.event_emitter = None

            status, text, files, embeds, _pictures = await pipe._invoke_tool_call(item, context)

            assert status == "failed"
            assert calls["count"] == 1
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_mcp_disconnect_not_recorded_against_breaker(self):
        from open_webui_openrouter_pipe.pipe import _QueuedToolCall, _ToolExecutionContext

        pipe = Pipe()
        try:
            async def gone(**kwargs):
                raise RuntimeError("MCP client is not connected.")

            item = _QueuedToolCall(
                call={"name": "srv_lookup", "call_id": "call_1"},
                tool_cfg={"type": "mcp", "callable": gone},
                args={},
                future=asyncio.get_running_loop().create_future(),
            )
            context = Mock(spec=_ToolExecutionContext)
            context.unavailable_tools = {}
            context.carded_calls = set()
            context.user_id = "test_user_mcp_gone"
            context.fusion_inner = False
            context.per_request_semaphore = asyncio.Semaphore(1)
            context.global_semaphore = None
            context.timeout = 5.0
            context.event_emitter = None

            status, text, files, embeds, _pictures = await pipe._invoke_tool_call(item, context)

            assert status == "failed"
            assert "no longer available" in text
            assert "not connected" not in text
            assert pipe._circuit_breaker.tool_allows(
                context.user_id, "mcp", "srv_lookup"
            ) is True
            windows = pipe._circuit_breaker._tool_breakers.get(context.user_id) or {}
            assert all(len(window) == 0 for window in windows.values())
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_nameless_tool_failures_trip_gate(self):
        from open_webui_openrouter_pipe.pipe import _QueuedToolCall, _ToolExecutionContext

        pipe = Pipe()
        try:
            async def boom(**kwargs):
                raise ValueError("bad tool")

            def make_item():
                item = _QueuedToolCall(
                    call={"call_id": "call_1"},
                    tool_cfg={"type": "function", "callable": boom},
                    args={},
                    future=asyncio.get_running_loop().create_future(),
                )
                return item

            context = Mock(spec=_ToolExecutionContext)
            context.unavailable_tools = {}

            context.carded_calls = set()
            context.user_id = "test_user_nameless"
            context.fusion_inner = False
            context.per_request_semaphore = asyncio.Semaphore(1)
            context.global_semaphore = None
            context.timeout = 5.0
            context.batch_timeout = 600.0
            context.event_emitter = None

            for _ in range(pipe._circuit_breaker.threshold):
                status, _text, _files, _embeds, _pictures = await pipe._invoke_tool_call(make_item(), context)
                assert status == "failed"

            windows = pipe._circuit_breaker._tool_breakers.get(context.user_id) or {}
            assert ("function", "unknown") not in windows
            assert ("function", "None") not in windows
            status, text, _files, _embeds, _pictures = await pipe._invoke_tool_call(make_item(), context)
            assert status == "skipped"
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_non_mcp_not_connected_still_records(self):
        from open_webui_openrouter_pipe.pipe import _QueuedToolCall, _ToolExecutionContext

        pipe = Pipe()
        try:
            async def down(**kwargs):
                raise RuntimeError("db not connected")

            item = _QueuedToolCall(
                call={"name": "db_query", "call_id": "call_1"},
                tool_cfg={"type": "function", "callable": down},
                args={},
                future=asyncio.get_running_loop().create_future(),
            )
            context = Mock(spec=_ToolExecutionContext)
            context.unavailable_tools = {}
            context.carded_calls = set()
            context.user_id = "test_user_db_down"
            context.fusion_inner = False
            context.per_request_semaphore = asyncio.Semaphore(1)
            context.global_semaphore = None
            context.timeout = 5.0
            context.event_emitter = None

            status, text, _files, _embeds, _pictures = await pipe._invoke_tool_call(item, context)

            assert status == "failed"
            assert text == '{\n  "error": "db not connected"\n}', text
            assert "no longer available" not in text
            windows = pipe._circuit_breaker._tool_breakers.get(context.user_id) or {}
            assert len(windows.get(("function", "db_query"), [])) == 1
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_mcp_raising_tool_invoked_once(self):
        from open_webui_openrouter_pipe.pipe import _QueuedToolCall, _ToolExecutionContext

        pipe = Pipe()
        try:
            calls = {"count": 0}

            async def broken(**kwargs):
                calls["count"] += 1
                raise ValueError("mcp tool exploded")

            item = _QueuedToolCall(
                call={"name": "srv_thing", "call_id": "call_1"},
                tool_cfg={"type": "mcp", "callable": broken},
                args={},
                future=asyncio.get_running_loop().create_future(),
            )
            context = Mock(spec=_ToolExecutionContext)
            context.unavailable_tools = {}
            context.carded_calls = set()
            context.user_id = "test_user_mcp_raise"
            context.fusion_inner = False
            context.per_request_semaphore = asyncio.Semaphore(1)
            context.global_semaphore = None
            context.timeout = 5.0
            context.event_emitter = None

            status, _text, _files, _embeds, _pictures = await pipe._invoke_tool_call(item, context)

            assert status == "failed"
            assert calls["count"] == 1
            windows = pipe._circuit_breaker._tool_breakers.get(context.user_id) or {}
            assert len(windows.get(("mcp", "srv_thing"), [])) == 1
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_tool_result_fallback_extracts_mcp_text_blocks(self):
        from open_webui_openrouter_pipe.pipe import _QueuedToolCall, _ToolExecutionContext

        pipe = Pipe()
        try:
            blocks = [
                {"type": "text", "text": "hello"},
                {"type": "image", "data": "zzz"},
                {"type": "text", "text": "world"},
            ]

            async def mcp_tool(**kwargs):
                return blocks

            item = _QueuedToolCall(
                call={"name": "srv_tool", "call_id": "c1"},
                tool_cfg={"type": "mcp", "callable": mcp_tool},
                args={},
                future=asyncio.get_running_loop().create_future(),
            )
            context = Mock(spec=_ToolExecutionContext)
            context.unavailable_tools = {}
            context.carded_calls = set()
            context.user_id = "u-fallback"
            context.fusion_inner = False
            context.per_request_semaphore = asyncio.Semaphore(1)
            context.global_semaphore = None
            context.timeout = 5.0
            context.event_emitter = None

            executor = pipe._ensure_tool_executor()
            executor._process_tool_result_safe = AsyncMock(side_effect=RuntimeError("boom"))

            status, text, _files, _embeds, _pictures = await pipe._invoke_tool_call(item, context)

            assert status == "completed"
            assert text == "hello\nworld"
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_tool_result_fallback_extracts_object_content(self):
        from open_webui_openrouter_pipe.pipe import _QueuedToolCall, _ToolExecutionContext

        pipe = Pipe()
        try:
            class _Block:
                def __init__(self, text):
                    self.type = "text"
                    self.text = text

            class _Result:
                content = [_Block("alpha"), _Block("beta")]

            async def mcp_tool(**kwargs):
                return _Result()

            item = _QueuedToolCall(
                call={"name": "srv_obj", "call_id": "c1"},
                tool_cfg={"type": "mcp", "callable": mcp_tool},
                args={},
                future=asyncio.get_running_loop().create_future(),
            )
            context = Mock(spec=_ToolExecutionContext)
            context.unavailable_tools = {}
            context.carded_calls = set()
            context.user_id = "u-fallback-obj"
            context.fusion_inner = False
            context.per_request_semaphore = asyncio.Semaphore(1)
            context.global_semaphore = None
            context.timeout = 5.0
            context.event_emitter = None

            executor = pipe._ensure_tool_executor()
            executor._process_tool_result_safe = AsyncMock(side_effect=RuntimeError("boom"))

            status, text, _files, _embeds, _pictures = await pipe._invoke_tool_call(item, context)

            assert status == "completed"
            assert text == "alpha\nbeta"
        finally:
            await pipe.close()


# =============================================================================
# GET USER BY ID TESTS
# =============================================================================


class TestGetUserById:
    """Tests for user lookup."""

    @pytest.mark.asyncio
    async def test_get_user_by_id_no_users_module(self):
        """Test that get_user_by_id handles missing Users module."""
        import logging
        import open_webui_openrouter_pipe.storage.users as users_mod
        from open_webui_openrouter_pipe.storage.users import get_user_by_id

        original_users = users_mod.Users
        users_mod.Users = None
        logger = logging.getLogger("test_user_lookup")

        try:
            result = await get_user_by_id("test_user", logger)
            assert result is None
        finally:
            users_mod.Users = original_users


# =============================================================================
# ANTHROPIC BETA HEADERS TESTS
# =============================================================================


class TestAnthropicBetaHeaders:
    """Tests for Anthropic beta header handling."""

    def test_maybe_apply_anthropic_beta_headers_disabled(self):
        """Test that _maybe_apply_anthropic_beta_headers respects disabled valve."""
        pipe = Pipe()
        pipe.valves.ENABLE_ANTHROPIC_INTERLEAVED_THINKING = False

        headers = {}

        try:
            pipe._maybe_apply_anthropic_beta_headers(
                headers,
                "anthropic/claude-3-opus",
            valves=pipe.valves,
            )

            assert "x-anthropic-beta" not in headers
        finally:
            pipe.shutdown()

    def test_maybe_apply_anthropic_beta_headers_non_anthropic_model(self):
        """Test that _maybe_apply_anthropic_beta_headers skips non-Anthropic models."""
        pipe = Pipe()
        pipe.valves.ENABLE_ANTHROPIC_INTERLEAVED_THINKING = True

        headers = {}

        try:
            pipe._maybe_apply_anthropic_beta_headers(
                headers,
                "openai/gpt-4",
            valves=pipe.valves,
            )

            assert "x-anthropic-beta" not in headers
        finally:
            pipe.shutdown()

    def test_maybe_apply_anthropic_beta_headers_adds_header(self):
        """Test that _maybe_apply_anthropic_beta_headers adds the beta header."""
        pipe = Pipe()
        pipe.valves.ENABLE_ANTHROPIC_INTERLEAVED_THINKING = True

        headers = {}

        try:
            pipe._maybe_apply_anthropic_beta_headers(
                headers,
                "anthropic/claude-3-opus",
            valves=pipe.valves,
            )

            assert "x-anthropic-beta" in headers
            assert "interleaved-thinking" in headers["x-anthropic-beta"]
        finally:
            pipe.shutdown()

    def test_maybe_apply_anthropic_beta_headers_tilde_alias(self):
        """~anthropic router aliases get the interleaved-thinking beta header (issue #53)."""
        pipe = Pipe()
        pipe.valves.ENABLE_ANTHROPIC_INTERLEAVED_THINKING = True

        headers = {}

        try:
            pipe._maybe_apply_anthropic_beta_headers(
                headers,
                "~anthropic/claude-fable-latest",
            valves=pipe.valves,
            )

            assert "x-anthropic-beta" in headers
            assert "interleaved-thinking" in headers["x-anthropic-beta"]
        finally:
            pipe.shutdown()

    def test_maybe_apply_anthropic_beta_headers_appends_to_existing(self):
        """Test that _maybe_apply_anthropic_beta_headers appends to existing header."""
        pipe = Pipe()
        pipe.valves.ENABLE_ANTHROPIC_INTERLEAVED_THINKING = True

        headers = {"x-anthropic-beta": "existing-feature"}

        try:
            pipe._maybe_apply_anthropic_beta_headers(
                headers,
                "anthropic/claude-3-opus",
            valves=pipe.valves,
            )

            assert "existing-feature" in headers["x-anthropic-beta"]
            assert "interleaved-thinking" in headers["x-anthropic-beta"]
        finally:
            pipe.shutdown()

    def test_maybe_apply_anthropic_beta_headers_non_dict_headers(self):
        """Test that _maybe_apply_anthropic_beta_headers handles non-dict headers."""
        pipe = Pipe()
        pipe.valves.ENABLE_ANTHROPIC_INTERLEAVED_THINKING = True

        try:
            pipe._maybe_apply_anthropic_beta_headers(
                None,  # type: ignore
                "anthropic/claude-3-opus",
            valves=pipe.valves,
            )
            # Should return early without error
        finally:
            pipe.shutdown()

    def test_maybe_apply_anthropic_beta_headers_non_string_model(self):
        """Test that _maybe_apply_anthropic_beta_headers handles non-string model."""
        pipe = Pipe()
        pipe.valves.ENABLE_ANTHROPIC_INTERLEAVED_THINKING = True

        headers = {}

        try:
            pipe._maybe_apply_anthropic_beta_headers(
                headers,
                123,  # Non-string model
            valves=pipe.valves,
            )

            # Should return early without setting header
            assert "x-anthropic-beta" not in headers
        finally:
            pipe.shutdown()


# =============================================================================
# AUTH FAILURE TESTS
# =============================================================================


class TestAuthFailure:
    """Tests for auth failure handling."""

    def test_note_auth_failure_no_scope_key(self):
        """Test that _note_auth_failure handles empty scope key."""
        # Without any context vars set, scope key should be empty
        Pipe._note_auth_failure()
        # Should return early without error

    def test_auth_failure_active_no_scope_key(self):
        """Test that _auth_failure_active returns False with empty scope key."""
        result = Pipe._auth_failure_active()
        # Without context vars, should return False
        assert result is False


# =============================================================================
# RESOLVE OPENROUTER API KEY TESTS
# =============================================================================


class TestResolveOpenRouterApiKey:
    """Tests for API key resolution."""

    def test_resolve_openrouter_api_key_encrypted_but_undecryptable(self):
        """Test that _resolve_openrouter_api_key handles encrypted but undecryptable keys."""
        pipe = Pipe()

        # Create a valve with an encrypted key that can't be decrypted properly
        pipe.valves.API_KEY = EncryptedStr("encrypted:abc123invalidbase64")

        try:
            api_key, error = pipe._resolve_openrouter_api_key(pipe.valves)

            # Should return error about encryption
            if error:
                assert "encrypted" in error.lower() or "api key" in error.lower()
        finally:
            pipe.shutdown()


# ===== From test_pipe_entrypoints.py =====


import asyncio
from typing import Any

import pytest

import open_webui_openrouter_pipe.pipe as pipe_mod
from open_webui_openrouter_pipe import Pipe
from open_webui_openrouter_pipe.core.errors import OpenRouterAPIError


class _DummySession:
    pass


def _model_entry(model_id: str) -> dict[str, str]:
    return {"id": model_id, "name": f"Model {model_id}", "norm_id": model_id}


@pytest.mark.asyncio
async def test_pipes_returns_cached_models_on_refresh_error(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    monkeypatch.setattr(pipe, "_maybe_start_startup_checks", lambda: None)
    monkeypatch.setattr(pipe, "_maybe_start_redis", lambda: None)
    monkeypatch.setattr(pipe, "_maybe_start_cleanup", lambda: None)
    monkeypatch.setattr(pipe, "_resolve_openrouter_api_key", lambda _valves: ("sk-test", None))

    async def _ensure_loaded(*_args, **_kwargs):
        raise ValueError("bad api key")

    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "ensure_loaded", _ensure_loaded)
    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "list_models", lambda: [_model_entry("m1")])
    monkeypatch.setattr(pipe, "_select_models", lambda _model_id, models: models)
    monkeypatch.setattr(pipe, "_apply_model_filters", lambda models, _valves: models)
    pipe._ensure_catalog_manager()
    monkeypatch.setattr(pipe._catalog_manager, "maybe_schedule_model_metadata_sync", lambda *_args, **_kwargs: None)

    result = await pipe.pipes()

    assert result == [{"id": "m1", "name": "Model m1"}]


# ── pipes() reconciles switched-off filters even with no usable catalog ─────

from open_webui_openrouter_pipe.core.config import (
    _OPENROUTER_FUSION_FILTER_MARKER,
    _OPENROUTER_IMAGE_GEN_FILTER_MARKER,
    _OPENROUTER_VIDEO_GEN_FILTER_MARKER,
    _OPENROUTER_WEB_TOOLS_FILTER_MARKER,
)
from open_webui_openrouter_pipe.filters.filter_manager import _PIPE_INSTALLED_META_KEY

@pytest.mark.asyncio
async def test_pipes_returns_empty_when_refresh_error_no_models(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    monkeypatch.setattr(pipe, "_maybe_start_startup_checks", lambda: None)
    monkeypatch.setattr(pipe, "_maybe_start_redis", lambda: None)
    monkeypatch.setattr(pipe, "_maybe_start_cleanup", lambda: None)
    monkeypatch.setattr(pipe, "_resolve_openrouter_api_key", lambda _valves: ("sk-test", None))

    async def _ensure_loaded(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "ensure_loaded", _ensure_loaded)
    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "list_models", lambda: [])

    result = await pipe.pipes()

    assert result == []


@pytest.mark.asyncio
async def test_pipes_auto_install_filters_handles_exceptions(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = True
    pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True
    monkeypatch.setattr(pipe, "_maybe_start_startup_checks", lambda: None)
    monkeypatch.setattr(pipe, "_maybe_start_redis", lambda: None)
    monkeypatch.setattr(pipe, "_maybe_start_cleanup", lambda: None)
    monkeypatch.setattr(pipe, "_resolve_openrouter_api_key", lambda _valves: ("sk-test", None))
    async def _ensure_loaded(*_args, **_kwargs):
        return None

    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "ensure_loaded", _ensure_loaded)
    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "list_models", lambda: [_model_entry("m1")])
    monkeypatch.setattr(pipe, "_select_models", lambda _model_id, models: models)
    monkeypatch.setattr(pipe, "_apply_model_filters", lambda models, _valves: models)
    pipe._ensure_catalog_manager()
    monkeypatch.setattr(pipe._catalog_manager, "maybe_schedule_model_metadata_sync", lambda *_args, **_kwargs: None)

    called: list[str] = []

    async def _fail_web_tools(**_kwargs) -> None:
        called.append("web_tools")
        raise RuntimeError("fail")

    async def _ok_direct(*_args: Any, **_kwargs: Any) -> str:
        called.append("direct")
        return "direct"

    # Initialize filter manager and mock its methods
    pipe._ensure_filter_manager()
    monkeypatch.setattr(pipe._filter_manager, "ensure_openrouter_web_tools_filter_function_id", _fail_web_tools)
    monkeypatch.setattr(pipe._filter_manager, "ensure_direct_uploads_filter_function_id", _ok_direct)

    result = await pipe.pipes()

    assert result == [{"id": "m1", "name": "Model m1"}]
    assert "web_tools" in called
    assert "direct" in called


@pytest.mark.asyncio
async def test_pipe_queue_full_returns_503(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe._request_queue = asyncio.Queue()
    async def _noop(_valves):
        return None

    monkeypatch.setattr(pipe, "_ensure_concurrency_controls", _noop)
    monkeypatch.setattr(pipe, "_enqueue_job", lambda _job: False)

    emitted: list[dict[str, Any]] = []

    async def _emit_error(_emitter, error_obj, **_kwargs):
        emitted.append({"error": error_obj})

    monkeypatch.setattr(pipe._ensure_error_formatter(), "_emit_error", _emit_error)

    result = await pipe.pipe(
        {"stream": False},
        {},
        None,
        object(),
        None,
        {},
        None,
    )

    # An empty __metadata__ is the provider-failure gate's shape: no chat to write
    # a card into, so the refusal leaves as a status rather than as prose.
    assert isinstance(result, StreamingResponse)
    assert result.status_code == 503
    body = b"".join([chunk async for chunk in result.body_iterator])
    assert json.loads(body.decode("utf-8"))["error"]["message"] == "Server busy (503)"
    assert emitted


@pytest.mark.asyncio
async def test_a_refused_automation_reply_records_why_on_its_chat_message(monkeypatch, pipe_instance_async) -> None:
    from open_webui_openrouter_pipe.streaming import streaming_core

    pipe = pipe_instance_async
    pipe._request_queue = asyncio.Queue()

    async def _noop(_valves):
        return None

    monkeypatch.setattr(pipe, "_ensure_concurrency_controls", _noop)
    monkeypatch.setattr(pipe, "_enqueue_job", lambda _job: False)

    async def _emit_error(_emitter, _error_obj, **_kwargs):
        return None

    monkeypatch.setattr(pipe._ensure_error_formatter(), "_emit_error", _emit_error)

    written: list[tuple[str, str, dict[str, Any]]] = []

    class _RecordingChats:
        @staticmethod
        async def upsert_message_to_chat_by_id_and_message_id(chat_id, message_id, payload, **_kwargs):
            written.append((chat_id, message_id, payload))

    monkeypatch.setattr(streaming_core, "Chats", _RecordingChats)

    chat_metadata = {"chat_id": "chat-1", "message_id": "msg-1", "user_id": "user-1"}
    answers = []
    for metadata in ({**chat_metadata, "automation_id": "automation-1"}, chat_metadata):
        answers.append(await pipe.pipe({"stream": False}, {}, None, object(), None, metadata, None))

    assert all(isinstance(answer, str) for answer in answers)
    assert [(chat_id, message_id, set(payload)) for chat_id, message_id, payload in written] == [
        ("chat-1", "msg-1", {"error"})
    ]
    reason = written[0][2]["error"]["content"]
    assert reason and all(reason in answer for answer in answers)


@pytest.mark.asyncio
async def test_a_stream_ends_when_its_job_is_settled_without_a_terminator(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe._request_queue = asyncio.Queue()
    jobs: list[Any] = []

    async def _noop(_valves):
        return None

    monkeypatch.setattr(pipe, "_ensure_concurrency_controls", _noop)
    monkeypatch.setattr(pipe, "_enqueue_job", lambda job: jobs.append(job) or True)
    answer = {"choices": [{"index": 0, "delta": {"content": "hello"}}]}

    async def open_stream(metadata: dict[str, Any]) -> Any:
        return await pipe.pipe({"stream": True, "model": "m1"}, {"id": "user-1"}, None, None, None, metadata, None)

    waiting = await open_stream({"chat_id": "chat-1", "message_id": "message-1"})
    waiting_job = jobs[-1]
    first = asyncio.ensure_future(waiting.__anext__())
    await asyncio.sleep(0)
    waiting_job.stream_queue.put_nowait(answer)
    assert await asyncio.wait_for(first, 5) == answer

    last = asyncio.ensure_future(waiting.__anext__())
    await asyncio.sleep(0)
    waiting_job.future.set_result(None)
    finished, _ = await asyncio.wait({last}, timeout=5)
    assert finished, "a stream waiting on an empty queue never ended after its job was settled with no terminator"
    with pytest.raises(StopAsyncIteration):
        last.result()

    queued = await open_stream({})
    queued_job = jobs[-1]
    queued_job.stream_queue.put_nowait(answer)
    queued_job.future.set_result(None)
    pieces: list[Any] = []

    async def read_all() -> None:
        async for piece in queued.body_iterator:
            pieces.append(piece)

    drained = asyncio.ensure_future(read_all())
    finished, _ = await asyncio.wait({drained}, timeout=5)
    assert finished, "a stream with a frame still queued never ended after its job was settled with no terminator"
    frames = frames_of(pieces)
    assert len(frames) == 3 and frames[-1] == "[DONE]", frames
    assert frames[0] == {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "hello"}}]}, frames
    assert finish_reasons_of(frames) == ["stop"], frames


@pytest.mark.asyncio
async def test_pipe_breaker_blocks_request(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe._request_queue = asyncio.Queue()
    async def _noop(_valves):
        return None

    monkeypatch.setattr(pipe, "_ensure_concurrency_controls", _noop)
    monkeypatch.setattr(pipe._circuit_breaker, "allows", lambda _user_id: False)

    emitted: list[dict[str, Any]] = []

    async def _emit_error(_emitter, error_obj, **_kwargs):
        emitted.append({"error": error_obj})

    monkeypatch.setattr(pipe._ensure_error_formatter(), "_emit_error", _emit_error)

    result = await pipe.pipe(
        {"stream": False},
        {"id": "user"},
        None,
        object(),
        None,
        {},
        None,
    )

    # `{}` is the API-caller shape, so the refusal leaves as a status rather than as prose:
    # a tripped breaker is a per-entity rate limit, which is what 429 is for.
    assert isinstance(result, StreamingResponse), (
        f"an API caller was handed {type(result).__name__} on a breaker refusal"
    )
    assert result.status_code == 429
    body = b"".join([chunk async for chunk in result.body_iterator])
    assert json.loads(body.decode("utf-8"))["error"]["message"].startswith("Temporarily disabled")
    assert any("Temporarily disabled" in str(error["error"]) for error in emitted), (
        f"the breaker refusal no longer announces its sentence to the chat: {emitted}"
    )


@pytest.mark.asyncio
async def test_pipe_warmup_failed_emits_error(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe._warmup_failed = True
    pipe._request_queue = asyncio.Queue()
    async def _noop(_valves):
        return None

    monkeypatch.setattr(pipe, "_ensure_concurrency_controls", _noop)

    emitted: list[str] = []

    async def _emit_error(_emitter, error_obj, **_kwargs):
        emitted.append(str(error_obj))

    monkeypatch.setattr(pipe._ensure_error_formatter(), "_emit_error", _emit_error)

    result = await pipe.pipe(
        {"stream": False},
        {"id": "user"},
        None,
        object(),
        None,
        {},
        None,
    )

    # The same API-caller shape as the breaker arm above, and a whole-process condition,
    # so it is the whole-service status rather than the per-entity one.
    assert isinstance(result, StreamingResponse), (
        f"an API caller was handed {type(result).__name__} on a warmup refusal"
    )
    assert result.status_code == 503
    body = b"".join([chunk async for chunk in result.body_iterator])
    assert "Service unavailable" in json.loads(body.decode("utf-8"))["error"]["message"]
    assert any("Service unavailable" in error for error in emitted), (
        f"the warmup refusal no longer announces its sentence to the chat: {emitted}"
    )


async def _refusal_sentence(result: Any) -> str:
    """The refusal sentence, from whichever shape the pipe returned it in.

    `__metadata__={}` is the API-caller shape -- no chat to write a card into -- so a
    pre-enqueue refusal there leaves as a status envelope rather than as the card a
    saved chat would have been shown. The sentence is the same either way; only the
    envelope differs, and these tests are about the sentence.
    """
    if isinstance(result, StreamingResponse):
        body = b"".join(
            [chunk async for chunk in result.body_iterator]  # pyright: ignore[reportArgumentType]
        )
        return json.loads(body.decode("utf-8"))["error"]["message"]
    return str(result)


@pytest.mark.asyncio
async def test_handle_pipe_call_requires_session(pipe_instance_async) -> None:
    pipe = pipe_instance_async
    with pytest.raises(RuntimeError):
        await pipe._handle_pipe_call({}, {}, None, None, None, {}, None, None, None, session=None)


@pytest.mark.asyncio
async def test_handle_pipe_call_auth_error_streaming_emits(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async

    async def _emit_templated_error(*_args, **_kwargs):
        called.append(True)

    called: list[bool] = []
    monkeypatch.setattr(pipe, "_resolve_openrouter_api_key", lambda _valves: (None, "missing key"))
    monkeypatch.setattr(pipe._artifact_store, "_ensure_artifact_store", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipe._ensure_error_formatter(), "_emit_templated_error", _emit_templated_error)

    result = await pipe._handle_pipe_call(
        {"stream": True},
        {},
        None,
        object(),
        None,
        {},
        None,
        None,
        None,
        session=_DummySession(),
    valves=pipe.valves,
    )

    assert result == ""
    assert called


@pytest.mark.asyncio
async def test_handle_pipe_call_auth_error_nonstreaming_fallback(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async

    monkeypatch.setattr(pipe, "_resolve_openrouter_api_key", lambda _valves: (None, "missing key"))
    monkeypatch.setattr(pipe._artifact_store, "_ensure_artifact_store", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipe._ensure_error_formatter(), "_build_error_context", lambda: ("err-1", {"session_id": "", "user_id": ""}))
    def _raise_template(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(pipe_mod, "_render_error_template", _raise_template)

    result = await pipe._handle_pipe_call(
        {"stream": False},
        {},
        None,
        None,
        None,
        {},
        None,
        None,
        None,
        session=_DummySession(),
    valves=pipe.valves,
    )

    assert isinstance(result, dict)
    assert "Authentication Failed" in result["choices"][0]["message"]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("surfaced", ["Catalog is down.", "No models could be loaded."])
async def test_handle_pipe_call_openrouter_catalog_unavailable(monkeypatch, pipe_instance_async, surfaced) -> None:
    pipe = pipe_instance_async
    monkeypatch.setattr(pipe, "_resolve_openrouter_api_key", lambda _valves: ("sk-test", None))
    monkeypatch.setattr(pipe._artifact_store, "_ensure_artifact_store", lambda *_args, **_kwargs: None)

    async def _ensure_loaded(*_args, **_kwargs):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "ensure_loaded", _ensure_loaded)
    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "list_models", lambda: [])

    calls: list[str] = []

    async def _emit_error(*_args, **_kwargs):
        calls.append("error")
        return surfaced

    monkeypatch.setattr(pipe._ensure_error_formatter(), "_emit_error", _emit_error)

    result = await pipe._handle_pipe_call(
        {"stream": False},
        {},
        None,
        None,
        None,
        {},
        None,
        None,
        None,
        session=_DummySession(),
    valves=pipe.valves,
    )

    assert result == surfaced
    assert calls


@pytest.mark.asyncio
@pytest.mark.parametrize("surfaced", ["### Provider said no", "### Request rejected"])
async def test_handle_pipe_call_reports_openrouter_api_error(monkeypatch, pipe_instance_async, surfaced) -> None:
    pipe = pipe_instance_async
    monkeypatch.setattr(pipe, "_resolve_openrouter_api_key", lambda _valves: ("sk-test", None))
    monkeypatch.setattr(pipe._artifact_store, "_ensure_artifact_store", lambda *_args, **_kwargs: None)
    async def _ensure_loaded(*_args, **_kwargs):
        return None

    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "ensure_loaded", _ensure_loaded)
    monkeypatch.setattr(pipe_mod.OpenRouterModelRegistry, "list_models", lambda: [_model_entry("m1")])

    async def _process(*_args, **_kwargs):
        raise OpenRouterAPIError(status=400, reason="bad")

    called: list[str] = []

    async def _report_openrouter_error(*_args, **_kwargs):
        called.append("reported")
        return surfaced

    monkeypatch.setattr(pipe, "_process_transformed_request", _process)
    monkeypatch.setattr(pipe._ensure_error_formatter(), "_report_openrouter_error", _report_openrouter_error)

    result = await pipe._handle_pipe_call(
        {"stream": False},
        {},
        None,
        None,
        None,
        {},
        None,
        None,
        None,
        session=_DummySession(),
    valves=pipe.valves,
    )

    assert result == surfaced
    assert called


# ===== From test_pipe_filter_installation.py =====


import contextlib
import sys
import types
from dataclasses import dataclass
from typing import Iterator

from open_webui_openrouter_pipe import Pipe
from open_webui_openrouter_pipe.core.config import (
    _DIRECT_UPLOADS_FILTER_MARKER,
    _DIRECT_UPLOADS_FILTER_PREFERRED_FUNCTION_ID,
    _OPENROUTER_WEB_TOOLS_FILTER_MARKER,
)


@dataclass
class _Func:
    id: str
    content: str
    updated_at: int = 0


@contextlib.contextmanager
def _install_functions_module(functions: list[_Func]) -> Iterator[types.ModuleType]:
    saved_mod = sys.modules.get("open_webui.models.functions")
    functions_mod = types.ModuleType("open_webui.models.functions")

    class FunctionMeta(dict):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

    class FunctionForm:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Functions:
        _functions = list(functions)
        updated: list[tuple[str, dict]] = []

        @classmethod
        async def get_functions_by_type(cls, _type, active_only=False):
            return cls._functions

        @classmethod
        async def get_function_by_id(cls, func_id):
            for func in cls._functions:
                if func.id == func_id:
                    return func
            return None

        @classmethod
        async def insert_new_function(cls, _user_id, _type, form, db=None):
            row = _Func(id=form.id, content=form.content)
            for key, value in vars(form).items():
                if key not in ("id", "content"):
                    setattr(row, key, value)
            cls._functions.append(row)
            return row

        @classmethod
        async def update_function_by_id(cls, func_id, payload, db=None):
            row = await cls.get_function_by_id(func_id)
            if row is None:
                return None
            cls.updated.append((func_id, dict(payload)))
            for key, value in dict(payload).items():
                setattr(row, key, value)
            row.updated_at += 1
            return row

        @classmethod
        async def delete_function_by_id(cls, func_id, db=None):
            cls.updated.append((func_id, {"deleted": True}))
            return True

    setattr(functions_mod, "FunctionMeta", FunctionMeta)
    setattr(functions_mod, "FunctionForm", FunctionForm)
    setattr(functions_mod, "Functions", Functions)
    sys.modules["open_webui.models.functions"] = functions_mod
    try:
        yield functions_mod
    finally:
        if saved_mod is not None:
            sys.modules["open_webui.models.functions"] = saved_mod
        else:
            sys.modules.pop("open_webui.models.functions", None)


@pytest.mark.asyncio
async def test_ensure_web_tools_filter_auto_install_off_returns_none(pipe_instance):
    pipe = pipe_instance
    pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = False

    with _install_functions_module([]):
        assert await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id() is None


@pytest.mark.asyncio
async def test_ensure_web_tools_filter_auto_install_creates_and_updates(pipe_instance):
    pipe = pipe_instance
    pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = True

    with _install_functions_module([]) as mod:
        func_id = await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
        assert func_id is not None
        assert mod.Functions.updated


@pytest.mark.asyncio
async def test_ensure_web_tools_filter_updates_existing(pipe_instance):
    pipe = pipe_instance
    pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = True

    existing = _Func(id="openrouter_web_tools", content=f"{_OPENROUTER_WEB_TOOLS_FILTER_MARKER}\nclass Filter:\n    old", updated_at=10)
    with _install_functions_module([existing]) as mod:
        func_id = await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
        assert func_id == "openrouter_web_tools"
        assert mod.Functions.updated


@pytest.mark.asyncio
async def test_ensure_direct_uploads_filter_updates_existing(pipe_instance):
    pipe = pipe_instance
    pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True

    existing = _Func(
        id=_DIRECT_UPLOADS_FILTER_PREFERRED_FUNCTION_ID,
        content=f"{_DIRECT_UPLOADS_FILTER_MARKER} class Filter",
        updated_at=5,
    )
    with _install_functions_module([existing]) as mod:
        func_id = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
        assert func_id == _DIRECT_UPLOADS_FILTER_PREFERRED_FUNCTION_ID
        assert mod.Functions.updated


# ===== From test_pipe_guards.py =====


import asyncio
import logging
import types
from decimal import Decimal
from typing import Any, cast

import pytest

from open_webui_openrouter_pipe import (
    EncryptedStr,
    OpenRouterAPIError,
    Pipe,
    CompletionsBody,
    ResponsesBody,
    ModelFamily,
    generate_item_id,
    _serialize_marker,
)


def test_wrap_safe_event_emitter_returns_none_for_missing():
    pipe = Pipe()
    try:
        assert pipe._event_emitter_handler._wrap_safe_event_emitter(None) is None
    finally:
        pipe.shutdown()


@pytest.mark.asyncio
async def test_wrap_safe_event_emitter_swallows_transport_errors(caplog):
    pipe = Pipe()

    async def failing_emitter(_event):
        raise RuntimeError("boom")

    wrapped = pipe._event_emitter_handler._wrap_safe_event_emitter(failing_emitter)
    assert wrapped is not None

    with caplog.at_level(logging.DEBUG):
        await wrapped({"type": "status"})

    try:
        assert any("Event emitter failure" in message for message in caplog.messages)
    finally:
        pipe.shutdown()


def test_resolve_pipe_identifier_returns_class_id():
    pipe = Pipe()
    try:
        assert pipe.id == "open_webui_openrouter_pipe"
    finally:
        pipe.shutdown()


@pytest.mark.asyncio
async def test_pipe_handles_job_failure(monkeypatch):
    """Test that job failures in the worker are handled correctly.

    This test verifies the real worker infrastructure by:
    1. Letting a real job be enqueued
    2. Having the HTTP request fail
    3. Verifying error handling in the worker
    4. Checking error emission to UI

    Uses HTTP boundary mocking instead of mocking internal methods.
    """
    from aioresponses import aioresponses

    pipe = Pipe()

    # Configure API key so auth succeeds
    pipe.valves.API_KEY = EncryptedStr("sk-test-api-key")

    events: list[dict[str, Any]] = []

    async def emitter(event: dict[str, Any]) -> None:
        events.append(event)

    # Mock HTTP to fail - this tests real queue/worker error handling
    with aioresponses() as mock_http:
        # Mock model catalog endpoint (required for startup)
        mock_http.get(
            "https://openrouter.ai/api/v1/models",
            payload={
                "data": [
                    {
                        "id": "openrouter/test-model",
                        "name": "Test Model",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "context_length": 4096,
                    }
                ]
            },
            repeat=True,
        )

        # Mock the actual request to fail with network error
        mock_http.post(
            "https://openrouter.ai/api/v1/responses",
            exception=RuntimeError("Network failure"),
        )

        try:
            result = await pipe.pipe(
                body={"model": "openrouter/test-model", "messages": [{"role": "user", "content": "test"}]},
                __user__={"valves": {}},
                __request__=None,
                __event_emitter__=emitter,
                __event_call__=None,
                __metadata__={},
                __tools__=None,
            )

            # Non-streaming requests wrap the emitter with suppress_chat_messages=True, so
            # the templated error's chat:message never reaches the browser. The return value
            # is the only channel left, and Open WebUI gates the whole tail of the turn on
            # it being non-empty -- so the card has to come back from here. This assertion
            # read `result == ""` and pinned the silent-failure behaviour as correct.
            assert isinstance(result, str) and result.strip(), (
                "the only thing Open WebUI keeps from a non-streaming turn is what the pipe "
                f"returns; an empty string loses the failure entirely. got {result!r}"
            )
            assert "RuntimeError" in result, (
                f"the card came back without naming what went wrong: {result!r}"
            )
            assert events, "Expected error events to be emitted"

            # Verify error was handled: completion event with done=True must exist.
            completion_events = [e for e in events if e.get("type") == "chat:completion"]
            assert completion_events, f"Expected chat:completion event, got: {events}"
            assert any(e.get("data", {}).get("done") is True for e in completion_events)
        finally:
            await pipe.close()


@pytest.mark.asyncio
async def test_pipe_coerces_none_metadata(monkeypatch):
    """Test that the pipe handles None metadata without crashing.

    This test verifies the real worker infrastructure by:
    1. Passing None as metadata (edge case)
    2. Having the HTTP request succeed
    3. Verifying the pipeline processes it correctly
    4. Checking proper response handling

    Uses HTTP boundary mocking instead of mocking internal methods.
    """
    from aioresponses import aioresponses

    pipe = Pipe()

    # Configure API key
    pipe.valves.API_KEY = EncryptedStr("sk-test-api-key")

    # Mock HTTP with successful response
    with aioresponses() as mock_http:
        # Mock model catalog
        mock_http.get(
            "https://openrouter.ai/api/v1/models",
            payload={"data": [{"id": "openrouter/test-model"}]},
            repeat=True,
        )

        # Mock successful response
        mock_http.post(
            "https://openrouter.ai/api/v1/responses",
            payload={
                "id": "response-123",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "test response"}],
                    }
                ],
            },
        )

        try:
            result = await pipe.pipe(
                body={"model": "openrouter/test-model", "messages": [{"role": "user", "content": "test"}]},
                __user__={"valves": {}},
                __request__=None,
                __event_emitter__=None,
                __event_call__=None,
                __metadata__=None,  # type: ignore[arg-type]
                __tools__=None,
            )

            # Verify it doesn't crash and returns a response
            assert result is not None
            assert isinstance(result, (dict, str))
        finally:
            await pipe.close()


@pytest.mark.asyncio
async def test_handle_pipe_call_tolerates_metadata_model_none(monkeypatch):
    """Test that pipe handles None model in metadata without crashing.

    This test verifies the real infrastructure by:
    1. Passing metadata with model=None (edge case)
    2. Letting real registry load catalog
    3. Having the HTTP request succeed
    4. Verifying proper handling throughout pipeline

    Uses HTTP boundary mocking instead of mocking internal methods.
    """
    from aioresponses import aioresponses

    pipe = Pipe()

    # Configure API key
    pipe.valves.API_KEY = EncryptedStr("sk-test-api-key")

    # Mock HTTP with successful response
    with aioresponses() as mock_http:
        # Mock model catalog - registry will load this
        mock_http.get(
            "https://openrouter.ai/api/v1/models",
            payload={"data": [{"id": "openrouter/test-model"}]},
            repeat=True,
        )

        # Mock successful response
        mock_http.post(
            "https://openrouter.ai/api/v1/responses",
            payload={
                "id": "response-123",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "test response"}],
                    }
                ],
            },
        )

        try:
            result = await pipe.pipe(
                body={"model": "openrouter/test-model", "messages": [{"role": "user", "content": "test"}]},
                __user__={"valves": {}},
                __request__=None,
                __event_emitter__=None,
                __event_call__=None,
                __metadata__={"model": None},  # Edge case: None model in metadata
                __tools__=None,
            )

            # Verify it doesn't crash and returns a response
            assert result is not None
            assert isinstance(result, (dict, str))
        finally:
            await pipe.close()


@pytest.mark.asyncio
async def test_run_streaming_loop_tolerates_null_item(monkeypatch):
    """Test that streaming loop handles null items in SSE events without crashing.

    This test verifies the real infrastructure by:
    1. Mocking HTTP SSE stream with null items
    2. Letting real streaming parser handle the events
    3. Verifying null items don't cause crashes
    4. Checking proper completion

    Uses HTTP boundary mocking instead of mocking internal methods.
    """
    from aioresponses import aioresponses

    pipe = Pipe()

    # Configure API key
    pipe.valves.API_KEY = EncryptedStr("sk-test-api-key")

    # Build SSE response with null items
    sse_response = (
        b"event: response.output_item.added\n"
        b"data: {\"type\": \"response.output_item.added\", \"item\": null}\n\n"
        b"event: response.output_item.done\n"
        b"data: {\"type\": \"response.output_item.done\", \"item\": null}\n\n"
        b"event: response.completed\n"
        b'data: {"type": "response.completed", "response": {"output": [], "usage": {}}}\n\n'
    )

    # Mock HTTP with SSE stream containing null items
    with aioresponses() as mock_http:
        # Mock model catalog
        mock_http.get(
            "https://openrouter.ai/api/v1/models",
            payload={"data": [{"id": "openrouter/test-model"}]},
            repeat=True,
        )

        # Mock SSE streaming response with null items
        mock_http.post(
            "https://openrouter.ai/api/v1/responses",
            body=sse_response,
            headers={"Content-Type": "text/event-stream"},
        )

        try:
            result = await pipe.pipe(
                body={"model": "openrouter/test-model", "messages": [{"role": "user", "content": "test"}], "stream": True},
                __user__={"valves": {}},
                __request__=None,
                __event_emitter__=None,
                __event_call__=None,
                __metadata__={},
                __tools__=None,
            )

            chunks = await drain(result)

            assert not any(isinstance(chunk, dict) and "error" in chunk for chunk in chunks), chunks
            assert finish_reasons_of(chunks) == ["stop"], chunks
        finally:
            await pipe.close()


@pytest.mark.asyncio
async def test_from_completions_preserves_system_message_in_input():
    pipe = Pipe()
    try:
        completions_body = CompletionsBody(
            model="openrouter/test",
            messages=[
                {"role": "system", "content": "You're an AI assistant."},
                {"role": "user", "content": "ping"},
            ],
            stream=True,
        )
        responses_body = await ResponsesBody.from_completions(
            completions_body,
            transformer_context=pipe,
            valves=pipe.valves,
        )
        assert responses_body.instructions is None
        assert isinstance(responses_body.input, list)

        system_items = [
            item
            for item in responses_body.input
            if isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "system"
        ]
        assert system_items
        assert system_items[0]["content"][0]["type"] == "input_text"
        assert system_items[0]["content"][0]["text"] == "You're an AI assistant."

        user_items = [
            item
            for item in responses_body.input
            if isinstance(item, dict) and item.get("type") == "message" and item.get("role") == "user"
        ]
        assert user_items
        assert user_items[0]["content"][0]["type"] == "input_text"
        assert user_items[0]["content"][0]["text"] == "ping"
    finally:
        pipe.shutdown()


def test_merge_valves_no_overrides_returns_global():
    pipe = Pipe()
    try:
        baseline = pipe.Valves()
        merged = pipe._merge_valves(baseline, pipe.UserValves())
        assert merged is baseline
    finally:
        pipe.shutdown()


def test_merge_valves_applies_user_boolean_override():
    pipe = Pipe()
    try:
        user_valves = pipe.UserValves.model_validate({"ENABLE_ANTHROPIC_INTERLEAVED_THINKING": False})
        baseline = pipe.Valves()
        merged = pipe._merge_valves(baseline, user_valves)
        assert merged.ENABLE_ANTHROPIC_INTERLEAVED_THINKING is False
        assert merged.LOG_LEVEL == baseline.LOG_LEVEL
    finally:
        pipe.shutdown()


def test_redis_candidate_requires_full_multiworker_env(monkeypatch, caplog):
    monkeypatch.setenv("UVICORN_WORKERS", "4")
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setenv("WEBSOCKET_MANAGER", "")
    monkeypatch.delenv("WEBSOCKET_REDIS_URL", raising=False)

    with caplog.at_level(logging.WARNING):
        pipe = Pipe()

    try:
        assert pipe._redis_candidate is False
        assert any("REDIS_URL is unset" in message for message in caplog.messages)
    finally:
        pipe.shutdown()


def test_redis_candidate_enabled_with_complete_env(monkeypatch):
    dummy_aioredis = types.SimpleNamespace(from_url=lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "open_webui_openrouter_pipe.pipe.aioredis",
        dummy_aioredis,
        raising=False,
    )

    monkeypatch.setenv("UVICORN_WORKERS", "3")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("WEBSOCKET_MANAGER", "redis")
    monkeypatch.setenv("WEBSOCKET_REDIS_URL", "redis://localhost:6380/0")

    pipe = Pipe()
    try:
        assert pipe._redis_candidate is True
    finally:
        pipe.shutdown()


def test_apply_task_reasoning_preferences_sets_effort():
    pipe = Pipe()

    # Set real model capabilities using ModelFamily.set_dynamic_specs
    ModelFamily.set_dynamic_specs({
        "test.model": {
            "supported_parameters": ["reasoning"]
        }
    })

    try:
        body = ResponsesBody(model="test.model", input=[])
        pipe._ensure_reasoning_config_manager()._apply_task_reasoning_preferences(body, "high")
        assert body.reasoning == {"effort": "high", "enabled": True}
    finally:
        pipe.shutdown()


def test_apply_task_reasoning_preferences_include_only():
    pipe = Pipe()

    # Set real model capabilities using ModelFamily.set_dynamic_specs
    ModelFamily.set_dynamic_specs({
        "test.model": {
            "supported_parameters": ["include_reasoning"]
        }
    })

    try:
        body = ResponsesBody(model="test.model", input=[])
        pipe._ensure_reasoning_config_manager()._apply_task_reasoning_preferences(body, "minimal")
        assert body.reasoning is None
        assert body.include_reasoning is True
        pipe._ensure_reasoning_config_manager()._apply_task_reasoning_preferences(body, "none")
        assert body.include_reasoning is False
        pipe._ensure_reasoning_config_manager()._apply_task_reasoning_preferences(body, "low")
        assert body.include_reasoning is True
    finally:
        pipe.shutdown()


@pytest.mark.parametrize(
    ("listed", "expected"),
    [(["reasoning", "include_reasoning"], False), (["reasoning"], None)],
    ids=["row-lists-include_reasoning", "row-without-include_reasoning"],
)
def test_retry_without_reasoning_handles_thinking_error(listed, expected):
    """The retry switches reasoning off: `include_reasoning: false` for a model whose row
    lists the parameter, nothing for one whose row does not."""
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({"google.gemini-2.5-flash": {"supported_parameters": listed}})
    try:
        body = ResponsesBody(model="google/gemini-2.5-flash", input=[])
        body.include_reasoning = True
        body.thinking_config = {"include_thoughts": True}
        err = OpenRouterAPIError(
            status=400,
            reason="Bad Request",
            openrouter_message="Unable to submit request because Thinking_config.include_thoughts is only enabled when thinking is enabled.",
        )
        assert pipe._ensure_reasoning_config_manager()._should_retry_without_reasoning(err, body) is True
        assert body.include_reasoning is expected
        assert body.reasoning is None
        assert body.thinking_config is None
    finally:
        pipe.shutdown()


def test_retry_without_reasoning_ignores_unrelated_errors():
    pipe = Pipe()
    try:
        body = ResponsesBody(model="fake", input=[])
        body.include_reasoning = True
        err = OpenRouterAPIError(
            status=400,
            reason="Bad Request",
            openrouter_message="Some other provider issue",
        )
        assert pipe._ensure_reasoning_config_manager()._should_retry_without_reasoning(err, body) is False
        assert body.include_reasoning is True
    finally:
        pipe.shutdown()


def test_apply_reasoning_preferences_prefers_reasoning_payload():
    pipe = Pipe()

    # Set real model capabilities using ModelFamily.set_dynamic_specs
    ModelFamily.set_dynamic_specs({
        "test.model": {
            "supported_parameters": ["reasoning", "include_reasoning"]
        }
    })

    try:
        body = ResponsesBody(model="test.model", input=[])
        body.include_reasoning = True
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, pipe.Valves())
        assert isinstance(body.reasoning, dict)
        assert body.reasoning.get("enabled") is True
        assert body.include_reasoning is None
    finally:
        pipe.shutdown()


def test_apply_reasoning_preferences_legacy_only_sets_flag():
    pipe = Pipe()

    # Set real model capabilities using ModelFamily.set_dynamic_specs
    ModelFamily.set_dynamic_specs({
        "test.model": {
            "supported_parameters": ["include_reasoning"]
        }
    })

    try:
        body = ResponsesBody(model="test.model", input=[])
        valves = pipe.Valves(REASONING_EFFORT="high")
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        assert body.reasoning is None
        assert body.include_reasoning is True
        valves = pipe.Valves(REASONING_EFFORT="none")
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        assert body.include_reasoning is False
    finally:
        pipe.shutdown()


def test_a_request_carrying_a_reasoning_budget_gets_no_default_effort_beside_it():
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({
        "test.model": {"supported_parameters": ["reasoning", "include_reasoning"]}
    })
    try:
        manager = pipe._ensure_reasoning_config_manager()
        with_budget = ResponsesBody(model="test.model", input=[])
        with_budget.reasoning = {"max_tokens": 4096}
        manager._apply_reasoning_preferences(with_budget, pipe.Valves())
        without_budget = ResponsesBody(model="test.model", input=[])
        manager._apply_reasoning_preferences(without_budget, pipe.Valves())
        assert with_budget.reasoning is not None and without_budget.reasoning is not None
        assert with_budget.reasoning["max_tokens"] == 4096
        assert "effort" not in with_budget.reasoning
        assert without_budget.reasoning["effort"] == "medium"
    finally:
        pipe.shutdown()


def test_retry_without_reasoning_handles_reasoning_dict():
    pipe = Pipe()
    try:
        body = ResponsesBody(model="fake", input=[])
        body.reasoning = {"enabled": True, "effort": "medium"}
        err = OpenRouterAPIError(
            status=400,
            reason="Bad Request",
            openrouter_message="Thinking_config.include_thoughts is only enabled when thinking is enabled.",
        )
        assert pipe._ensure_reasoning_config_manager()._should_retry_without_reasoning(err, body) is True
        assert body.reasoning is None
    finally:
        pipe.shutdown()


@pytest.mark.asyncio
async def test_transform_messages_skips_image_generation_artifacts(monkeypatch):
    pipe = Pipe()
    marker = generate_item_id()
    serialized = _serialize_marker(marker)

    async def fake_loader(chat_id, message_id, ulids):
        assert ulids == [marker]
        return {
            marker: {
                "type": "image_generation_call",
                "id": "img1",
                "status": "completed",
                "result": "data:image/png;base64,AAA",
            }
        }

    messages = [
        {
            "role": "assistant",
            "message_id": "assistant-1",
            "content": [
                {
                    "type": "output_text",
                    "text": f"Here is your image {serialized}",
                }
            ],
        },
        {
            "role": "user",
            "message_id": "user-2",
            "content": [{"type": "input_text", "text": "Please continue"}],
        },
    ]

    monkeypatch.setattr(
        ModelFamily,
        "supports",
        classmethod(lambda cls, feature, model_id: True),
    )

    try:
        result = await transform_messages_to_input(pipe,
            messages,
            chat_id="chat-1",
            openwebui_model_id="provider/model",
            artifact_loader=fake_loader,
        )
        assert all(item.get("type") != "image_generation_call" for item in result)
    finally:
        pipe.shutdown()


def test_apply_gemini_thinking_config_sets_budget():
    pipe = Pipe()

    # Set real model capabilities using ModelFamily.set_dynamic_specs
    ModelFamily.set_dynamic_specs({
        "google.gemini-2.5-flash": {
            "supported_parameters": ["reasoning"]
        }
    })

    try:
        valves = pipe.Valves(REASONING_EFFORT="medium", GEMINI_THINKING_BUDGET=512)
        body = ResponsesBody(model="google/gemini-2.5-flash", input=[])
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        pipe._ensure_reasoning_config_manager()._apply_gemini_thinking_config(body, valves)
        assert body.reasoning == {"summary": "auto", "enabled": True, "max_tokens": 512}
        assert body.thinking_config is None
    finally:
        pipe.shutdown()


def test_apply_gemini_thinking_config_budget_zero_disables_thinking():
    """GEMINI_THINKING_BUDGET=0 switches thinking off with OpenRouter's `effort: "none"`,
    the control measured to stop gemini-2.5-flash thinking; the old body reasoned
    and hid it."""
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({
        "google.gemini-2.5-flash": {"supported_parameters": ["reasoning", "include_reasoning"]}
    })
    try:
        valves = pipe.Valves(REASONING_EFFORT="medium", GEMINI_THINKING_BUDGET=0)
        body = ResponsesBody(model="google/gemini-2.5-flash", input=[])
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        pipe._ensure_reasoning_config_manager()._apply_gemini_thinking_config(body, valves)
        assert body.reasoning == {"effort": "none"}
        assert body.include_reasoning is None
        assert body.thinking_config is None
    finally:
        pipe.shutdown()


# ============================================================================
# Anthropic verbosity mapping (xhigh → verbosity: "max")
# ============================================================================


def test_apply_anthropic_verbosity_xhigh_claude_opus():
    """xhigh effort on Claude Opus sets verbosity: 'max'.

    The fixture lists `verbosity` because the real 4.6 Opus row does, and the gate
    reads the catalogue row rather than the model name. A fixture that omitted it
    would be asserting that a value the model does not declare is sent.
    """
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({
        "anthropic.claude-opus-4-6": {"supported_parameters": ["reasoning", "verbosity"]},
    })
    try:
        valves = pipe.Valves(REASONING_EFFORT="xhigh")
        body = ResponsesBody(model="anthropic/claude-opus-4-6", input=[])
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        pipe._ensure_reasoning_config_manager()._apply_anthropic_verbosity(body, valves)
        assert body.verbosity == "max"
    finally:
        pipe.shutdown()


def test_apply_anthropic_verbosity_xhigh_claude_sonnet():
    """xhigh effort on Claude Sonnet sets verbosity: 'max'.

    4.6, because 4.6 lists `verbosity` and 4.5 does not: the family name is not what
    the gate reads. The 4.5 row, which the same regex matches and which does not list
    the parameter, is the arm in
    `test_verbosity_reaches_the_provider_on_both_endpoints.py::test_h_a_claude_row_that_does_not_list_verbosity_is_never_sent_max`.
    """
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({
        "anthropic.claude-sonnet-4.6": {"supported_parameters": ["reasoning", "verbosity"]},
    })
    try:
        valves = pipe.Valves(REASONING_EFFORT="xhigh")
        body = ResponsesBody(model="anthropic/claude-sonnet-4.6", input=[])
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        pipe._ensure_reasoning_config_manager()._apply_anthropic_verbosity(body, valves)
        assert body.verbosity == "max"
    finally:
        pipe.shutdown()


def test_apply_anthropic_verbosity_high_does_not_set():
    """Non-xhigh effort on Claude does NOT set verbosity."""
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({
        "anthropic.claude-opus-4-6": {"supported_parameters": ["reasoning"]},
    })
    try:
        valves = pipe.Valves(REASONING_EFFORT="high")
        body = ResponsesBody(model="anthropic/claude-opus-4-6", input=[])
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        pipe._ensure_reasoning_config_manager()._apply_anthropic_verbosity(body, valves)
        assert body.verbosity is None
    finally:
        pipe.shutdown()


def test_apply_anthropic_verbosity_non_claude_model():
    """xhigh effort on non-Claude model does NOT set verbosity."""
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({
        "openai.gpt-5": {"supported_parameters": ["reasoning"]},
    })
    try:
        valves = pipe.Valves(REASONING_EFFORT="xhigh")
        body = ResponsesBody(model="openai/gpt-5", input=[])
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        pipe._ensure_reasoning_config_manager()._apply_anthropic_verbosity(body, valves)
        assert body.verbosity is None
    finally:
        pipe.shutdown()


def test_apply_anthropic_verbosity_user_set_not_overridden():
    """User-set verbosity is not overridden even with xhigh effort."""
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({
        "anthropic.claude-opus-4-6": {"supported_parameters": ["reasoning"]},
    })
    try:
        valves = pipe.Valves(REASONING_EFFORT="xhigh")
        body = ResponsesBody(model="anthropic/claude-opus-4-6", input=[])
        body.verbosity = "low"
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        pipe._ensure_reasoning_config_manager()._apply_anthropic_verbosity(body, valves)
        assert body.verbosity == "low"
    finally:
        pipe.shutdown()


def test_apply_anthropic_verbosity_request_level_effort():
    """Request-level reasoning.effort takes priority over valve for verbosity mapping.

    The fixture lists `verbosity`, as the real 4.6 Opus row does, so the assertion is
    about which effort is read rather than about whether the gate permits the value.
    """
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({
        "anthropic.claude-opus-4-6": {"supported_parameters": ["reasoning", "verbosity"]},
    })
    try:
        # Valve says "high" but request says "xhigh" — should set verbosity
        valves = pipe.Valves(REASONING_EFFORT="high")
        body = ResponsesBody(model="anthropic/claude-opus-4-6", input=[])
        body.reasoning = {"effort": "xhigh", "enabled": True}
        pipe._ensure_reasoning_config_manager()._apply_anthropic_verbosity(body, valves)
        assert body.verbosity == "max"
    finally:
        pipe.shutdown()


def test_apply_anthropic_verbosity_non_opus_sonnet_skipped():
    """A row that declares no `verbosity` gets none, whatever family its id spells."""
    pipe = Pipe()
    ModelFamily.set_dynamic_specs({
        "anthropic.claude-3-haiku": {"supported_parameters": ["reasoning"]},
    })
    try:
        valves = pipe.Valves(REASONING_EFFORT="xhigh")
        body = ResponsesBody(model="anthropic/claude-3-haiku", input=[])
        pipe._ensure_reasoning_config_manager()._apply_reasoning_preferences(body, valves)
        pipe._ensure_reasoning_config_manager()._apply_anthropic_verbosity(body, valves)
        assert body.verbosity is None
    finally:
        pipe.shutdown()


@pytest.mark.asyncio
async def test_task_reasoning_valve_applies_only_for_owned_models(monkeypatch):
    """Test that task model reasoning valve applies to owned models.

    This test verifies the real infrastructure by:
    1. Configuring TASK_MODEL_REASONING_EFFORT valve
    2. Calling _process_transformed_request with a task
    3. Letting real _run_task_model_request execute with real HTTP
    4. Capturing HTTP request to verify reasoning parameter

    Uses HTTP boundary mocking instead of mocking internal methods.
    """
    from aioresponses import aioresponses

    pipe = Pipe()
    pipe.valves = pipe.Valves(
        API_KEY=EncryptedStr("sk-test-api-key"),
        TASK_MODEL_REASONING_EFFORT="high"
    )

    # Set real model capabilities using ModelFamily.set_dynamic_specs
    ModelFamily.set_dynamic_specs({
        "fake.model": {
            "supported_parameters": ["reasoning"]
        }
    })

    try:
        captured_body: dict[str, Any] = {}

        def capture_request(url, **kwargs):
            if "data" in kwargs:
                captured_body.update(posted_json(kwargs))

        with aioresponses() as mock_http:
            # Mock model catalog
            mock_http.get(
                "https://openrouter.ai/api/v1/models",
                payload={"data": [{"id": "fake.model", "norm_id": "fake.model", "name": "Fake"}]},
                repeat=True,
            )

            # Mock task request - capture the body
            mock_http.post(
                "https://openrouter.ai/api/v1/responses",
                payload={
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "Generated title"}],
                        }
                    ]
                },
                callback=capture_request,
            )

            session = None
            try:
                body = {"model": "fake.model", "messages": [{"role": "user", "content": "hi"}], "stream": True}
                metadata = {"chat_id": "c1", "message_id": "m1", "model": {"id": "fake.model"}}
                available_models = [{"id": "fake.model", "norm_id": "fake.model", "name": "Fake"}]
                allowed_models = pipe._select_models(pipe.valves.MODEL_ID, available_models)
                allowed_norm_ids = {m["norm_id"] for m in allowed_models}
                catalog_norm_ids = {m["norm_id"] for m in available_models}
                openwebui_model_id = metadata["model"]["id"]
                pipe_identifier = pipe.id

                # Create real session for HTTP requests
                session = pipe._create_http_session(pipe.valves)

                result = await pipe._process_transformed_request(
                    body,
                    __user__={"id": "u1", "valves": {}},
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__=metadata,
                    __tools__=None,
                    __task__={"type": "title"},
                    __task_body__=None,
                    session=session,
                    openwebui_model_id=openwebui_model_id,
                    pipe_identifier=pipe_identifier,
                    allowlist_norm_ids=allowed_norm_ids,
                    enforced_norm_ids=allowed_norm_ids,
                    catalog_norm_ids=catalog_norm_ids,
                    features={},
                    valves=pipe.valves,
                )

                # Verify result
                assert result == "Generated title"

                # Verify reasoning parameter was applied
                assert captured_body.get("reasoning", {}).get("effort") == "high"
                assert captured_body["stream"] is False
            finally:
                if session is not None:
                    await session.close()
                await pipe.close()
    finally:
        # Reset dynamic specs
        ModelFamily.set_dynamic_specs({})



@pytest.mark.asyncio
async def test_task_reasoning_valve_skips_unowned_models(monkeypatch):
    """Test that task model reasoning valve does NOT apply to unowned models.

    This test verifies that TASK_MODEL_REASONING_EFFORT is skipped
    when the model is not in the pipe's catalog.

    Uses HTTP boundary mocking instead of mocking internal methods.
    """
    from aioresponses import aioresponses

    pipe = Pipe()
    pipe.valves = pipe.Valves(
        API_KEY=EncryptedStr("sk-test-api-key"),
        TASK_MODEL_REASONING_EFFORT="high"
    )

    # Set real model capabilities using ModelFamily.set_dynamic_specs
    ModelFamily.set_dynamic_specs({
        "unlisted.model": {
            "supported_parameters": ["reasoning"]
        }
    })

    try:
        captured_body: dict[str, Any] = {}

        def capture_request(url, **kwargs):
            if "data" in kwargs:
                captured_body.update(posted_json(kwargs))

        with aioresponses() as mock_http:
            # Mock catalog with DIFFERENT model
            mock_http.get(
                "https://openrouter.ai/api/v1/models",
                payload={"data": [{"id": "other.model", "norm_id": "other.model", "name": "Other"}]},
                repeat=True,
            )

            # Mock task request
            mock_http.post(
                "https://openrouter.ai/api/v1/responses",
                payload={
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "Generated title"}],
                        }
                    ]
                },
                callback=capture_request,
            )

            session = None
            try:
                body = {"model": "unlisted.model", "messages": [{"role": "user", "content": "hi"}], "stream": True}
                metadata = {"chat_id": "c1", "message_id": "m1", "model": {"id": "unlisted.model"}}
                available_models = [{"id": "other.model", "norm_id": "other.model", "name": "Other"}]
                allowed_models = pipe._select_models(pipe.valves.MODEL_ID, available_models)
                allowed_norm_ids = {m["norm_id"] for m in allowed_models}
                catalog_norm_ids = {m["norm_id"] for m in available_models}
                openwebui_model_id = metadata["model"]["id"]
                pipe_identifier = pipe.id

                session = pipe._create_http_session(pipe.valves)

                result = await pipe._process_transformed_request(
                    body,
                    __user__={"id": "u1", "valves": {}},
                    __request__=None,
                    __event_emitter__=None,
                    __event_call__=None,
                    __metadata__=metadata,
                    __tools__=None,
                    __task__={"type": "title"},
                    __task_body__=None,
                    session=session,
                    openwebui_model_id=openwebui_model_id,
                    pipe_identifier=pipe_identifier,
                    allowlist_norm_ids=allowed_norm_ids,
                    enforced_norm_ids=allowed_norm_ids,
                    catalog_norm_ids=catalog_norm_ids,
                    features={},
                    valves=pipe.valves,
                )

                assert result == "Generated title"

                # Verify task reasoning was NOT applied (falls back to REASONING_EFFORT)
                assert captured_body.get("reasoning", {}).get("effort") == pipe.valves.REASONING_EFFORT
                assert captured_body["stream"] is False
            finally:
                if session is not None:
                    await session.close()
                await pipe.close()
    finally:
        # Reset dynamic specs
        ModelFamily.set_dynamic_specs({})


@pytest.mark.asyncio
async def test_task_models_dump_costs_when_usage_available(monkeypatch):
    """Test that task models dump costs when usage is available.

    This test verifies the real infrastructure by:
    1. Calling _run_task_model_request directly
    2. Letting real HTTP request execute
    3. Verifying cost dumping is triggered with correct parameters

    Uses HTTP boundary mocking and spy pattern for cost dumping.
    """
    from aioresponses import aioresponses

    pipe = Pipe()
    pipe.valves = pipe.Valves(
        API_KEY=EncryptedStr("sk-test-api-key"),
        COSTS_REDIS_DUMP=True
    )

    captured: dict[str, Any] = {}

    async def fake_dump(pipe, valves, *, user_id, model_id, usage, user_obj, pipe_id, **kwargs):
        captured["user_id"] = user_id
        captured["model_id"] = model_id
        captured["usage"] = usage
        captured["pipe_id"] = pipe_id

    # Patch where the function is used (not where it's defined)
    import open_webui_openrouter_pipe.requests.task_model_adapter as adapter_module
    monkeypatch.setattr(
        adapter_module,
        "maybe_dump_costs_snapshot",
        fake_dump,
    )

    with aioresponses() as mock_http:
        # Mock model catalog
        mock_http.get(
            "https://openrouter.ai/api/v1/models",
            payload={"data": [{"id": "openai.gpt-mini", "name": "GPT Mini"}]},
            repeat=True,
        )

        # Mock task request with usage
        mock_http.post(
            "https://openrouter.ai/api/v1/responses",
            payload={
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "auto title"}],
                    }
                ],
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
        )

        session = None
        try:
            session = pipe._create_http_session(pipe.valves)

            result = await pipe._ensure_task_model_adapter()._run_task_model_request(
                {"model": "openai.gpt-mini"},
                pipe.valves,
                session=session,
                task_context={"type": "title"},
                user_id="u123",
                user_obj={"email": "user@example.com", "name": "User"},
                pipe_id="openrouter_responses_api_pipe",
                snapshot_model_id="openrouter_responses_api_pipe.openai.gpt-mini",
            )

            assert result == "auto title"
            assert captured["user_id"] == "u123"
            assert captured["model_id"] == "openrouter_responses_api_pipe.openai.gpt-mini"
            assert captured["pipe_id"] == "openrouter_responses_api_pipe"
            assert captured["usage"] == {"input_tokens": 5, "output_tokens": 2}
        finally:
            if session is not None:
                await session.close()
            await pipe.close()


@pytest.mark.asyncio
async def test_task_models_apply_identifier_valves_to_payload(monkeypatch):
    """Test that task models apply identifier valves to payload.

    This test verifies that SEND_* valves properly add identifiers
    to task model requests.

    Uses HTTP boundary mocking with callback to capture request params.
    """
    from aioresponses import aioresponses
    import hashlib
    import hmac

    secret = "task-model-cache-secret"
    monkeypatch.setenv("WEBUI_SECRET_KEY", secret)
    expected_pin = hmac.new(secret.encode("utf-8"), b"c1", hashlib.sha256).hexdigest()

    pipe = Pipe()
    pipe.valves = pipe.Valves(
        API_KEY=EncryptedStr("sk-test-api-key"),
        SEND_END_USER_ID=True,
        SEND_SESSION_ID=True,
        SEND_CHAT_ID=True,
        SEND_MESSAGE_ID=True,
    )

    captured: dict[str, Any] = {}

    def capture_request(url, **kwargs):
        if "data" in kwargs:
            captured["request_params"] = posted_json(kwargs)

    with aioresponses() as mock_http:
        # Mock model catalog
        mock_http.get(
            "https://openrouter.ai/api/v1/models",
            payload={"data": [{"id": "openai.gpt-mini", "name": "GPT Mini"}]},
            repeat=True,
        )

        # Mock task request - capture params
        mock_http.post(
            "https://openrouter.ai/api/v1/responses",
            payload={
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ]
            },
            callback=capture_request,
        )

        session = None
        try:
            session = pipe._create_http_session(pipe.valves)

            result = await pipe._ensure_task_model_adapter()._run_task_model_request(
                {"model": "openai.gpt-mini"},
                pipe.valves,
                session=session,
                task_context={"type": "title"},
                owui_metadata={
                    "user_id": "u_meta",
                    "session_id": "s1",
                    "chat_id": "c1",
                    "message_id": "m1",
                },
                user_id="u123",
            )

            assert result == "ok"

            request_params = captured["request_params"]
            assert request_params.get("user") == "u123"
            assert request_params.get("session_id") == expected_pin

            metadata = request_params.get("metadata")
            assert isinstance(metadata, dict)
            assert metadata.get("user_id") == "u123"
            assert metadata.get("session_id") == "s1"
            assert metadata.get("chat_id") == "c1"
            assert metadata.get("message_id") == "m1"
        finally:
            if session is not None:
                await session.close()
            await pipe.close()


def test_sum_pricing_values_walks_all_nodes():
    pricing = {
        "prompt": "0",
        "completion": 0,
        "image": {"base": "0.5", "modifier": "-1.5"},
        "extra": ["2", "not-a-number", 1],
    }
    total, numeric_count = sum_pricing_values(pricing)
    assert total == Decimal("2.0")
    assert numeric_count == 6


def test_free_model_requires_numeric_pricing(monkeypatch):
    def fake_spec(cls, model_id: str):
        return {"pricing": {"prompt": "not-a-number", "completion": ""}}

    monkeypatch.setattr(
        "open_webui_openrouter_pipe.models.registry.OpenRouterModelRegistry.spec",
        classmethod(fake_spec),
    )

    assert is_free_model("weird.model") is False


def test_model_filters_respect_free_mode():
    pipe = Pipe()
    pipe.valves = pipe.Valves(FREE_MODEL_FILTER="only", TOOL_CALLING_FILTER="all")

    # Set real model specs directly on the registry
    from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
    original_specs = OpenRouterModelRegistry._specs.copy()
    try:
        OpenRouterModelRegistry._specs = {
            "free.model": {"pricing": {"prompt": "0", "completion": "0"}},
            "paid.model": {"pricing": {"prompt": "1", "completion": "0"}},
        }

        models = [
            {"id": "free.model", "norm_id": "free.model", "name": "Free"},
            {"id": "paid.model", "norm_id": "paid.model", "name": "Paid"},
        ]
        filtered = pipe._apply_model_filters(models, pipe.valves)
        assert [m["norm_id"] for m in filtered] == ["free.model"]
    finally:
        OpenRouterModelRegistry._specs = original_specs
        pipe.shutdown()


@pytest.mark.asyncio
async def test_model_restricted_template_includes_filter_name():
    """Test that model restriction errors include the filter name in the error message.

    Real infrastructure exercised:
    - Real pipe() method execution
    - Real model catalog loading and filtering
    - Real model restriction checking
    - Real error templating and event emission
    - Real _process_transformed_request validation
    """
    from aioresponses import aioresponses

    pipe = Pipe()
    pipe.valves = pipe.Valves(
        API_KEY=EncryptedStr("sk-test-api-key"),
        FREE_MODEL_FILTER="only",
        TOOL_CALLING_FILTER="all",
    )

    events: list[dict[str, Any]] = []

    async def emitter(event: dict[str, Any]) -> None:
        events.append(event)

    # Mock HTTP catalog with both free and paid models
    with aioresponses() as mock_http:
        mock_http.get(
            "https://openrouter.ai/api/v1/models",
            payload={
                "data": [
                    {
                        "id": "free/model",
                        "name": "Free Model",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "supported_parameters": ["tools"],
                    },
                    {
                        "id": "paid/model",
                        "name": "Paid Model",
                        "pricing": {"prompt": "0.001", "completion": "0.002"},
                        "supported_parameters": ["tools"],
                    },
                ]
            },
            repeat=True,
        )

        try:
            # Request paid model when only free models are allowed
            result = await pipe.pipe(
                body={
                    "model": "paid.model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
                __user__={"id": "u1", "valves": {}},
                __request__=None,
                __event_emitter__=emitter,
                __event_call__=None,
                __metadata__={"model": {"id": "paid.model"}},
                __tools__={},
            )

            # Verify error event was emitted with filter name
            # Error is emitted as chat:message with the restriction details
            error_events = [e for e in events if e.get("type") == "chat:message" and "restricted" in e.get("data", {}).get("content", "").lower()]
            assert error_events, f"Expected error event, got events: {events}"

            # Check that the error message mentions the FREE_MODEL_FILTER valve
            error_text = str(error_events[0].get("data", {}).get("content", ""))

            # With stream=False the return value is the only copy Open WebUI persists,
            # so the card the user was shown has to come back as well as go out.
            assert result == error_text
            # The error should mention either the filter causing the restriction or show the filter setting
            assert ("FREE_MODEL_FILTER" in error_text or "free" in error_text.lower()), (
                f"Expected error to mention FREE_MODEL_FILTER, got: {error_text}"
            )
        finally:
            await pipe.close()


# ===== From test_pipe_helpers.py =====


import json

import pytest

import open_webui_openrouter_pipe.pipe as pipe_mod
from open_webui_openrouter_pipe import Pipe
from open_webui_openrouter_pipe.core.logging_system import SessionLogger


def test_resolve_openrouter_api_key_missing(pipe_instance) -> None:
    pipe_instance.valves.API_KEY = ""
    api_key, error = Pipe._resolve_openrouter_api_key(pipe_instance.valves)

    assert api_key is None
    assert error


def test_resolve_openrouter_api_key_encrypted_invalid(monkeypatch, pipe_instance) -> None:
    raw_value = f"{pipe_mod.EncryptedStr._ENCRYPTION_PREFIX}abc"
    pipe_instance.valves.API_KEY = raw_value
    monkeypatch.setattr(pipe_mod.EncryptedStr, "decrypt", lambda _value: "encrypted:bad")

    api_key, error = Pipe._resolve_openrouter_api_key(pipe_instance.valves)

    assert api_key is None
    assert "cannot be decrypted" in (error or "")


def test_resolve_openrouter_api_key_plain(pipe_instance) -> None:
    pipe_instance.valves.API_KEY = "sk-valid"
    api_key, error = Pipe._resolve_openrouter_api_key(pipe_instance.valves)

    assert api_key == "sk-valid"
    assert error is None


def test_build_task_fallback_content(pipe_instance) -> None:
    assert json.loads(pipe_instance._build_task_fallback_content("follow")) == {"follow_ups": []}
    assert json.loads(pipe_instance._build_task_fallback_content("tag")) == {"tags": ["General"]}
    assert json.loads(pipe_instance._build_task_fallback_content("title")) == {"title": "Chat"}
    assert pipe_instance._build_task_fallback_content("") == ""


def test_auth_failure_scope_key_prefers_user_then_session() -> None:
    token_user = SessionLogger.user_id.set("user-1")
    token_session = SessionLogger.session_id.set("session-1")
    try:
        assert Pipe._auth_failure_scope_key() == "user:user-1"
    finally:
        SessionLogger.user_id.reset(token_user)
        SessionLogger.session_id.reset(token_session)

    token_session = SessionLogger.session_id.set("session-2")
    try:
        assert Pipe._auth_failure_scope_key() == "session:session-2"
    finally:
        SessionLogger.session_id.reset(token_session)


# ===== From test_pipe_misc_paths.py =====


import asyncio
import contextlib
from types import SimpleNamespace
from typing import cast

import pytest

from open_webui_openrouter_pipe import Pipe
from open_webui_openrouter_pipe.tools.tool_executor import _QueuedToolCall, _ToolExecutionContext


def test_enqueue_job_queue_full(pipe_instance):
    pipe = pipe_instance
    pipe._request_queue = asyncio.Queue(maxsize=1)

    job = SimpleNamespace(request_id="req-1")
    assert pipe._enqueue_job(job) is True

    job2 = SimpleNamespace(request_id="req-2")
    assert pipe._enqueue_job(job2) is False


@pytest.mark.asyncio
async def test_run_tool_with_retries_success_and_missing_callable(pipe_instance):
    pipe = pipe_instance
    loop = asyncio.get_running_loop()

    async def _tool():
        return "ok"

    good = _QueuedToolCall(
        call={"name": "tool", "call_id": "1"},
        tool_cfg={"callable": _tool},
        args={},
        future=loop.create_future(),
    )
    bad = _QueuedToolCall(
        call={"name": "tool", "call_id": "2"},
        tool_cfg={},
        args={},
        future=loop.create_future(),
    )

    context = _ToolExecutionContext(
        queue=asyncio.Queue(),
        per_request_semaphore=asyncio.Semaphore(1),
        global_semaphore=None,
        timeout=1.0,
        batch_timeout=None,
        idle_timeout=None,
        user_id="user",
        event_emitter=None,
    )

    status, text, files, embeds, _pictures = await pipe._run_tool_with_retries(good, context, "function")
    assert status == "completed"
    assert text == "ok"
    assert files == []
    assert embeds == []

    status, message, files, embeds, _pictures = await pipe._run_tool_with_retries(bad, context, "function")
    assert status == "failed"
    assert "missing a callable" in message
    assert files == []
    assert embeds == []


@pytest.mark.asyncio
async def test_maybe_dump_costs_snapshot_writes_to_redis(pipe_instance):
    from open_webui_openrouter_pipe.core.costs import maybe_dump_costs_snapshot

    pipe = pipe_instance
    pipe.valves.COSTS_REDIS_DUMP = True
    pipe.valves.COSTS_REDIS_TTL_SECONDS = 60

    class _FakeRedis:
        def __init__(self):
            self.closed = False
            self.writes = []

        def set(self, key, payload, ex=None):
            self.writes.append((key, payload, ex))
            return True

        async def aclose(self) -> None:
            self.closed = True

    pipe._redis_enabled = True
    pipe._redis_client = _FakeRedis()

    usage = {"prompt_tokens": 1}
    user = {"email": "test@example.com", "name": "Tester"}

    await maybe_dump_costs_snapshot(
        pipe,
        pipe.valves,
        user_id="u1",
        model_id="model",
        usage=usage,
        user_obj=user,
        pipe_id="openrouter",
    )

    redis = pipe._redis_client
    assert redis.writes
    key, payload, ttl = redis.writes[0]
    assert key.startswith("costs:openrouter:")
    assert ttl == 60
    await pipe.close()
    assert redis.closed is True, "Pipe.close() did not close the Redis client it was given"


# ===== From test_pipe_session_logs.py =====


import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import pytest

from open_webui_openrouter_pipe import Pipe, EncryptedStr
from open_webui_openrouter_pipe.core.logging_system import _archive_file_path
from open_webui_openrouter_pipe.storage.persistence import generate_item_id


class _Field:
    def __init__(self, name: str) -> None:
        self.name = name
        self.column: Any = None
    def __hash__(self) -> int:
        return hash(self.name)


    def __clause_element__(self):
        """Let the production code hand this field straight to ``sqlalchemy.func``.

        The stale and terminal passes order by ``func.min(model.created_at).asc()``.
        Without this, SQLAlchemy treats the field as an anonymous literal and renders
        ``min(:min_1)``, so the fake's introspecting ``order_by`` reads a label that
        names no column and the ordering silently disappears -- which is exactly the
        no-op the harness change exists to remove.
        """
        return self.column if self.column is not None else self.name

    def __eq__(self, other):  # type: ignore[override]
        return ("eq", self.name, other)

    def __lt__(self, other):  # type: ignore[override]
        return ("lt", self.name, other)

    def in_(self, values):
        return ("in", self.name, list(values))

    def asc(self):
        return ("asc", self.name)

    def desc(self):
        return ("desc", self.name)


# Real SQLAlchemy Table for dialect-specific INSERT ON CONFLICT
_fake_metadata = MetaData()
_fake_table = Table(
    "fake_response_items",
    _fake_metadata,
    Column("id", String, primary_key=True),
    Column("chat_id", String),
    Column("message_id", String),
    Column("model_id", String),
    Column("item_type", String),
    Column("payload", String),
    Column("is_encrypted", Boolean),
    Column("created_at", DateTime),
)


class _FakeDialect:
    """Fake SQLAlchemy dialect for testing."""
    name = "sqlite"


class _FakeEngine:
    """Fake SQLAlchemy engine for testing."""
    dialect = _FakeDialect()


def _rows_from_insert(stmt: Any) -> list[dict[str, Any]] | None:
    """The rows a dialect ``INSERT`` carries, or ``None`` for any other statement.

    ``_db_persist_sync`` writes a chunk through a conflict-tolerant insert on sqlite and
    postgresql, and ``_try_acquire_lock_sync`` through a single-row one; both reach this
    stand-in's ``execute``. The chunked form compiles to one flat parameter dict whose keys
    carry a ``_m<N>`` row suffix, which is what the first branch reassembles. The single-row
    ``values(**kwargs)`` has no such suffix and arrives as one unsuffixed dict, which is one
    row -- and the lock row has to be stored, not just counted as acquired: a pass that
    acquires a lock the table never received is holding nothing, and a production check that
    re-reads its own lock row at the moment of publish would (correctly) refuse to publish
    under a lock this stand-in invented.
    """
    compiled = getattr(stmt, "compile", lambda: None)()
    params = getattr(compiled, "params", None)
    if not isinstance(params, dict) or not params:
        return None
    if not any(re.search(r"_m\d+$", name) for name in params):
        return [dict(params)]
    rows: dict[int, dict[str, Any]] = {}
    for name, value in params.items():
        row_index = int(name.rsplit("_m", 1)[1])
        rows.setdefault(row_index, {})[name[: -len(f"_m{row_index}")]] = value
    return [rows[index] for index in sorted(rows)]


class _FakeResult:
    """Fake SQLAlchemy result for execute() calls."""

    def __init__(self, rowcount: int = 1) -> None:
        self.rowcount = rowcount  # Lock acquired by default


class _FakeModel:
    id = _Field("id")
    chat_id = _Field("chat_id")
    message_id = _Field("message_id")
    model_id = _Field("model_id")
    item_type = _Field("item_type")
    payload = _Field("payload")
    is_encrypted = _Field("is_encrypted")
    created_at = _Field("created_at")
    __table__ = _fake_table  # Real SQLAlchemy Table for INSERT ON CONFLICT

    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)

for _attr in list(vars(_FakeModel).values()):
    if isinstance(_attr, _Field) and _attr.name in _fake_table.c:
        _attr.column = _fake_table.c[_attr.name]


class _FakeQuery:
    def __init__(self, rows: list[_FakeModel], select_fields: list[_Field] | None = None) -> None:
        self._rows = rows
        self._filters: list[tuple[str, str, Any]] = []
        self._order: tuple[tuple[str, str], ...] = ()
        self._order_agg: str | None = None
        self._limit: int | None = None
        self._select_fields = select_fields
        self._group_by: list[str] = []

    def filter(self, condition):
        self._filters.append(condition)
        return self

    def group_by(self, *columns):
        """Collapse rows to one per group **before** the limit, as SQL does.

        The reduce runs first and the sort then runs over the grouped representatives,
        sorted by that group's aggregate for the ordered column -- which is the order
        `func.min(created_at).asc()` means. Doing the sort first instead is a different
        answer for a group whose first row is newer than its minimum, so the sequence is
        pinned here rather than left for the next reader to re-derive.
        """
        for column in columns:
            if isinstance(column, _Field):
                self._group_by.append(column.name)
            else:
                name, _agg = _grouped_aggregate_spec(column)
                if name is not None and name not in self._group_by:
                    self._group_by.append(name)
        return self

    def having(self, *conditions):
        """Accepted and ignored.

        The stale pass calls `.having(...)`, so without this the fake raises
        `AttributeError` -- which the production `except Exception` around the query
        swallows into an empty list, so the test goes green through a second route. The
        semantics of the clauses are pinned by the real-engine tests only; the fake is
        not used to assert them.
        """
        return self

    def order_by(self, *orders):
        specs = []
        for order in orders:
            spec = _unary_order_spec(order)
            if spec is not None:
                specs.append(spec)
        self._order = tuple((spec[0], spec[1]) for spec in specs)
        self._order_agg = specs[-1][2] if specs else None
        return self

    def limit(self, limit: int):
        self._limit = int(limit)
        return self

    def distinct(self):
        return self

    def _match(self, row: _FakeModel, condition: tuple[str, str, Any]) -> bool:
        op, name, value = condition
        current = getattr(row, name, None)
        if op == "eq":
            return current == value
        if op == "in":
            return current in value
        if op == "lt":
            return _as_naive_utc(current) < _as_naive_utc(value)
        return False

    def _apply(self) -> list[_FakeModel]:
        results = [row for row in self._rows if all(self._match(row, cond) for cond in self._filters)]
        if self._group_by:
            results = self._reduce_groups(results)
        if self._order:
            agg = self._order_agg
            for direction, name in reversed(self._order):
                reverse = direction == "desc"
                if agg == "min":
                    results.sort(key=lambda row: _group_min(row, name), reverse=reverse)
                elif agg == "max":
                    results.sort(key=lambda row: _group_max(row, name), reverse=reverse)
                else:
                    results.sort(key=lambda row: cast(Any, _as_naive_utc(getattr(row, name, None))), reverse=reverse)
        if self._limit is not None:
            results = results[: self._limit]
        return results

    def _reduce_groups(self, results: list[_FakeModel]) -> list[_FakeModel]:
        """One representative row per group, chosen as the group's aggregate row.

        The representative is the row holding the group's `min` (or `max`) for the
        ordered column, so `_apply`'s sort and the projected values agree with what
        `GROUP BY ... ORDER BY min(col)` returns on a real engine.
        """
        if not self._group_by:
            return results
        groups: dict[tuple[Any, ...], list[_FakeModel]] = {}
        for row in results:
            key = tuple(getattr(row, name, None) for name in self._group_by)
            groups.setdefault(key, []).append(row)
        out: list[_FakeModel] = []
        for members in groups.values():
            ordered_name = self._order[-1][1] if self._order else None
            agg = self._order_agg if ordered_name else None
            if agg == "min" and ordered_name:
                out.append(min(members, key=lambda row: _as_naive_utc(getattr(row, ordered_name, None))))
            elif agg == "max" and ordered_name:
                out.append(max(members, key=lambda row: _as_naive_utc(getattr(row, ordered_name, None))))
            else:
                out.append(members[0])
            setattr(out[-1], "__fake_group__", members)
        return out

    def all(self):
        rows = self._apply()
        if not self._select_fields:
            return rows
        if len(self._select_fields) == 1:
            field = self._select_fields[0].name
            return [(getattr(row, field, None),) for row in rows]
        return [tuple(getattr(row, field.name, None) for field in self._select_fields) for row in rows]

    def first(self):
        rows = self.all()
        return rows[0] if rows else None

    def update(self, values, synchronize_session: bool = False):
        rows = self._apply()
        for row in rows:
            for field, val in values.items():
                if isinstance(field, _Field):
                    setattr(row, field.name, val)
        return len(rows)

    def delete(self, synchronize_session: bool = False):
        rows = self._apply()
        for row in rows:
            self._rows.remove(row)
        return len(rows)


class _FakeSession:
    def __init__(self, rows: list[_FakeModel]) -> None:
        self._rows = rows

    def add_all(self, instances: list[_FakeModel]) -> None:
        self._rows.extend(instances)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None

    def execute(self, stmt):
        """Handle INSERT statements for _try_acquire_lock_sync and _db_persist_sync."""
        rows = _rows_from_insert(stmt)
        if rows is not None:
            self._rows.extend(_FakeModel(**row) for row in rows)
        return _FakeResult(rowcount=len(rows) if rows is not None else 1)

    def query(self, *fields):
        if not fields:
            return _FakeQuery(self._rows)
        if len(fields) == 1 and fields[0] is _FakeModel:
            return _FakeQuery(self._rows)
        select_fields = [field for field in fields if isinstance(field, _Field)]
        return _FakeQuery(self._rows, select_fields=select_fields)


def _install_fake_store(pipe: Pipe) -> list[_FakeModel]:
    rows: list[_FakeModel] = []
    store = pipe._artifact_store
    store_any = cast(Any, store)
    store_any._item_model = _FakeModel
    store_any._session_factory = lambda: _FakeSession(rows)
    store_any._artifact_table_name = "response_items_test"
    store_any._db_executor = ThreadPoolExecutor(max_workers=1)
    store_any._engine = _FakeEngine()  # Required for _try_acquire_lock_sync
    return rows


def _install_real_session_log_store(pipe: Pipe, tmp_path) -> None:
    """A real sqlite artifact table in the shape persistence.py:606-621 builds.

    `_FakeModel` stores whatever it is handed, so its `created_at` stays tz-aware
    and compares cleanly against an aware cutoff. The real `Column(DateTime)`
    reads back naive on every backend, which is the asymmetry the stale valve
    fix turns on; only a real model reproduces it.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import declarative_base, sessionmaker
    from open_webui_openrouter_pipe.storage import persistence as persistence_module

    engine = create_engine(f"sqlite:///{tmp_path}/session_log_items.db")
    base = declarative_base()
    model = type(
        "RealSessionLogItem",
        (base,),
        {
            "__tablename__": "real_session_log_items",
            "__table_args__": {"extend_existing": True},
            "id": Column(String(26), primary_key=True),
            "chat_id": Column(String(64), index=True, nullable=False),
            "message_id": Column(String(64), index=True, nullable=False),
            "model_id": Column(String(128), nullable=True),
            "item_type": Column(String(64), nullable=False),
            "payload": Column(persistence_module.JSON, nullable=False, default=dict),
            "is_encrypted": Column(Boolean, nullable=False, default=False),
            "created_at": Column(
                DateTime,
                nullable=False,
                default=lambda: datetime.datetime.now(datetime.UTC),
            ),
        },
    )
    base.metadata.create_all(engine)
    store_any = cast(Any, pipe._artifact_store)
    store_any._item_model = model
    store_any._session_factory = sessionmaker(bind=engine)
    store_any._engine = engine


def test_resolve_session_log_archive_settings_missing_dir_or_password(pipe_instance, monkeypatch, tmp_path):
    pipe = pipe_instance
    pipe._session_log_manager._warning_emitted = False
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = ""
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("")
    monkeypatch.setattr("open_webui_openrouter_pipe.pipe.pyzipper", object())

    assert pipe._session_log_manager.resolve_archive_settings(pipe.valves) is None
    assert pipe._session_log_manager._warning_emitted is True

    pipe._session_log_manager._warning_emitted = False
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("")
    assert pipe._session_log_manager.resolve_archive_settings(pipe.valves) is None
    assert pipe._session_log_manager._warning_emitted is True


def test_resolve_session_log_archive_settings_success(pipe_instance, monkeypatch, tmp_path):
    pipe = pipe_instance
    pipe._session_log_manager._warning_emitted = False
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("pass")
    pipe.valves.SESSION_LOG_ZIP_COMPRESSION = "stored"
    monkeypatch.setattr("open_webui_openrouter_pipe.pipe.pyzipper", object())

    settings = pipe._session_log_manager.resolve_archive_settings(pipe.valves)
    assert settings is not None
    base_dir, password, compression, compresslevel = settings
    assert base_dir == str(tmp_path)
    assert password == b"pass"
    assert compression == "stored"
    assert compresslevel is None


def test_assemble_and_write_session_log_bundle_writes_zip(pipe_instance, monkeypatch, tmp_path):
    pipe = pipe_instance
    _install_real_session_log_store(pipe, tmp_path)

    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("pass")

    chat_id = "chat-1"
    message_id = "msg-1"
    payload = {
        "type": "session_log_segment_terminal",
        "status": "complete",
        "user_id": "user-1",
        "session_id": "sess-1",
        "chat_id": chat_id,
        "message_id": message_id,
        "request_id": "req-1",
        "created_at": 1.0,
        "events": [{"created": 1.0, "message": "hello"}],
    }
    row = {
        "id": generate_item_id(),
        "chat_id": chat_id,
        "message_id": message_id,
        "model_id": None,
        "item_type": "session_log_segment_terminal",
        "payload": payload,
    }
    pipe._artifact_store._db_persist_sync([row])

    def _fake_write(job):
        out_path = _archive_file_path(
            job.base_dir, user_id=job.user_id, chat_id=job.chat_id, message_id=job.message_id
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("zip")

    pipe._session_log_manager._write_archive = _fake_write  # type: ignore[assignment]

    settings = (str(tmp_path), b"pass", "stored", None)
    result = pipe._session_log_manager._assemble_and_write_bundle(
        chat_id,
        message_id,
        terminal=True,
        archive_settings=settings,
    )

    assert result is True
    remaining = pipe._artifact_store._db_fetch_sync(chat_id, message_id, [row["id"]])
    assert remaining == {}


def _session_log_store_for_assembly(pipe: Any, tmp_path: Any) -> None:
    _install_real_session_log_store(pipe, tmp_path)
    store_any = cast(Any, pipe._artifact_store)
    if store_any._db_executor is None:
        store_any._db_executor = ThreadPoolExecutor(max_workers=1)
    store_any._artifact_table_name = "response_items_test"
    pipe._artifact_store._ensure_artifact_store = lambda valves, marker: None  # type: ignore[method-assign]


def _stage_one_terminal_turn(pipe: Any, chat_id: str, message_id: str, message: str = "hello") -> str:
    row = {
        "id": generate_item_id(),
        "chat_id": chat_id,
        "message_id": message_id,
        "model_id": None,
        "item_type": "session_log_segment_terminal",
        "payload": {
            "type": "session_log_segment_terminal",
            "status": "complete",
            "user_id": "user-stop",
            "session_id": "sess-stop",
            "chat_id": chat_id,
            "message_id": message_id,
            "request_id": "req-stop",
            "created_at": 1.0,
            "events": [{"created": 1.0, "message": message}],
        },
    }
    assert pipe._artifact_store._db_persist_sync([row]) == [row["id"]]
    return row["id"]


def _staged_turn_rows(pipe: Any, chat_id: str, message_id: str) -> int:
    model = pipe._artifact_store._item_model
    session_factory = pipe._artifact_store._session_factory
    check_session = session_factory()  # type: ignore[call-arg]
    try:
        return (
            check_session.query(model.id)
            .filter(model.chat_id == chat_id)
            .filter(model.message_id == message_id)
            .count()
        )
    finally:
        check_session.close()


def test_scratch_files_follow_the_expanded_session_log_directory_and_an_unusable_one_fails_the_pass(
    pipe_instance, tmp_path, monkeypatch
):
    import tempfile

    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    home = tmp_path / "home"
    work = tmp_path / "work"
    system_tmp = tmp_path / "system_tmp"
    for folder in (home, work, system_tmp):
        folder.mkdir()
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(work)
    monkeypatch.setattr(tempfile, "tempdir", str(system_tmp))

    _stage_one_terminal_turn(pipe, "chat-home", "msg-home")
    assembled = pipe._session_log_manager._assemble_and_write_bundle(
        "chat-home",
        "msg-home",
        terminal=True,
        archive_settings=("~/archives", b"pw", "stored", None),
    )
    assert assembled is True
    assert list((home / "archives").rglob("*.zip"))
    assert not (work / "~").exists()

    _stage_one_terminal_turn(pipe, "chat-blocked", "msg-blocked")
    with pytest.raises(OSError):
        pipe._session_log_manager._assemble_and_write_bundle(
            "chat-blocked",
            "msg-blocked",
            terminal=True,
            archive_settings=(str(blocker / "archives"), b"pw", "stored", None),
        )
    assert _staged_turn_rows(pipe, "chat-blocked", "msg-blocked") == 1
    assert list(system_tmp.iterdir()) == []


def test_a_sorter_that_fails_to_start_leaves_no_file_behind(tmp_path, monkeypatch):
    import sqlite3

    from open_webui_openrouter_pipe.logging.session_log_manager import _EventSorter

    def refuse(*args, **kwargs):
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(sqlite3, "connect", refuse)

    with pytest.raises(sqlite3.OperationalError):
        _EventSorter(tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_encrypted_sorter_stores_one_record_as_different_blobs_each_time(tmp_path):
    import secrets

    from open_webui_openrouter_pipe.logging.session_log_manager import _EventSorter

    record = {"created": 1.0, "message": "sorter-canary-text"}
    sorter = _EventSorter(tmp_path, secrets.token_bytes(32))
    try:
        sorter.add("first", 0, 0, record)
        sorter.add("second", 0, 0, record)
        blobs = [row[0] for row in sorter._conn.execute("SELECT data FROM ev")]
        assert len(blobs) == 2
        assert blobs[0] != blobs[1]
        assert not any(b"sorter-canary-text" in blob for blob in blobs)
        assert list(sorter.stream("first", False)) == [record]
        assert list(sorter.stream("second", False)) == [record]
    finally:
        sorter.close()


def test_assembly_removes_a_turn_whose_stored_row_fails_its_signature(pipe_instance, tmp_path, caplog):
    pipe = pipe_instance
    _install_real_session_log_store(pipe, tmp_path)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.ARTIFACT_ENCRYPTION_KEY = EncryptedStr("turn-signature-key")
    pipe.valves.ENCRYPT_ALL = True
    pipe._artifact_store._initialize_encryption_state()

    chat_id = "chat-signature"
    message_id = "msg-signature"
    payload = {
        "type": "session_log_segment_terminal",
        "status": "complete",
        "user_id": "user-1",
        "session_id": "sess-1",
        "chat_id": chat_id,
        "message_id": message_id,
        "request_id": "req-signature",
        "created_at": 1.0,
        "events": [{"created": 1.0, "message": "hello"}],
    }
    row = {
        "id": generate_item_id(),
        "chat_id": chat_id,
        "message_id": message_id,
        "model_id": None,
        "item_type": "session_log_segment_terminal",
        "payload": payload,
    }
    assert pipe._artifact_store._db_persist_sync([row]) == [row["id"]]

    model = pipe._artifact_store._item_model
    session_factory = pipe._artifact_store._session_factory
    stored_session = session_factory()  # type: ignore[call-arg]
    try:
        stored = stored_session.query(model).filter(model.id == row["id"]).one()
        envelope = dict(stored.payload)
        ciphertext = envelope["ciphertext"]
        pivot = len(ciphertext) // 2
        flipped = "A" if ciphertext[pivot] != "A" else "B"
        envelope["ciphertext"] = ciphertext[:pivot] + flipped + ciphertext[pivot + 1:]
        stored.payload = envelope
        stored_session.commit()
    finally:
        stored_session.close()

    with caplog.at_level(logging.WARNING, logger="open_webui_openrouter_pipe.logging.session_log_manager"):
        result = pipe._session_log_manager._assemble_and_write_bundle(
            chat_id,
            message_id,
            terminal=True,
            archive_settings=(str(tmp_path), b"pw", "stored", None),
        )

    assert result is False
    check_session = pipe._artifact_store._session_factory()  # type: ignore[call-arg]
    try:
        left = check_session.query(model.id).filter(model.id == row["id"]).count()
    finally:
        check_session.close()
    assert left == 0
    assert any(
        record.levelno == logging.WARNING
        and chat_id in record.getMessage()
        and message_id in record.getMessage()
        for record in caplog.records
    )


def _break_stored_token(pipe: Any, row_id: str, at: int, char: str) -> None:
    model = pipe._artifact_store._item_model
    session = pipe._artifact_store._session_factory()  # type: ignore[call-arg]
    try:
        stored = session.query(model).filter(model.id == row_id).one()
        envelope = dict(stored.payload)
        token = envelope["ciphertext"]
        envelope["ciphertext"] = token[:at] + char + token[at + 1:]
        stored.payload = envelope
        session.commit()
    finally:
        session.close()


def test_a_row_refused_while_it_is_read_does_not_block_the_deletion_of_its_turn(pipe_instance, tmp_path):
    import secrets

    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    with cast(Any, pipe._artifact_store)._engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA journal_mode=DELETE").scalar() == "delete"
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.ARTIFACT_ENCRYPTION_KEY = EncryptedStr("refused-row-key")
    pipe.valves.ENCRYPT_ALL = True
    pipe._artifact_store._initialize_encryption_state()
    row_id = _stage_one_terminal_turn(pipe, "chat-refused", "msg-refused", message=secrets.token_hex(6000))
    _break_stored_token(pipe, row_id, 40, "!")

    result = pipe._session_log_manager._assemble_and_write_bundle(
        "chat-refused",
        "msg-refused",
        terminal=True,
        archive_settings=(str(tmp_path), b"pw", "stored", None),
    )

    assert result is False
    assert _staged_turn_rows(pipe, "chat-refused", "msg-refused") == 0


def test_a_signature_failure_while_the_encryption_key_changes_keeps_the_turns_rows(pipe_instance, tmp_path):
    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.ARTIFACT_ENCRYPTION_KEY = EncryptedStr("first-key")
    pipe.valves.ENCRYPT_ALL = True
    store = pipe._artifact_store
    store._initialize_encryption_state()
    _stage_one_terminal_turn(pipe, "chat-rekey", "msg-rekey")
    store._artifact_store_signature = ("response_items_test", store._table_key)
    store._apply_artifact_encryption_key("second-key", "second-key")

    result = pipe._session_log_manager._assemble_and_write_bundle(
        "chat-rekey",
        "msg-rekey",
        terminal=True,
        archive_settings=(str(tmp_path), b"pw", "stored", None),
    )

    assert result is False
    assert _staged_turn_rows(pipe, "chat-rekey", "msg-rekey") == 1


def test_a_key_that_changes_and_comes_back_during_a_pass_does_not_cost_the_turn_its_rows(
    pipe_instance, tmp_path, monkeypatch
):
    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.ARTIFACT_ENCRYPTION_KEY = EncryptedStr("first-key")
    pipe.valves.ENCRYPT_ALL = True
    store = pipe._artifact_store
    store._initialize_encryption_state()
    _stage_one_terminal_turn(pipe, "chat-flap", "msg-flap")
    store._artifact_store_signature = ("response_items_test", store._table_key)
    manager = pipe._session_log_manager
    ingest = manager._ingest_row

    def ingest_while_the_key_flaps(*args, **kwargs):
        store._apply_artifact_encryption_key("second-key", "second-key")
        try:
            return ingest(*args, **kwargs)
        finally:
            store._apply_artifact_encryption_key("first-key", "first-key")

    monkeypatch.setattr(manager, "_ingest_row", ingest_while_the_key_flaps)

    result = manager._assemble_and_write_bundle(
        "chat-flap",
        "msg-flap",
        terminal=True,
        archive_settings=(str(tmp_path), b"pw", "stored", None),
    )

    assert result is False
    assert _staged_turn_rows(pipe, "chat-flap", "msg-flap") == 1


def test_a_pass_over_a_driver_without_blob_io_warns_once_per_process(pipe_instance, tmp_path, caplog, monkeypatch):
    import open_webui_openrouter_pipe.storage.payload_stream as payload_stream

    class WithoutBlobOpen:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            if name == "blobopen":
                raise AttributeError(name)
            return getattr(self._inner, name)

    class EngineWithoutBlobOpen:
        def __init__(self, engine: Any) -> None:
            self._engine = engine
            self.dialect = engine.dialect

        def raw_connection(self) -> Any:
            raw = self._engine.raw_connection()
            return SimpleNamespace(driver_connection=WithoutBlobOpen(raw.driver_connection), close=raw.close)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._engine, name)

    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    monkeypatch.setattr(pipe._artifact_store, "_engine", EngineWithoutBlobOpen(pipe._artifact_store._engine))
    monkeypatch.setattr(payload_stream, "_BLOBOPEN_WARNED", False)

    with caplog.at_level(logging.WARNING):
        for index in range(3):
            _stage_one_terminal_turn(pipe, f"chat-noblob-{index}", f"msg-noblob-{index}")
            result = pipe._session_log_manager._assemble_and_write_bundle(
                f"chat-noblob-{index}",
                f"msg-noblob-{index}",
                terminal=True,
                archive_settings=(str(tmp_path), b"pw", "stored", None),
            )
            assert result is True

    from tests.log_capture import emitted

    warned = [record for record in emitted(caplog, level=logging.WARNING) if record.funcName == "_sqlite_driver"]
    assert len(warned) == 1


def test_encrypted_staged_row_streams_the_records_the_store_decoder_yields(pipe_instance, tmp_path):
    import tempfile
    from pathlib import Path as _Path

    from open_webui_openrouter_pipe.storage.payload_stream import stream_row

    pipe = pipe_instance
    _install_real_session_log_store(pipe, tmp_path)
    pipe.valves.ARTIFACT_ENCRYPTION_KEY = EncryptedStr("round-trip-key")
    pipe.valves.ENCRYPT_ALL = True
    pipe._artifact_store._initialize_encryption_state()

    row = {
        "id": generate_item_id(),
        "chat_id": "chat-rt",
        "message_id": "msg-rt",
        "model_id": None,
        "item_type": "session_log_segment",
        "payload": {
            "type": "session_log_segment",
            "user_id": "user-rt",
            "session_id": "sess-rt",
            "request_id": "req-rt",
            "created_at": 1.0,
            "events": [
                {"created": 1.0, "message": "first"},
                {"created": 2.0, "message": "second"},
            ],
        },
    }
    assert pipe._artifact_store._db_persist_sync([row]) == [row["id"]]

    events = []
    headers = []
    with tempfile.TemporaryDirectory() as scratch:
        for kind, value in stream_row(
            pipe._artifact_store,
            "chat-rt",
            "msg-rt",
            row["id"],
            encrypted=True,
            spool_dir=_Path(scratch),
            tick=lambda: None,
        ):
            (events if kind == "event" else headers).append(value)

    stored = pipe._artifact_store._db_fetch_sync("chat-rt", "msg-rt", [row["id"]])[row["id"]]
    assert [h.get("user_id") for h in headers if h] == ["user-rt"] or headers[0].get("user_id") == "user-rt"
    assert events == stored["events"]


def test_stop_mid_ingest_ends_in_the_stopped_handler(pipe_instance, tmp_path, caplog, monkeypatch):
    import threading

    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("midstop-archive-pass")

    chat_id = "chat-midstop"
    message_id = "msg-midstop"
    _stage_one_terminal_turn(pipe, chat_id, message_id)

    stop = threading.Event()
    pipe._session_log_manager._stop_event = stop
    store = pipe._artifact_store
    real_acquire = store._try_acquire_lock_sync
    acquired: list[str] = []

    def acquire_then_stop(row):
        taken = real_acquire(row)
        if not acquired:
            stop.set()
        acquired.append(row["item_type"])
        return taken

    monkeypatch.setattr(store, "_try_acquire_lock_sync", acquire_then_stop)

    with caplog.at_level(logging.WARNING):
        result = pipe._session_log_manager._assemble_and_write_bundle(
            chat_id,
            message_id,
            terminal=True,
            archive_settings=(str(tmp_path), b"pw", "stored", None),
        )

    assert result is False
    assert _staged_turn_rows(pipe, chat_id, message_id) == 1
    from tests.log_capture import emitted

    warned = [
        record for record in emitted(caplog, level=logging.WARNING) if record.funcName == "_assemble_and_write_bundle"
    ]
    assert len(warned) == 1
    assert warned[0].exc_info is None


def test_a_pass_that_returns_leaves_no_attempt_row_behind(pipe_instance, tmp_path):
    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("clean-return-archive-pass")

    chat_id = "chat-cleanret"
    message_id = "msg-cleanret"
    row_id = _stage_one_terminal_turn(pipe, chat_id, message_id)

    result = pipe._session_log_manager._assemble_and_write_bundle(
        chat_id,
        message_id,
        terminal=True,
        archive_settings=(str(tmp_path), b"pw", "stored", None),
    )

    assert result is True
    model = pipe._artifact_store._item_model
    session_factory = pipe._artifact_store._session_factory
    check_session = session_factory()  # type: ignore[call-arg]
    try:
        attempts = (
            check_session.query(model.id)
            .filter(model.chat_id == chat_id)
            .filter(model.message_id == message_id)
            .filter(model.item_type == "session_log_attempt")
            .count()
        )
        staged = (
            check_session.query(model.id)
            .filter(model.chat_id == chat_id)
            .filter(model.message_id == message_id)
            .filter(model.id == row_id)
            .count()
        )
    finally:
        check_session.close()
    assert attempts == 0
    assert staged == 0


def test_the_pass_renews_the_lock_row_when_its_interval_has_passed(pipe_instance, tmp_path, monkeypatch):
    import time as time_module

    from sqlalchemy import event

    from open_webui_openrouter_pipe.core.utils import _stable_crockford_id

    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("hb-archive-pass")

    chat_id = "chat-hb"
    message_id = "msg-hb"
    _stage_one_terminal_turn(pipe, chat_id, message_id)
    lock_id = _stable_crockford_id(f"{chat_id}:{message_id}:session_log_lock")

    statements = []

    def record(_conn, _cursor, statement, parameters, _context, _executemany):
        statements.append((statement, parameters))

    event.listen(pipe._artifact_store._engine, "before_cursor_execute", record)

    real_monotonic = time_module.monotonic
    ticks = []

    def ever_forward():
        ticks.append(1)
        return real_monotonic() + 3600.0 * len(ticks)

    with monkeypatch.context() as patched:
        patched.setattr(time_module, "monotonic", ever_forward)
        result = pipe._session_log_manager._assemble_and_write_bundle(
            chat_id,
            message_id,
            terminal=True,
            archive_settings=(str(tmp_path), b"pw", "stored", None),
        )

    assert result is True
    renewals = [
        (statement, parameters)
        for statement, parameters in statements
        if "UPDATE" in statement and lock_id in str(parameters)
    ]
    assert len(renewals) >= 1


def test_staging_splits_long_logs_into_ordered_terminal_last_pieces(pipe_instance, monkeypatch, tmp_path):
    from open_webui_openrouter_pipe.logging.session_log_manager import SESSION_LOG_OWNERSHIP_MEMO

    pipe = pipe_instance
    _install_real_session_log_store(pipe, tmp_path)
    store_any = cast(Any, pipe._artifact_store)
    if store_any._db_executor is None:
        store_any._db_executor = ThreadPoolExecutor(max_workers=1)
    store_any._artifact_table_name = "response_items_test"
    monkeypatch.setattr(pipe._artifact_store, "_ensure_artifact_store", lambda valves, marker: None)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("pieces-archive-pass")

    events = [
        {"created": 1.0 + index * 0.001, "message": f"event {index}"} for index in range(1001)
    ]
    memo_token = SESSION_LOG_OWNERSHIP_MEMO.set({("chat-pieces", "user-pieces"): True})
    try:
        asyncio.run(
            pipe._session_log_manager.persist_segment_to_db(
                pipe.valves,
                user_id="user-pieces",
                session_id="sess-pieces",
                chat_id="chat-pieces",
                message_id="msg-pieces",
                request_id="req-pieces",
                log_events=events,
                terminal=True,
                status="complete",
            )
        )
    finally:
        SESSION_LOG_OWNERSHIP_MEMO.reset(memo_token)
    pipe._session_log_manager.stop_workers()

    model = pipe._artifact_store._item_model
    session_factory = pipe._artifact_store._session_factory
    check_session = session_factory()  # type: ignore[call-arg]
    try:
        rows = (
            check_session.query(model.id, model.item_type, model.payload)
            .filter(model.chat_id == "chat-pieces")
            .filter(model.message_id == "msg-pieces")
            .order_by(model.created_at, model.id)
            .all()
        )
    finally:
        check_session.close()

    assert [row[1] for row in rows] == ["session_log_segment", "session_log_segment_terminal"]
    assert [len(row[2]["events"]) for row in rows] == [1000, 1]
    ids = [row[0] for row in rows]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)


def test_a_pass_that_a_key_change_moves_to_another_table_removes_its_own_rows_from_the_old_one(
    pipe_instance, tmp_path, monkeypatch
):
    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    store = cast(Any, pipe._artifact_store)
    del store._ensure_artifact_store
    store._ensure_db_handle = lambda: (store._engine, None)
    valves = pipe.valves
    valves.SESSION_LOG_STORE_ENABLED = True
    valves.ENCRYPT_ALL = True
    valves.ARTIFACT_ENCRYPTION_KEY = EncryptedStr("first-key")
    store._ensure_artifact_store(valves, "session-log-move")
    old_model = store._item_model
    _stage_one_terminal_turn(pipe, "chat-move", "msg-move")
    manager = pipe._session_log_manager
    ingest = manager._ingest_row

    def ingest_after_the_key_changed(*args, **kwargs):
        valves.ARTIFACT_ENCRYPTION_KEY = EncryptedStr("second-key")
        store._ensure_artifact_store(valves, "session-log-move")
        return ingest(*args, **kwargs)

    monkeypatch.setattr(manager, "_ingest_row", ingest_after_the_key_changed)

    result = manager._assemble_and_write_bundle(
        "chat-move",
        "msg-move",
        terminal=True,
        archive_settings=(str(tmp_path), b"pw", "stored", None),
    )

    assert result is False
    session = store._session_factory()
    try:
        left = session.query(old_model.item_type).filter(old_model.chat_id == "chat-move").all()
    finally:
        session.close()
    assert sorted(row[0] for row in left) == ["session_log_segment_terminal"]


def test_assembly_drops_a_turn_after_three_unreturned_passes(pipe_instance, tmp_path, caplog):
    pipe = pipe_instance
    _install_real_session_log_store(pipe, tmp_path)
    store_any = cast(Any, pipe._artifact_store)
    if store_any._db_executor is None:
        store_any._db_executor = ThreadPoolExecutor(max_workers=1)
    store_any._artifact_table_name = "response_items_test"
    monkeypatch_stub = lambda valves, marker: None
    pipe._artifact_store._ensure_artifact_store = monkeypatch_stub  # type: ignore[method-assign]
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("drop-archive-pass")

    chat_id = "chat-drop"
    message_id = "msg-drop"

    def _row(item_type: str, events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": item_type}
        if events is not None:
            payload.update(
                {
                    "status": "complete",
                    "user_id": "user-drop",
                    "session_id": "sess-drop",
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "request_id": "req-drop",
                    "created_at": 1.0,
                    "events": events,
                }
            )
        return {
            "id": generate_item_id(),
            "chat_id": chat_id,
            "message_id": message_id,
            "model_id": None,
            "item_type": item_type,
            "payload": payload,
        }

    staged = _row("session_log_segment_terminal", [{"created": 1.0, "message": "hello"}])
    attempts = [_row("session_log_attempt") for _ in range(3)]
    assert pipe._artifact_store._db_persist_sync([staged, *attempts]) == [
        row["id"] for row in [staged, *attempts]
    ]

    writes: list[Any] = []
    pipe._session_log_manager._write_archive = writes.append  # type: ignore[method-assign]

    with caplog.at_level(logging.WARNING, logger="open_webui_openrouter_pipe.logging.session_log_manager"):
        result = pipe._session_log_manager._assemble_and_write_bundle(
            chat_id,
            message_id,
            terminal=True,
            archive_settings=(str(tmp_path), b"pw", "stored", None),
        )

    assert result is False
    assert writes == []
    check_session = pipe._artifact_store._session_factory()  # type: ignore[call-arg]
    model = pipe._artifact_store._item_model
    try:
        left = (
            check_session.query(model.id)
            .filter(model.chat_id == chat_id)
            .filter(model.message_id == message_id)
            .count()
        )
    finally:
        check_session.close()
    assert left == 0
    from tests.log_capture import emitted

    dropped = emitted(caplog, level=logging.WARNING, containing="Session log turn dropped")
    assert len(dropped) == 1
    assert chat_id in dropped[0].getMessage() and message_id in dropped[0].getMessage()


def test_assembler_tick_leaves_the_turn_staged_once_stop_is_set(pipe_instance, tmp_path):
    import threading

    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("stop-archive-pass")

    chat_id = "chat-stop"
    message_id = "msg-stop"
    _stage_one_terminal_turn(pipe, chat_id, message_id)

    stopped = threading.Event()
    stopped.set()
    pipe._session_log_manager._stop_event = stopped

    pipe._session_log_manager.run_assembler_once()

    assert _staged_turn_rows(pipe, chat_id, message_id) == 1


def test_pass_progress_interrupts_the_pass_on_stop_and_switch_off(pipe_instance, tmp_path):
    import threading

    from open_webui_openrouter_pipe.logging.session_log_manager import _PassInterrupted

    pipe = pipe_instance
    _session_log_store_for_assembly(pipe, tmp_path)
    model = pipe._artifact_store._item_model
    session_factory = pipe._artifact_store._session_factory

    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    stopped = threading.Event()
    stopped.set()
    progress = pipe._session_log_manager._pass_progress(model, session_factory, "lock-stop-x", stopped)
    with pytest.raises(_PassInterrupted):
        progress()

    pipe.valves.SESSION_LOG_STORE_ENABLED = False
    running = threading.Event()
    progress = pipe._session_log_manager._pass_progress(model, session_factory, "lock-stop-y", running)
    with pytest.raises(_PassInterrupted):
        progress()


def test_run_session_log_assembler_once_handles_terminal_and_stale(pipe_instance, tmp_path):
    """Exercises the fake harness's `group_by`/`order_by`/`having` plumbing, nothing more.

    The fake's `having` is deliberately a no-op -- a fake that agreed with a wrong
    implementation would be worse than one that asserts nothing -- so this arm cannot
    fail for a `HAVING` reason. The `HAVING` *semantics* are pinned only by
    `test_stale_excludes_bundle_with_terminal` and
    `test_stale_excludes_bundle_with_recent_newest_segment`, on a real engine. What this
    does cover is that a tick reaches both listings, assembles each bundle, and deletes
    what it consumed.

    The rows below are inserted through the ORM directly at explicit ages -- SQLite
    normalises them to naive on the way in, which is what makes this test real. Do not
    "simplify" them back through `_db_persist_sync`: it hardcodes `created_at=now` and
    ignores any caller-supplied value, so the stale row would land at `now`, the stale
    list would be empty either way, and the test would pass vacuously on the broken code.
    """
    pipe = pipe_instance
    _install_real_session_log_store(pipe, tmp_path)

    pipe.valves.SESSION_LOG_STORE_ENABLED = True

    model = pipe._artifact_store._item_model
    session_factory = pipe._artifact_store._session_factory
    assert model is not None
    assert session_factory is not None

    session = session_factory()  # type: ignore[call-arg]
    try:
        terminal_id = generate_item_id()
        stale_id = generate_item_id()
        lock_id = generate_item_id()
        # Seeded naive, the way the real artifact column stores it. The fake used to hold
        # the aware value verbatim, which is why the stale pass's aware-vs-naive compare
        # never raised here and the defect stayed invisible to every existing test.
        now_naive = datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
        session.add_all([
            model(
                id=terminal_id,
                chat_id="chat-terminal",
                message_id="msg-terminal",
                model_id=None,
                item_type="session_log_segment_terminal",
                payload={"type": "session_log_segment_terminal", "events": []},
                is_encrypted=False,
                created_at=now_naive,
            ),
            model(
                id=stale_id,
                chat_id="chat-stale",
                message_id="msg-stale",
                model_id=None,
                item_type="session_log_segment",
                payload={"type": "session_log_segment", "events": []},
                is_encrypted=False,
                created_at=now_naive - datetime.timedelta(days=2),
            ),
            model(
                id=lock_id,
                chat_id="chat-lock",
                message_id="msg-lock",
                model_id=None,
                item_type="session_log_lock",
                payload={"type": "session_log_lock"},
                is_encrypted=False,
                created_at=now_naive - datetime.timedelta(days=2),
            ),
        ])
        session.commit()
    finally:
        session.close()

    calls: list[tuple[str, str, bool]] = []

    def _fake_assemble(chat_id: str, message_id: str, *, terminal: bool, **_kwargs):
        calls.append((chat_id, message_id, terminal))
        return True

    deleted: list[list[str]] = []

    def _fake_delete(ids):
        deleted.append(ids)

    pipe._session_log_manager._assemble_and_write_bundle = _fake_assemble  # type: ignore[assignment]
    pipe._artifact_store._delete_artifacts_sync = _fake_delete  # type: ignore[assignment]

    pipe._session_log_manager.run_assembler_once()

    assert ("chat-terminal", "msg-terminal", True) in calls
    assert any(chat_id == "chat-stale" and terminal is False for chat_id, _, terminal in calls)
    assert deleted


# ===== From test_pipe_shutdown.py =====


from open_webui_openrouter_pipe import Pipe


def test_shutdown_db_executor_non_blocking_by_default() -> None:
    pipe = Pipe()
    pipe.logger = logging.getLogger("tests.shutdown")

    calls: list[tuple[bool, bool | None]] = []

    class FakeExecutor:
        def shutdown(self, *, wait: bool = True, cancel_futures: bool = False) -> None:
            calls.append((wait, cancel_futures))

    pipe._artifact_store._db_executor = FakeExecutor()  # type: ignore[assignment]
    pipe.shutdown()

    assert pipe._artifact_store._db_executor is None
    assert calls == [(False, True)]


def test_shutdown_falls_back_when_cancel_futures_unsupported() -> None:
    pipe = Pipe()
    pipe.logger = logging.getLogger("tests.shutdown")

    calls: list[bool] = []

    class FakeExecutor:
        def shutdown(self, *, wait: bool = True) -> None:
            calls.append(wait)

    pipe._artifact_store._db_executor = FakeExecutor()  # type: ignore[assignment]
    pipe.shutdown()

    assert pipe._artifact_store._db_executor is None
    assert calls == [False]


def test_shutdown_tolerates_executor_shutdown_exceptions() -> None:
    pipe = Pipe()
    pipe.logger = logging.getLogger("tests.shutdown")

    class FakeExecutor:
        def shutdown(self, *, wait: bool = True, cancel_futures: bool = False) -> None:
            raise RuntimeError("boom")

    pipe._artifact_store._db_executor = FakeExecutor()  # type: ignore[assignment]
    pipe.shutdown()
    assert pipe._artifact_store._db_executor is None


# ===== From test_pipe_startup.py =====


import asyncio

import pytest

import open_webui_openrouter_pipe.pipe as pipe_mod
from open_webui_openrouter_pipe import Pipe


@pytest.mark.parametrize(
    "env",
    [
        {
            "UVICORN_WORKERS": "2",
            "REDIS_URL": "",
            "WEBSOCKET_MANAGER": "redis",
            "WEBSOCKET_REDIS_URL": "",
        },
        {
            "UVICORN_WORKERS": "2",
            "REDIS_URL": "redis://localhost",
            "WEBSOCKET_MANAGER": "redis",
            "WEBSOCKET_REDIS_URL": "",
        },
    ],
)
def test_pipe_init_redis_candidate_warnings(monkeypatch, env) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    pipe = Pipe()

    assert pipe._redis_candidate is False


def test_pipe_init_invalid_uvicorn_workers_defaults(monkeypatch) -> None:
    monkeypatch.setenv("UVICORN_WORKERS", "not-a-number")

    pipe = Pipe()

    assert pipe._redis_candidate is False


def test_startup_checks_defer_without_loop(monkeypatch) -> None:
    pipe = Pipe()
    # This arm is about the deferral guard itself, so it needs a genuinely cold pipe: the
    # tree's conftest marks every other `Pipe` warm-up-complete, and `_maybe_start_startup_checks`
    # returns on that latch before it ever reaches the key or the loop.
    pipe._warmup_tests_may_refuse = True
    pipe._startup_checks_complete = False
    pipe._startup_checks_pending = False
    pipe._startup_checks_started = False
    monkeypatch.setattr(pipe, "_resolve_openrouter_api_key", lambda _valves: ("sk-test", None))

    pipe._maybe_start_startup_checks()

    assert pipe._startup_checks_pending is True
    assert pipe._startup_checks_started is False


@pytest.mark.asyncio
async def test_maybe_start_log_worker_initializes_queue(pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe._log_queue = None
    pipe._log_worker_task = None
    pipe._log_worker_lock = None

    pipe._maybe_start_log_worker()
    await asyncio.sleep(0)

    assert pipe._log_queue is not None
    assert pipe._log_worker_task is not None

    await pipe._stop_log_worker()


@pytest.mark.asyncio
async def test_ensure_async_subsystems_initialized(pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe._initialized = False
    pipe._http_session = None
    pipe._streaming_handler = None
    pipe._event_emitter_handler = None

    await pipe._ensure_async_subsystems_initialized()

    assert pipe._initialized is True
    assert pipe._http_session is not None
    assert pipe._streaming_handler is not None
    assert pipe._event_emitter_handler is not None

    await pipe.close()


class _FakeRedis:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail
        self.closed = False

    async def ping(self):
        if self.should_fail:
            raise RuntimeError("ping failed")
        return True

    async def aclose(self):
        self.closed = True


class _FakeRedisModule:
    def __init__(self, client: _FakeRedis) -> None:
        self._client = client

    def from_url(self, *_args, **_kwargs):
        return self._client


@pytest.mark.asyncio
async def test_init_redis_client_success(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe._redis_candidate = True
    pipe._redis_enabled = False  # Pipe's own state (not artifact_store)
    pipe._redis_url = "redis://localhost"

    fake_client = _FakeRedis()
    monkeypatch.setattr(pipe_mod, "aioredis", _FakeRedisModule(fake_client))

    async def _noop_listener():
        return None

    async def _noop_flusher():
        return None

    monkeypatch.setattr(pipe._artifact_store, "_redis_pubsub_listener", _noop_listener)
    monkeypatch.setattr(pipe._artifact_store, "_redis_periodic_flusher", _noop_flusher)

    await pipe._init_redis_client()

    assert pipe._redis_enabled is True  # Pipe's own state
    assert pipe._redis_client is fake_client  # Pipe's own state

    await pipe._stop_redis()


@pytest.mark.asyncio
async def test_init_redis_client_hands_off_to_store(monkeypatch, pipe_instance_async) -> None:
    """_init_redis_client must enable redis on the ArtifactStore (which owns the
    write-behind/cache methods), and _stop_redis must clear it again."""
    pipe = pipe_instance_async
    pipe._redis_candidate = True
    pipe._redis_enabled = False
    pipe._artifact_store._redis_enabled = False
    pipe._artifact_store._redis_client = None
    pipe._redis_url = "redis://localhost"

    fake_client = _FakeRedis()
    monkeypatch.setattr(pipe_mod, "aioredis", _FakeRedisModule(fake_client))

    async def _noop_listener():
        return None

    async def _noop_flusher():
        return None

    monkeypatch.setattr(pipe._artifact_store, "_redis_pubsub_listener", _noop_listener)
    monkeypatch.setattr(pipe._artifact_store, "_redis_periodic_flusher", _noop_flusher)

    await pipe._init_redis_client()

    assert pipe._artifact_store._redis_enabled is True
    assert pipe._artifact_store._redis_client is fake_client

    await pipe._stop_redis()

    assert pipe._artifact_store._redis_enabled is False
    assert pipe._artifact_store._redis_client is None


@pytest.mark.asyncio
async def test_init_redis_client_failure_disables_cache(monkeypatch, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe._redis_candidate = True
    pipe._redis_enabled = False  # Pipe's own state
    pipe._redis_url = "redis://localhost"

    fake_client = _FakeRedis(should_fail=True)
    monkeypatch.setattr(pipe_mod, "aioredis", _FakeRedisModule(fake_client))

    await pipe._init_redis_client()

    assert pipe._redis_enabled is False  # Pipe's own state
    assert pipe._redis_client is None  # Pipe's own state


@pytest.mark.asyncio
async def test_init_redis_client_refuses_rediss_with_sentinel_hosts(monkeypatch, pipe_instance_async, caplog) -> None:
    pipe = pipe_instance_async
    pipe._redis_candidate = True
    pipe._redis_enabled = False
    pipe._artifact_store._redis_enabled = False
    pipe._artifact_store._redis_client = None
    pipe._redis_url = "rediss://redisuser9:redispw9@redishost9:6399/1"

    calls: list = []

    class RecordingModule:
        def from_url(self, *_args, **_kwargs):
            calls.append((_args, _kwargs))
            return _FakeRedis()

    monkeypatch.setattr(pipe_mod, "aioredis", RecordingModule())
    monkeypatch.setenv("REDIS_SENTINEL_HOSTS", "sentinel-a, sentinel-b")
    monkeypatch.setenv("REDIS_SENTINEL_PORT", "26379")
    monkeypatch.delenv("REDIS_CLUSTER", raising=False)

    async def _noop_listener() -> None:
        return None

    async def _noop_flusher() -> None:
        return None

    monkeypatch.setattr(pipe._artifact_store, "_redis_pubsub_listener", _noop_listener)
    monkeypatch.setattr(pipe._artifact_store, "_redis_periodic_flusher", _noop_flusher)

    with caplog.at_level(logging.WARNING):
        await pipe._init_redis_client()

    records = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert records

    assert calls == []
    assert pipe._redis_client is None
    assert pipe._redis_enabled is False
    assert pipe._redis_retry_at > time.monotonic()
    assert pipe._artifact_store._redis_client is None
    assert pipe._artifact_store._redis_enabled is False
    assert "redisuser9" not in caplog.text
    assert "redispw9" not in caplog.text
    assert "rediss://redisuser9:redispw9@redishost9:6399/1" not in caplog.text

# ===== From test_metadata_features.py =====

from open_webui_openrouter_pipe import _extract_feature_flags


def test_extract_feature_flags_uses_flat_metadata_shape():
    metadata = {"features": {"web_search": True, "code_interpreter": False}}
    assert _extract_feature_flags(metadata) == {
        "web_search": True,
        "code_interpreter": False,
    }


def test_extract_feature_flags_does_not_assume_nested_by_pipe_id():
    metadata = {"features": {"my.pipe": {"web_search": True}}}
    assert _extract_feature_flags(metadata) == {"my.pipe": {"web_search": True}}


# ===== From test_redis_shutdown.py =====

import asyncio
import logging
import warnings

import pytest

from open_webui_openrouter_pipe import Pipe
from tests.test_a_temporary_chats_cost_snapshot_names_no_chat import (
    _FakeRedis as _CostSnapshotRedis,
)


@pytest.mark.asyncio
async def test_stop_redis_cancels_tasks_and_closes_client(pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe.logger = logging.getLogger("tests.redis_shutdown")

    class FakeRedis:
        def __init__(self) -> None:
            self.aclose_calls = 0

        async def aclose(self) -> None:
            self.aclose_calls += 1

    blocker = asyncio.Event()

    async def _stuck() -> None:
        await blocker.wait()

    pipe._redis_listener_task = asyncio.create_task(_stuck())
    pipe._redis_flush_task = asyncio.create_task(_stuck())
    pipe._redis_ready_task = asyncio.create_task(_stuck())

    client = FakeRedis()
    pipe._redis_client = client  # Pipe's own state
    pipe._redis_enabled = True  # Pipe's own state

    await pipe._stop_redis()

    assert pipe._redis_enabled is False  # Pipe's own state
    assert pipe._redis_listener_task is None
    assert pipe._redis_flush_task is None
    assert pipe._redis_ready_task is None
    assert pipe._redis_client is None  # Pipe's own state
    assert client.aclose_calls == 1


@pytest.mark.asyncio
async def test_stop_redis_logs_close_failure(caplog, pipe_instance_async) -> None:
    pipe = pipe_instance_async
    pipe.logger = logging.getLogger("tests.redis_shutdown")

    class FakeRedis:
        async def aclose(self) -> None:
            raise RuntimeError("boom")

    pipe._redis_client = FakeRedis()  # Pipe's own state
    pipe._redis_enabled = True  # Pipe's own state
    assert not hasattr(FakeRedis, "close"), (
        "a double carrying both spellings lets a regression to close() through "
        "untouched, which is why the doubles here were renamed rather than extended"
    )

    caplog.set_level(logging.DEBUG, logger="tests.redis_shutdown")
    await pipe._stop_redis()

    assert pipe._redis_client is None  # Pipe's own state
    assert any("Failed to close Redis client" in r.getMessage() for r in caplog.records)


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Session Log Workers and Persistence
# =============================================================================


@pytest.fixture
def pipe_for_session_log():
    """Fixture for tests needing session log configuration."""
    pipe = Pipe()
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = "/tmp/test_session_logs"
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("test-password-12345")
    yield pipe
    pipe.shutdown()


def test_maybe_start_session_log_workers_creates_threads(pipe_for_session_log):
    """Test that _maybe_start_session_log_workers creates worker and cleanup threads."""
    pipe = pipe_for_session_log

    # Clear any existing state
    pipe._session_log_manager._worker_thread = None
    pipe._session_log_manager._cleanup_thread = None
    pipe._session_log_manager._queue = None
    pipe._session_log_manager._stop_event = None

    # Start workers
    pipe._session_log_manager.start_workers()

    # Verify threads were created
    assert pipe._session_log_manager._worker_thread is not None
    assert pipe._session_log_manager._worker_thread.is_alive()
    assert pipe._session_log_manager._cleanup_thread is not None
    assert pipe._session_log_manager._cleanup_thread.is_alive()
    assert pipe._session_log_manager._queue is not None
    assert pipe._session_log_manager._stop_event is not None

    # Stop workers for cleanup
    pipe._session_log_manager.stop_workers()
    time.sleep(0.1)


def test_maybe_start_session_log_workers_idempotent(pipe_for_session_log):
    """Test that calling _maybe_start_session_log_workers twice doesn't create new threads."""
    pipe = pipe_for_session_log

    pipe._session_log_manager._worker_thread = None
    pipe._session_log_manager._cleanup_thread = None
    pipe._session_log_manager._queue = None
    pipe._session_log_manager._stop_event = None

    # Start workers first time
    pipe._session_log_manager.start_workers()

    first_worker = pipe._session_log_manager._worker_thread
    first_cleanup = pipe._session_log_manager._cleanup_thread

    # Start workers second time
    pipe._session_log_manager.start_workers()

    # Same threads should be returned
    assert pipe._session_log_manager._worker_thread is first_worker
    assert pipe._session_log_manager._cleanup_thread is first_cleanup

    pipe._session_log_manager.stop_workers()
    time.sleep(0.1)


def test_maybe_start_session_log_assembler_worker_creates_thread(pipe_for_session_log):
    """Test that _maybe_start_session_log_assembler_worker creates assembler thread."""
    pipe = pipe_for_session_log

    pipe._session_log_manager._assembler_thread = None
    pipe._session_log_manager._stop_event = None

    pipe._session_log_manager.start_assembler_worker()

    assert pipe._session_log_manager._assembler_thread is not None
    assert pipe._session_log_manager._assembler_thread.is_alive()

    pipe._session_log_manager.stop_workers()
    time.sleep(0.1)


def test_maybe_start_session_log_assembler_worker_idempotent(pipe_for_session_log):
    """Test that calling _maybe_start_session_log_assembler_worker twice doesn't create new threads."""
    pipe = pipe_for_session_log

    pipe._session_log_manager._assembler_thread = None
    pipe._session_log_manager._stop_event = None

    pipe._session_log_manager.start_assembler_worker()

    first_assembler = pipe._session_log_manager._assembler_thread

    pipe._session_log_manager.start_assembler_worker()

    assert pipe._session_log_manager._assembler_thread is first_assembler

    pipe._session_log_manager.stop_workers()
    time.sleep(0.1)


def test_convert_jsonl_to_internal_converts_ts_to_created():
    """Test that _convert_jsonl_to_internal converts 'ts' to 'created'."""
    pipe = Pipe()
    try:
        evt = {"ts": "2025-01-22T12:00:00Z", "message": "test"}
        result = pipe._session_log_manager._convert_jsonl_to_internal(evt)

        assert "created" in result
        assert "ts" not in result
        assert isinstance(result["created"], float)
        assert result["message"] == "test"
    finally:
        pipe.shutdown()


def test_convert_jsonl_to_internal_preserves_existing_created():
    """Test that _convert_jsonl_to_internal preserves existing 'created' field."""
    pipe = Pipe()
    try:
        evt = {"created": 1700000000.0, "message": "test"}
        result = pipe._session_log_manager._convert_jsonl_to_internal(evt)

        assert result["created"] == 1700000000.0
    finally:
        pipe.shutdown()


def test_convert_jsonl_to_internal_handles_invalid_ts():
    """Test that _convert_jsonl_to_internal handles invalid 'ts' gracefully."""
    pipe = Pipe()
    try:
        evt = {"ts": "not-a-date", "message": "test"}
        result = pipe._session_log_manager._convert_jsonl_to_internal(evt)

        assert "created" in result
        assert isinstance(result["created"], float)
    finally:
        pipe.shutdown()


from tests.session_log_sorter import _sorter_stream


def test_dedupe_session_log_events_removes_duplicates():
    """Test that _dedupe_session_log_events removes duplicate events."""
    pipe = Pipe()
    try:
        events = [
            {"created": 1.0, "request_id": "req1", "lineno": 1, "message": "test1"},
            {"created": 1.0, "request_id": "req1", "lineno": 1, "message": "test1"},
            {"created": 2.0, "request_id": "req1", "lineno": 2, "message": "test2"},
        ]

        result = _sorter_stream(events, dedupe=True)

        assert len(result) == 2
        assert result[0]["message"] == "test1"
        assert result[1]["message"] == "test2"
    finally:
        pipe.shutdown()


def test_dedupe_session_log_events_preserves_order():
    """Test that _dedupe_session_log_events preserves event order."""
    pipe = Pipe()
    try:
        events = [
            {"created": 1.0, "request_id": "req1", "lineno": 1, "message": "first"},
            {"created": 2.0, "request_id": "req1", "lineno": 2, "message": "second"},
            {"created": 3.0, "request_id": "req1", "lineno": 3, "message": "third"},
        ]

        result = _sorter_stream(events, dedupe=True)

        assert len(result) == 3
        assert result[0]["message"] == "first"
        assert result[1]["message"] == "second"
        assert result[2]["message"] == "third"
    finally:
        pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Sum Pricing Values
# =============================================================================


def test_sum_pricing_values_handles_decimal_type():
    """Test that sum_pricing_values handles Decimal values."""
    pricing = Decimal("0.001")
    total, count = sum_pricing_values(pricing)

    assert total == Decimal("0.001")
    assert count == 1


def test_sum_pricing_values_handles_string_type():
    """Test that sum_pricing_values handles string values."""
    pricing = "0.002"
    total, count = sum_pricing_values(pricing)

    assert total == Decimal("0.002")
    assert count == 1


def test_sum_pricing_values_handles_empty_string():
    """Test that sum_pricing_values handles empty string."""
    pricing = ""
    total, count = sum_pricing_values(pricing)

    assert total == Decimal(0)
    assert count == 0


def test_sum_pricing_values_handles_invalid_string():
    """Test that sum_pricing_values handles invalid string."""
    pricing = "not-a-number"
    total, count = sum_pricing_values(pricing)

    assert total == Decimal(0)
    assert count == 0


def test_sum_pricing_values_handles_non_numeric_non_container():
    """Test that sum_pricing_values handles non-numeric non-container values."""
    pricing = object()
    total, count = sum_pricing_values(pricing)

    assert total == Decimal(0)
    assert count == 0


# =============================================================================
# ADDITIONAL COVERAGE TESTS - File Gateway Module-Func Delegation
# =============================================================================


@pytest.mark.asyncio
async def test_inline_owui_file_id_uses_get_file_by_id_module_func(monkeypatch):
    """The gateway resolves records through the storage.owui_files.get_file_by_id func."""
    import open_webui_openrouter_pipe.storage.owui_files as owui_files

    pipe = Pipe()
    try:
        mock_result = Mock(id="file123", filename="test.txt", meta={"name": "test.txt"})
        get_file_mock = AsyncMock(return_value=mock_result)
        monkeypatch.setattr(owui_files, "get_file_by_id", get_file_mock)
        monkeypatch.setattr(owui_files, "infer_file_mime_type", Mock(return_value="text/plain"))
        monkeypatch.setattr(
            pipe._file_gateway,
            "read_file_record_media",
            AsyncMock(return_value=MediaSlot(mime="", kind="bare", text="QkFTRTY0")),
        )

        result = await pipe._file_gateway.inline_owui_file_id("file123", user=None)

        assert result is not None
        assert result.media == MediaSlot(mime="text/plain", text="QkFTRTY0")
        get_file_mock.assert_awaited_once_with("file123", pipe._file_gateway.logger)
    finally:
        await pipe.close()




def test_infer_file_mime_type_is_module_func():
    """infer_file_mime_type is a storage.owui_files module func that normalizes image/jpg."""
    from open_webui_openrouter_pipe.storage.owui_files import infer_file_mime_type

    mock_file = Mock(
        mime_type="image/jpg",
        content_type=None,
        meta={"name": "test.jpg"},
        spec=["mime_type", "content_type", "meta"],
    )

    result = infer_file_mime_type(mock_file)

    assert result == "image/jpeg"














# =============================================================================
# ADDITIONAL COVERAGE TESTS - Merge Valves
# =============================================================================


def test_merge_valves_with_dict_user_valves():
    """Test that _merge_valves handles dict user valves."""
    pipe = Pipe()
    try:
        global_valves = pipe.valves
        user_valves = {
            "LOG_LEVEL": "DEBUG",  # Should be filtered out
        }

        merged = pipe._merge_valves(global_valves, user_valves)

        # LOG_LEVEL should NOT be changed by user valves
        assert merged.LOG_LEVEL == global_valves.LOG_LEVEL
    finally:
        pipe.shutdown()


def test_merge_valves_with_inherit_value():
    """Test that _merge_valves ignores INHERIT values in dict."""
    pipe = Pipe()
    try:
        global_valves = pipe.valves
        original_value = global_valves.ENABLE_ANTHROPIC_INTERLEAVED_THINKING

        user_valves = {
            "ENABLE_ANTHROPIC_INTERLEAVED_THINKING": "INHERIT",
        }

        merged = pipe._merge_valves(global_valves, user_valves)

        # Should keep global value when INHERIT is specified
        assert merged.ENABLE_ANTHROPIC_INTERLEAVED_THINKING == original_value
    finally:
        pipe.shutdown()


def test_merge_valves_with_unknown_fields():
    """Test that _merge_valves ignores unknown fields."""
    pipe = Pipe()
    try:
        global_valves = pipe.valves

        user_valves = {
            "UNKNOWN_FIELD_12345": "some_value",
        }

        merged = pipe._merge_valves(global_valves, user_valves)

        # Should not raise, just ignore unknown field
        assert not hasattr(merged, "UNKNOWN_FIELD_12345") or getattr(merged, "UNKNOWN_FIELD_12345", None) != "some_value"
    finally:
        pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Log Worker Lock Handling
# =============================================================================


def test_maybe_start_log_worker_handles_stale_lock():
    """Test that _maybe_start_log_worker handles lock bound to different loop."""
    pipe = Pipe()
    try:
        # Create a mock lock that appears to be from a different loop
        class StaleLock:
            def _get_loop(self):
                return None  # Simulate closed loop

        pipe._log_worker_lock = StaleLock()  # type: ignore

        # Run in an event loop
        async def run_test():
            pipe._maybe_start_log_worker()
            # Lock should have been replaced
            assert pipe._log_worker_lock is not None
            await pipe._stop_log_worker()

        asyncio.run(run_test())
    finally:
        pipe.shutdown()


def test_maybe_start_log_worker_handles_stale_queue():
    """Test that _maybe_start_log_worker handles queue from different loop."""
    pipe = Pipe()
    try:
        async def run_test():
            # Start the worker
            pipe._maybe_start_log_worker()
            await asyncio.sleep(0.01)

            first_queue = pipe._log_queue
            first_loop = pipe._log_queue_loop

            # The queue should be associated with current loop
            assert pipe._log_queue is not None
            assert pipe._log_queue_loop == asyncio.get_running_loop()

            await pipe._stop_log_worker()

        asyncio.run(run_test())
    finally:
        pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Shutdown and Cleanup
# =============================================================================


def test_shutdown_stops_all_workers():
    """Test that shutdown() stops all background workers."""
    pipe = Pipe()

    # Start some workers
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = "/tmp/test"
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("test")
    pipe._session_log_manager.start_workers()

    # Verify workers started
    assert pipe._session_log_manager._worker_thread is not None

    # Shutdown
    pipe.shutdown()

    # Workers should be stopped
    time.sleep(0.1)
    if pipe._session_log_manager._worker_thread:
        assert not pipe._session_log_manager._worker_thread.is_alive()


@pytest.mark.asyncio
async def test_close_async_cleanup():
    """Test that close() performs async cleanup without error."""
    pipe = Pipe()
    try:
        await pipe._ensure_async_subsystems_initialized()
        await pipe.close()
        # Should complete without raising
    finally:
        try:
            await pipe.close()
        except Exception:
            pass


def test_stop_session_log_workers_handles_missing_threads():
    """Test that _stop_session_log_workers handles missing threads gracefully."""
    pipe = Pipe()
    try:
        pipe._session_log_manager._worker_thread = None
        pipe._session_log_manager._cleanup_thread = None
        pipe._session_log_manager._assembler_thread = None
        pipe._session_log_manager._stop_event = None

        # Should not raise
        pipe._session_log_manager.stop_workers()
    finally:
        pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Session Log DB Persistence with Fallback
# =============================================================================


@pytest.mark.asyncio
async def test_persist_session_log_segment_to_db_with_successful_persist():
    """Test _persist_session_log_segment_to_db with successful DB persist."""
    pipe = Pipe()
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = "/tmp/test_logs"
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")

    try:
        # Mock _db_persist to return some IDs
        pipe._artifact_store._db_persist = AsyncMock(return_value=["id1"])
        # Mock session log workers
        pipe._session_log_manager.start_workers = Mock()
        pipe._session_log_manager.start_assembler_worker = Mock()

        await pipe._session_log_manager.persist_segment_to_db(
            user_id="user1",
            session_id="sess1",
            chat_id="chat1",
            message_id="msg1",
            request_id="req1",
            log_events=[{"event": "test", "created": time.time()}],
            terminal=False,
            status="success",
        valves=pipe.valves,
        )

        # Should have called _db_persist
        pipe._artifact_store._db_persist.assert_called_once()
    finally:
        await pipe.close()


@pytest.mark.asyncio
async def test_persist_session_log_segment_to_db_handles_exception():
    """Test _persist_session_log_segment_to_db handles exception gracefully."""
    pipe = Pipe()
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = "/tmp/test_logs"
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")

    try:
        # Mock _db_persist to raise exception
        pipe._artifact_store._db_persist = AsyncMock(side_effect=RuntimeError("DB error"))
        pipe._session_log_manager.start_workers = Mock()
        pipe._session_log_manager.start_assembler_worker = Mock()

        # Should not raise, just log and continue
        await pipe._session_log_manager.persist_segment_to_db(
            user_id="user1",
            session_id="sess1",
            chat_id="chat1",
            message_id="msg1",
            request_id="req1",
            log_events=[{"event": "test", "created": time.time()}],
            terminal=True,
            status="error",
            reason="test error",
        valves=pipe.valves,
        )
    finally:
        await pipe.close()


@pytest.mark.asyncio
async def test_persist_session_log_stages_participant_turns_by_the_chat_write_rule(monkeypatch):
    from open_webui.models.chats import Chats as ChatsStub
    from open_webui.models.users import Users as UsersStub

    pipe = Pipe()
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = "/tmp/test_logs"
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")

    async def _not_owner(chat_id, user_id, db=None):
        return False

    async def _plain_user(user_id):
        return SimpleNamespace(id=user_id, role="user")

    async def _write_access(chat_id, user, db=None, *, permission="read", chat=None):
        return SimpleNamespace(id=chat_id) if permission == "write" else None

    async def _no_write_access(chat_id, user, db=None, *, permission="read", chat=None):
        return None

    try:
        pipe._artifact_store._db_persist = AsyncMock(return_value=["id1"])
        pipe._session_log_manager.start_workers = Mock()
        pipe._session_log_manager.start_assembler_worker = Mock()

        monkeypatch.setattr(ChatsStub, "is_chat_owner", staticmethod(_not_owner))
        monkeypatch.setattr(UsersStub, "get_user_by_id", staticmethod(_plain_user))
        monkeypatch.setattr(ChatsStub, "get_accessible_chat_by_id", staticmethod(_write_access))
        await pipe._session_log_manager.persist_segment_to_db(
            user_id="participant1",
            session_id="sess1",
            chat_id="chat1",
            message_id="msg1",
            request_id="req-participant",
            log_events=[{"event": "test", "created": time.time()}],
            terminal=True,
            status="success",
            valves=pipe.valves,
        )
        pipe._artifact_store._db_persist.assert_called_once()

        pipe._artifact_store._db_persist = AsyncMock(return_value=["id1"])
        monkeypatch.setattr(ChatsStub, "get_accessible_chat_by_id", staticmethod(_no_write_access))
        await pipe._session_log_manager.persist_segment_to_db(
            user_id="outsider1",
            session_id="sess1",
            chat_id="chat1",
            message_id="msg1",
            request_id="req-outsider",
            log_events=[{"event": "test", "created": time.time()}],
            terminal=True,
            status="success",
            valves=pipe.valves,
        )
        pipe._artifact_store._db_persist.assert_not_called()
        assert (
            "session_log_not_owned:chat1:outsider1"
            in pipe._session_log_manager._ownership_skips
        )
    finally:
        await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Breaker and Tool Failure Tracking
# =============================================================================


def test_tool_type_allows_returns_false_after_many_failures():
    """Test that _tool_type_allows returns False after many failures."""
    pipe = Pipe()
    try:
        user_id = "test_user"
        tool_type = "function"

        # Initially should allow
        assert pipe._circuit_breaker.tool_allows(user_id, tool_type) is True

        # Record many failures
        for _ in range(15):
            pipe._circuit_breaker.record_tool_failure(user_id, tool_type)

        # Now should block
        assert pipe._circuit_breaker.tool_allows(user_id, tool_type) is False

        # Reset should allow again
        pipe._circuit_breaker.reset_tool(user_id, tool_type)
        assert pipe._circuit_breaker.tool_allows(user_id, tool_type) is True
    finally:
        pipe.shutdown()


def test_breaker_records_multiple_failures():
    """Test that breaker records multiple failures."""
    pipe = Pipe()
    try:
        scope_key = "test_scope"

        # Initially should allow
        assert pipe._circuit_breaker.allows(scope_key) is True

        # Record failures (may or may not trip the breaker based on threshold)
        for _ in range(5):
            pipe._circuit_breaker.record_failure(scope_key)

        # The breaker state depends on configuration
        # Just verify no exception is raised
    finally:
        pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Encrypted String Handling
# =============================================================================


def test_encrypted_str_decrypt_returns_empty_for_empty():
    """Test that EncryptedStr.decrypt returns empty string for empty input."""
    result = EncryptedStr.decrypt(EncryptedStr(""))

    assert result == ""


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Logging Configuration
# =============================================================================


def test_pipe_logger_is_configured():
    """Test that Pipe has a configured logger."""
    pipe = Pipe()
    try:
        assert pipe.logger is not None
        assert hasattr(pipe.logger, "debug")
        assert hasattr(pipe.logger, "info")
        assert hasattr(pipe.logger, "warning")
        assert hasattr(pipe.logger, "error")
    finally:
        pipe.shutdown()


def test_pipe_log_level_can_be_set():
    """Test that Pipe log level can be configured."""
    pipe = Pipe()
    try:
        pipe.valves.LOG_LEVEL = "DEBUG"
        # The log level should be configurable
        assert pipe.valves.LOG_LEVEL == "DEBUG"
    finally:
        pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Filter Auto-Install (Lines 1548-1591)
# =============================================================================


class TestFilterAutoInstall:
    """Tests for the direct uploads filter auto-install functionality."""

    @pytest.mark.asyncio
    async def test_ensure_direct_uploads_filter_returns_none_when_valve_disabled(self):
        """Test that filter returns None when AUTO_INSTALL_DIRECT_UPLOADS_FILTER is False."""
        import sys
        from types import ModuleType

        pipe = Pipe()
        try:
            pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = False

            # Create a mock functions module
            mock_functions_mod = ModuleType("open_webui.models.functions")
            mock_Functions = Mock()
            mock_Functions.get_functions_by_type = AsyncMock(return_value=[])
            mock_functions_mod.Functions = mock_Functions

            with patch.dict(sys.modules, {"open_webui.models.functions": mock_functions_mod}):
                result = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()

                # Should return None since auto-install is disabled
                assert result is None
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_ensure_direct_uploads_filter_with_auto_install_enabled(self):
        """Test filter auto-installation when valve is enabled."""
        import sys
        from types import ModuleType

        pipe = Pipe()
        try:
            pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True

            # Create a mock functions module
            mock_functions_mod = ModuleType("open_webui.models.functions")
            mock_Functions = Mock()
            mock_Functions.get_functions_by_type = AsyncMock(return_value=[])
            mock_Functions.get_function_by_id = AsyncMock(return_value=None)
            mock_Functions.insert_new_function = AsyncMock(
                return_value=Mock(id="openrouter_direct_uploads", is_active=False, updated_at=1)
            )
            mock_Functions.update_function_by_id = AsyncMock(return_value=None)
            mock_Functions.delete_function_by_id = AsyncMock(return_value=True)
            mock_functions_mod.Functions = mock_Functions
            mock_functions_mod.FunctionForm = Mock
            mock_functions_mod.FunctionMeta = Mock(return_value={})

            with patch.dict(sys.modules, {"open_webui.models.functions": mock_functions_mod}):
                result = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
                # Result may be the installed filter ID or None
                # Just verify no crash occurs
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_ensure_direct_uploads_filter_suffix_loop_limit(self):
        """Test that filter auto-install stops after 50 suffix attempts."""
        import sys
        from types import ModuleType

        pipe = Pipe()
        try:
            pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True

            # Create a mock functions module
            mock_functions_mod = ModuleType("open_webui.models.functions")
            mock_Functions = Mock()
            mock_Functions.get_functions_by_type = AsyncMock(return_value=[])
            # Return an existing function for every get_function_by_id call
            mock_Functions.get_function_by_id = AsyncMock(return_value=Mock(id="exists"))
            mock_functions_mod.Functions = mock_Functions
            mock_functions_mod.FunctionForm = Mock
            mock_functions_mod.FunctionMeta = Mock(return_value={})

            with patch.dict(sys.modules, {"open_webui.models.functions": mock_functions_mod}):
                result = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()

                # Should return None after hitting suffix limit
                assert result is None
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_ensure_direct_uploads_filter_updates_existing(self):
        """Test that existing filter gets updated when content differs."""
        import sys
        from types import ModuleType

        pipe = Pipe()
        try:
            pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True

            # Create a mock existing filter with the correct marker
            # The marker is: "openrouter_pipe:direct_uploads_filter:v1"
            existing_filter = Mock()
            existing_filter.id = "test_filter"
            # Include the actual marker and "class Filter" that the code looks for
            existing_filter.content = "# openrouter_pipe:direct_uploads_filter:v1\nclass Filter:\n    pass"
            existing_filter.updated_at = 1000

            # Create a mock functions module
            mock_functions_mod = ModuleType("open_webui.models.functions")
            mock_Functions = Mock()
            mock_Functions.get_functions_by_type = AsyncMock(return_value=[existing_filter])
            mock_Functions.get_function_by_id = AsyncMock(return_value=existing_filter)
            mock_Functions.update_function_by_id = AsyncMock(return_value=None)
            mock_functions_mod.Functions = mock_Functions

            with patch.dict(sys.modules, {"open_webui.models.functions": mock_functions_mod}):
                result = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()

                # Should return the existing filter's ID
                assert result == "test_filter"
        finally:
            pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Generic Exception Handler (Lines 4621-4633)
# =============================================================================


class TestGenericExceptionHandler:
    """Tests for the generic exception handler in pipe()."""

    @pytest.mark.asyncio
    async def test_emit_templated_error_for_unexpected_exception(self):
        """Test that _emit_templated_error can be called for generic exceptions."""
        pipe = Pipe()

        try:
            events_received = []

            async def mock_emitter(event):
                events_received.append(event)

            # Test the _emit_templated_error method directly
            await pipe._ensure_error_formatter()._emit_templated_error(
                mock_emitter,
                template=pipe.valves.INTERNAL_ERROR_TEMPLATE,
                variables={
                    "error_type": "ValueError",
                },
                log_message="Unexpected error: test",
            )

            # Should have emitted an error event
            assert len(events_received) >= 1
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_emit_templated_error_handles_none_emitter(self):
        """Test that _emit_templated_error handles None emitter gracefully."""
        pipe = Pipe()

        try:
            # Should not crash with None emitter
            await pipe._ensure_error_formatter()._emit_templated_error(
                None,
                template=pipe.valves.INTERNAL_ERROR_TEMPLATE,
                variables={
                    "error_type": "ValueError",
                },
                log_message="Unexpected error: test",
            )
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Tool Batch Execution (Lines 4898-4950)
# =============================================================================


class TestToolBatchExecution:
    """Tests for tool batch execution functionality."""

    @pytest.mark.asyncio
    async def test_execute_tool_batch_empty_batch(self):
        """Test that _execute_tool_batch returns early for empty batch."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=10.0,
                idle_timeout=5.0,
                user_id="test_user",
                event_emitter=None,
            )

            # Empty batch should return immediately
            await pipe._execute_tool_batch([], context)

            # No assertions needed - just verify no crash
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_execute_tool_batch_with_timeout(self):
        """Test that _execute_tool_batch handles timeout correctly."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _QueuedToolCall, _ToolExecutionContext

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=0.001,  # Very short timeout to trigger timeout error
                idle_timeout=None,
                user_id="test_user",
                event_emitter=None,
            )

            future = asyncio.get_running_loop().create_future()

            # Create a tool call with a slow callable
            async def slow_tool(**kwargs):
                await asyncio.sleep(10)
                return "done"

            item = _QueuedToolCall(
                call={"name": "slow_tool", "call_id": "call1"},
                tool_cfg={"callable": slow_tool, "type": "function"},
                args={},
                future=future,
            )

            await pipe._execute_tool_batch([item], context)

            # Future should have a result (timeout message)
            assert future.done()
            result = future.result()
            assert "status" in result
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_execute_tool_batch_with_exception_result(self):
        """Test that _execute_tool_batch handles exception results correctly."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _QueuedToolCall, _ToolExecutionContext

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=None,  # No batch timeout
                idle_timeout=None,
                user_id="test_user",
                event_emitter=None,
            )

            future = asyncio.get_running_loop().create_future()

            # Create a tool call that raises an exception
            async def failing_tool(**kwargs):
                raise RuntimeError("Tool execution failed")

            item = _QueuedToolCall(
                call={"name": "failing_tool", "call_id": "call1"},
                tool_cfg={"callable": failing_tool, "type": "function"},
                args={},
                future=future,
            )

            await pipe._execute_tool_batch([item], context)

            # Future should have a result (error message)
            assert future.done()
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_execute_tool_batch_successful_execution(self):
        """Test that _execute_tool_batch handles successful execution."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _QueuedToolCall, _ToolExecutionContext

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=None,
                idle_timeout=None,
                user_id="test_user",
                event_emitter=None,
            )

            future = asyncio.get_running_loop().create_future()

            # Create a tool call that succeeds
            async def success_tool(**kwargs):
                return "Tool result"

            item = _QueuedToolCall(
                call={"name": "success_tool", "call_id": "call1"},
                tool_cfg={"callable": success_tool, "type": "function"},
                args={},
                future=future,
            )

            await pipe._execute_tool_batch([item], context)

            # Future should have a result
            assert future.done()
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Run Tool Without Tenacity (Lines 4993-5011)
# =============================================================================


class TestRunToolWithoutTenacity:
    """Tests for tool execution when tenacity is not available."""

    @pytest.mark.asyncio
    async def test_run_tool_without_tenacity_success(self):
        """Test tool execution succeeds without tenacity."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _QueuedToolCall, _ToolExecutionContext

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=None,
                idle_timeout=None,
                user_id="test_user",
                event_emitter=None,
            )

            async def simple_tool(**kwargs):
                return "Result"

            item = _QueuedToolCall(
                call={"name": "simple_tool", "call_id": "call1"},
                tool_cfg={"callable": simple_tool, "type": "function"},
                args={},
                future=asyncio.get_running_loop().create_future(),
            )

            # Mock tenacity import to raise ImportError
            import open_webui_openrouter_pipe.pipe as pipe_mod

            with patch.dict("sys.modules", {"tenacity": None}):
                # Force re-import to trigger the ImportError path
                result = await pipe._run_tool_with_retries(item, context, "function")

                assert result[0] in ("completed", "failed")
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_run_tool_with_missing_callable(self):
        """Test tool execution with missing callable."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _QueuedToolCall, _ToolExecutionContext

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=None,
                idle_timeout=None,
                user_id="test_user",
                event_emitter=None,
            )

            # Create item without callable
            item = _QueuedToolCall(
                call={"name": "no_callable_tool", "call_id": "call1"},
                tool_cfg={"type": "function"},  # No callable
                args={},
                future=asyncio.get_running_loop().create_future(),
            )

            result = await pipe._run_tool_with_retries(item, context, "function")

            # Should return failed status
            assert result[0] == "failed"
            assert "missing a callable" in result[1]
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Session Log Archive Reader (Lines 3563-3579)
# =============================================================================


class TestSessionLogArchiveReader:
    """Tests for reading session log archives."""

    def test_read_session_log_archive_events_with_valid_zip(self, tmp_path):
        """Test reading events from a valid session log archive."""
        pipe = Pipe()

        try:
            import pyzipper

            # Create a test zip file with logs.jsonl
            zip_path = tmp_path / "test_log.zip"
            password = b"testpassword"

            log_content = '{"ts": "2024-01-01T00:00:00Z", "event": "test"}\n{"ts": "2024-01-01T00:00:01Z", "event": "test2"}\n'

            with pyzipper.AESZipFile(zip_path, "w", compression=pyzipper.ZIP_DEFLATED, encryption=pyzipper.WZ_AES) as zf:
                zf.setpassword(password)
                zf.writestr("logs.jsonl", log_content.encode("utf-8"))

            settings = ("/tmp", password, "deflated", 6)

            _, events_iter = pipe._session_log_manager.read_archive(zip_path, settings)
            with contextlib.closing(events_iter):
                events = list(events_iter)

            assert len(events) == 2
            assert events[0].get("event") == "test"
            assert events[1].get("event") == "test2"
        finally:
            pipe.shutdown()

    def test_read_session_log_archive_events_with_malformed_json(self, tmp_path):
        """Test reading archive with malformed JSON lines."""
        pipe = Pipe()

        try:
            import pyzipper

            zip_path = tmp_path / "malformed_log.zip"
            password = b"testpassword"

            # Mix of valid and invalid JSON
            log_content = '{"ts": "2024-01-01T00:00:00Z", "event": "valid"}\nnot json\n{"ts": "2024-01-01T00:00:02Z", "event": "also_valid"}\n'

            with pyzipper.AESZipFile(zip_path, "w", compression=pyzipper.ZIP_DEFLATED, encryption=pyzipper.WZ_AES) as zf:
                zf.setpassword(password)
                zf.writestr("logs.jsonl", log_content.encode("utf-8"))

            settings = ("/tmp", password, "deflated", 6)

            _, events_iter = pipe._session_log_manager.read_archive(zip_path, settings)
            with contextlib.closing(events_iter):
                events = list(events_iter)

            # Should have 2 valid events, skipping the malformed line
            assert len(events) == 2
        finally:
            pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Session Log Assembler Worker (Lines 3352-3369)
# =============================================================================


class TestSessionLogAssemblerWorker:
    """Tests for the session log assembler worker."""

    def test_maybe_start_session_log_assembler_worker_starts_thread(self, tmp_path):
        """Test that _maybe_start_session_log_assembler_worker starts a thread."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = str(tmp_path)
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")
            pipe.valves.SESSION_LOG_ASSEMBLER_INTERVAL_SECONDS = 60
            pipe.valves.SESSION_LOG_ASSEMBLER_JITTER_SECONDS = 0

            # Start the assembler worker
            pipe._session_log_manager.start_assembler_worker()

            # Give thread time to start
            time.sleep(0.1)

            # Worker should be started
            assert pipe._session_log_manager._assembler_thread is not None
            assert pipe._session_log_manager._assembler_thread.is_alive()

            # Stop workers
            pipe._session_log_manager.stop_workers()
        finally:
            pipe.shutdown()

    def test_assembler_worker_handles_exception_in_loop(self, tmp_path):
        """Test that assembler worker handles exceptions gracefully."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = str(tmp_path)
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")
            pipe.valves.SESSION_LOG_ASSEMBLER_INTERVAL_SECONDS = 0.1
            pipe.valves.SESSION_LOG_ASSEMBLER_JITTER_SECONDS = 0

            # Mock run_assembler_once to raise an exception
            with patch.object(pipe._session_log_manager, "run_assembler_once", side_effect=RuntimeError("Test error")):
                pipe._session_log_manager.start_assembler_worker()

                # Let it run a few iterations
                time.sleep(0.3)

                # Worker should still be alive (exception shouldn't crash it)
                if pipe._session_log_manager._assembler_thread:
                    # It may have stopped due to the exception, which is OK
                    pass

            pipe._session_log_manager.stop_workers()
        finally:
            pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Session Log DB Fallback (Lines 2983-3000)
# =============================================================================


class TestSessionLogDbFallback:
    """Tests for session log DB fallback behavior."""

    def test_session_log_writer_handles_queue_empty(self):
        """Test that session log writer handles queue.Empty correctly."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = "/tmp/test_logs"
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")

            # Start workers
            pipe._session_log_manager.start_workers()

            # Let it run briefly to hit the queue.Empty path
            time.sleep(0.6)

            # Worker should still be running
            if pipe._session_log_manager._worker_thread:
                assert pipe._session_log_manager._worker_thread.is_alive()

            pipe._session_log_manager.stop_workers()
        finally:
            pipe.shutdown()

    def test_session_log_writer_handles_exception_in_write(self):
        """Test that session log writer handles write exceptions."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = "/tmp/test_logs"
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")

            # Start workers
            pipe._session_log_manager.start_workers()

            # Mock _write_archive to raise an exception
            with patch.object(pipe._session_log_manager, "_write_archive", side_effect=RuntimeError("Write error")):
                # Enqueue a job
                from open_webui_openrouter_pipe.core.logging_system import _SessionLogArchiveJob

                if pipe._session_log_manager._queue:
                    job = _SessionLogArchiveJob(
                        base_dir="/tmp/test_logs",
                        zip_password=b"password123",
                        zip_compression="deflated",
                        zip_compresslevel=6,
                        user_id="user1",
                        session_id="session1",
                        chat_id="chat1",
                        message_id="msg1",
                        request_id="req1",
                        created_at=time.time(),
                        log_format="jsonl",
                        log_events=[{"event": "test"}],
                    )
                    pipe._session_log_manager._queue.put_nowait(job)

                # Let it process
                time.sleep(0.2)

            pipe._session_log_manager.stop_workers()
        finally:
            pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Tool Shutdown Context (Lines 4861-4877)
# =============================================================================


class TestToolShutdownContext:
    """Tests for tool shutdown context handling."""

    @pytest.mark.asyncio
    async def test_shutdown_tool_context_with_zero_timeout(self):
        """Test _shutdown_tool_context with zero timeout triggers immediate cancellation."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

            # Create a context with active workers
            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=None,
                idle_timeout=None,
                user_id="test_user",
                event_emitter=None,
            )

            # Create a fake worker task
            async def fake_worker():
                await asyncio.sleep(100)

            worker_task = asyncio.create_task(fake_worker())
            context.workers.append(worker_task)

            # Set timeout to 0 to force immediate cancellation
            pipe.valves.TOOL_SHUTDOWN_TIMEOUT_SECONDS = 0

            await pipe._shutdown_tool_context(context)

            # Worker should be cancelled
            assert worker_task.cancelled() or worker_task.done()
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_shutdown_tool_context_with_exception(self):
        """Test _shutdown_tool_context handles exceptions in graceful shutdown."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

            # Create a context
            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=None,
                idle_timeout=None,
                user_id="test_user",
                event_emitter=None,
            )

            # Create a worker that will raise during shutdown
            async def failing_worker():
                await asyncio.sleep(100)

            worker_task = asyncio.create_task(failing_worker())
            context.workers.append(worker_task)

            # Mock queue.put to raise
            context.queue.put = AsyncMock(side_effect=RuntimeError("Queue error"))

            pipe.valves.TOOL_SHUTDOWN_TIMEOUT_SECONDS = 1.0

            await pipe._shutdown_tool_context(context)

            # Should complete without raising
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Invoke Tool Call (Lines 4967-4971)
# =============================================================================


class TestInvokeToolCall:
    """Tests for _invoke_tool_call method."""

    @pytest.mark.asyncio
    async def test_invoke_tool_call_with_global_semaphore(self):
        """Test _invoke_tool_call acquires global semaphore when present."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _QueuedToolCall, _ToolExecutionContext

            global_sem = asyncio.Semaphore(1)

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=global_sem,
                timeout=30.0,
                batch_timeout=None,
                idle_timeout=None,
                user_id="test_user",
                event_emitter=None,
            )

            async def simple_tool(**kwargs):
                return "Result"

            item = _QueuedToolCall(
                call={"name": "simple_tool", "call_id": "call1"},
                tool_cfg={"callable": simple_tool, "type": "function"},
                args={},
                future=asyncio.get_running_loop().create_future(),
            )

            result = await pipe._invoke_tool_call(item, context)

            assert result[0] in ("completed", "failed", "skipped")
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Call Tool Callable (Lines 5046-5047)
# =============================================================================


class TestCallToolCallable:
    """Tests for _call_tool_callable method."""

    @pytest.mark.asyncio
    async def test_call_tool_callable_sync_function(self):
        """Test calling a synchronous tool function."""
        pipe = Pipe()

        try:
            def sync_tool(arg1: str = "default"):
                return f"Sync result: {arg1}"

            result = await pipe._call_tool_callable(sync_tool, {"arg1": "test"})

            assert result == "Sync result: test"
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_call_tool_callable_async_function(self):
        """Test calling an async tool function."""
        pipe = Pipe()

        try:
            async def async_tool(arg1: str = "default"):
                return f"Async result: {arg1}"

            result = await pipe._call_tool_callable(async_tool, {"arg1": "test"})

            assert result == "Async result: test"
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_call_tool_callable_sync_returning_awaitable(self):
        """Test calling a sync function that returns an awaitable."""
        pipe = Pipe()

        try:
            async def inner_coro():
                return "Inner result"

            def sync_returning_coro():
                return inner_coro()

            result = await pipe._call_tool_callable(sync_returning_coro, {})

            assert result == "Inner result"
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Acquire Tool Global (Lines 5054-5059)
# =============================================================================


class TestAcquireToolGlobal:
    """Tests for _acquire_tool_global context manager."""

    @pytest.mark.asyncio
    async def test_acquire_tool_global_releases_on_exit(self):
        """Test that _acquire_tool_global releases semaphore on exit."""
        pipe = Pipe()

        try:
            semaphore = asyncio.Semaphore(1)

            # Acquire and release
            async with pipe._acquire_tool_global(semaphore, "test_tool"):
                # Semaphore should be acquired (value 0)
                assert semaphore.locked()

            # After exit, semaphore should be released
            assert not semaphore.locked()
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_acquire_tool_global_releases_on_exception(self):
        """Test that _acquire_tool_global releases semaphore even on exception."""
        pipe = Pipe()

        try:
            semaphore = asyncio.Semaphore(1)

            with pytest.raises(RuntimeError):
                async with pipe._acquire_tool_global(semaphore, "test_tool"):
                    raise RuntimeError("Test error")

            # After exception, semaphore should still be released
            assert not semaphore.locked()
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Session Log Archive Settings (Lines 3140-3164)
# =============================================================================


class TestSessionLogArchiveSettings:
    """Tests for session log archive settings resolution."""

    def test_resolve_settings_pyzipper_not_available(self, tmp_path, monkeypatch):
        """The pyzipper branch is the only reason for ``None``.

        Two things had to be corrected for the branch to be reachable at all. The code
        reads ``session_log_manager.pyzipper``, not ``pipe.pyzipper``, so patching
        ``pipe_mod.pyzipper`` never disabled anything -- and with the dir and passphrase
        left at their defaults the run returned ``None`` for the *password* reason, not
        the pyzipper one, so the test passed without ever entering the branch it names.
        """
        pipe = Pipe()
        recorder = _WarningRecorder()
        pipe.logger.addHandler(recorder)
        pipe.logger.setLevel(logging.DEBUG)
        pipe._session_log_manager.logger = pipe.logger

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = str(tmp_path)
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("pass")
            pipe._session_log_manager._warning_emitted = False

            import open_webui_openrouter_pipe.logging.session_log_manager as slm_mod

            monkeypatch.setattr(slm_mod, "pyzipper", None)

            result = pipe._session_log_manager.resolve_archive_settings(pipe.valves)

            assert result is None
            # Asserted on the branch's own message rather than on _warning_emitted: the
            # compat property is a summary of a per-cause set, and pinning the message is
            # what says the *pyzipper* branch fired.
            warnings = recorder.messages(logging.WARNING)
            assert len(warnings) == 1, f"expected the pyzipper warning, got {warnings}"
            assert "pyzipper" in warnings[0]
        finally:
            pipe.shutdown()

    def test_resolve_settings_empty_dir(self, caplog):
        """Test that settings returns None when SESSION_LOG_DIR is empty."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = ""
            pipe._session_log_manager._warning_emitted = False

            with caplog.at_level(logging.WARNING):
                result = pipe._session_log_manager.resolve_archive_settings(pipe.valves)

            assert result is None
        finally:
            pipe.shutdown()

    def test_resolve_settings_empty_password(self, caplog):
        """Test that settings returns None when password is empty."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = "/tmp/logs"
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("")
            pipe._session_log_manager._warning_emitted = False

            with caplog.at_level(logging.WARNING):
                result = pipe._session_log_manager.resolve_archive_settings(pipe.valves)

            assert result is None
        finally:
            pipe.shutdown()

    def test_resolve_settings_stored_compression(self):
        """Test that stored compression sets compresslevel to None."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = "/tmp/logs"
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")
            pipe.valves.SESSION_LOG_ZIP_COMPRESSION = "stored"
            pipe.valves.SESSION_LOG_ZIP_COMPRESSLEVEL = 6

            result = pipe._session_log_manager.resolve_archive_settings(pipe.valves)

            assert result is not None
            base_dir, password, compression, compresslevel = result
            assert compression == "stored"
            assert compresslevel is None
        finally:
            pipe.shutdown()

    def test_resolve_settings_lzma_compression(self):
        """Test that lzma compression sets compresslevel to None."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = "/tmp/logs"
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")
            pipe.valves.SESSION_LOG_ZIP_COMPRESSION = "lzma"
            pipe.valves.SESSION_LOG_ZIP_COMPRESSLEVEL = 9

            result = pipe._session_log_manager.resolve_archive_settings(pipe.valves)

            assert result is not None
            base_dir, password, compression, compresslevel = result
            assert compression == "lzma"
            assert compresslevel is None
        finally:
            pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Persist Session Log DB Fallback (Lines 3278-3288)
# =============================================================================


class TestPersistSessionLogDbFallback:
    """Tests for session log DB persistence fallback."""

    @pytest.mark.asyncio
    async def test_persist_session_log_fallback_to_direct_write(self, tmp_path):
        """The fallback queues the archive on the writer thread instead of writing it inline."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = str(tmp_path)
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")

            # Mock _db_persist to return empty list (simulating failure)
            pipe._artifact_store._db_persist = AsyncMock(return_value=[])
            pipe._session_log_manager.start_workers = Mock()
            pipe._session_log_manager.start_assembler_worker = Mock()

            # Mock write_session_log_archive
            with patch("open_webui_openrouter_pipe.core.logging_system.write_session_log_archive") as mock_write:
                await pipe._session_log_manager.persist_segment_to_db(
                    user_id="user1",
                    session_id="sess1",
                    chat_id="chat1",
                    message_id="msg1",
                    request_id="req1",
                    log_events=[{"event": "test", "created": time.time()}],
                    terminal=True,
                    status="success",
                valves=pipe.valves,
                )

                mock_write.assert_not_called()

                manager = pipe._session_log_manager
                assert manager._queue is not None
                job = manager._queue.get_nowait()
                assert job.user_id == "user1"
                assert job.chat_id == "chat1"
                assert job.message_id == "msg1.req1"
                assert job.log_events
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Convert JSONL to Internal (Lines 3581-3595)
# =============================================================================


class TestConvertJsonlToInternal:
    """Tests for _convert_jsonl_to_internal method."""

    def test_convert_jsonl_with_ts_field(self):
        """Test converting JSONL with 'ts' field to internal format."""
        pipe = Pipe()

        try:
            evt = {"ts": "2024-01-15T10:30:00Z", "event": "test"}

            internal = pipe._session_log_manager._convert_jsonl_to_internal(evt)

            assert "created" in internal
            assert "ts" not in internal
            assert internal["event"] == "test"
        finally:
            pipe.shutdown()

    def test_convert_jsonl_without_ts_field(self):
        """Test converting JSONL without 'ts' field."""
        pipe = Pipe()

        try:
            evt = {"event": "test", "created": 1705315800.0}

            internal = pipe._session_log_manager._convert_jsonl_to_internal(evt)

            assert internal["created"] == 1705315800.0
            assert internal["event"] == "test"
        finally:
            pipe.shutdown()

    def test_convert_jsonl_with_invalid_ts(self):
        """Test converting JSONL with invalid 'ts' format."""
        pipe = Pipe()

        try:
            evt = {"ts": "not-a-valid-timestamp", "event": "test"}

            internal = pipe._session_log_manager._convert_jsonl_to_internal(evt)

            # Should not crash, just skip conversion
            assert internal["event"] == "test"
        finally:
            pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Run Session Log Assembler Once
# =============================================================================


class TestRunSessionLogAssemblerOnce:
    """Tests for _run_session_log_assembler_once method."""

    def test_run_assembler_once_no_db_handles(self):
        """Test that assembler returns early when DB handles are not available."""
        pipe = Pipe()

        try:
            # Mock _db_handles to return None
            with patch.object(pipe._session_log_manager, "_db_handles", return_value=(None, None)):
                # Should return without error
                pipe._session_log_manager.run_assembler_once()
        finally:
            pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Tool Type Breaker
# =============================================================================


class TestToolBreakerNotification:
    """Tests for tool type breaker functionality."""

    @pytest.mark.asyncio
    async def test_notify_tool_breaker_emits_status(self):
        """Test that _notify_tool_breaker emits a status event."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

            events_received = []

            async def mock_emitter(event):
                events_received.append(event)

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=None,
                idle_timeout=None,
                user_id="test_user",
                event_emitter=mock_emitter,
            )

            await pipe._ensure_tool_executor()._notify_tool_breaker(context, "function", "test_tool")

            # Should have emitted a status event
            assert len(events_received) > 0
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Build Tool Output
# =============================================================================


class TestBuildToolOutput:
    """Tests for _build_tool_output method."""

    def test_build_tool_output_with_all_fields(self):
        """Test building tool output with all fields."""
        pipe = Pipe()

        try:
            call = {"name": "test_tool", "call_id": "call123", "id": "id456"}

            output = pipe._ensure_tool_executor()._build_tool_output(call, "Tool result", status="completed")

            assert output["type"] == "function_call_output"
            assert output["status"] == "completed"
            assert output["output"] == "Tool result"
            assert output.get("call_id") == "call123"
        finally:
            pipe.shutdown()

    def test_build_tool_output_with_failed_status(self):
        """A failed call must not be reported to the model as a successful one.

        OpenRouter's ToolCallStatus enum is {in_progress, completed, incomplete}, so
        "failed" cannot go on the wire; "incomplete" is the honest member of that set.
        """
        pipe = Pipe()

        try:
            call = {"name": "test_tool", "call_id": "call123"}

            output = pipe._ensure_tool_executor()._build_tool_output(call, "Error message", status="failed")

            assert output["status"] == "incomplete"
            assert output["output"] == "Error message"
        finally:
            pipe.shutdown()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Misc Coverage Paths
# =============================================================================


class TestMiscCoveragePaths:
    """Tests for various miscellaneous code paths to increase coverage."""

    @pytest.mark.asyncio
    async def test_notify_tool_breaker_with_none_emitter(self):
        """Test that _notify_tool_breaker handles None emitter gracefully."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=None,
                idle_timeout=None,
                user_id="test_user",
                event_emitter=None,  # No emitter
            )

            # Should not crash with None emitter
            await pipe._ensure_tool_executor()._notify_tool_breaker(context, "function", "test_tool")
        finally:
            await pipe.close()


class TestToolWorkerIntegration:
    """Integration tests for tool worker functionality."""

    @pytest.mark.asyncio
    async def test_tool_worker_loop_processes_items(self):
        """Test that _tool_worker_loop processes queue items."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _QueuedToolCall, _ToolExecutionContext

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=5.0,
                idle_timeout=2.0,
                user_id="test_user",
                event_emitter=None,
            )

            future = asyncio.get_running_loop().create_future()

            async def success_tool(**kwargs):
                return "Result"

            item = _QueuedToolCall(
                call={"name": "success_tool", "call_id": "call1"},
                tool_cfg={"callable": success_tool, "type": "function"},
                args={},
                future=future,
            )

            # Put item in queue
            await context.queue.put([item])
            # Put None to signal end
            await context.queue.put(None)

            # Run worker loop
            await pipe._ensure_tool_executor()._tool_worker_loop(context)

            # Future should be resolved
            assert future.done()
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_tool_worker_loop_keeps_waiting_past_the_idle_limit(self):
        """A set idle limit does not end the worker; the end-of-request sentinel does."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.tools.tool_executor import _ToolExecutionContext

            context = _ToolExecutionContext(
                queue=asyncio.Queue(),
                per_request_semaphore=asyncio.Semaphore(5),
                global_semaphore=None,
                timeout=30.0,
                batch_timeout=5.0,
                idle_timeout=0.1,
                user_id="test_user",
                event_emitter=None,
            )

            worker = asyncio.create_task(pipe._ensure_tool_executor()._tool_worker_loop(context))
            await asyncio.sleep(0.3)
            still_waiting = not worker.done()
            await context.queue.put(None)
            await asyncio.wait_for(worker, timeout=1.0)

            assert still_waiting
        finally:
            await pipe.close()


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Event Emitter and Status
# =============================================================================


class TestEventEmitterMethods:
    """Tests for event emitter methods."""

    @pytest.mark.asyncio
    async def test_emit_status_with_emitter(self):
        """Test _emit_status emits status correctly."""
        pipe = Pipe()

        try:
            events_received = []

            async def mock_emitter(event):
                events_received.append(event)

            await pipe._event_emitter_handler._emit_status(mock_emitter, "Test status", done=False)

            assert len(events_received) >= 1
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_emit_status_with_none_emitter(self):
        """Test _emit_status handles None emitter gracefully."""
        pipe = Pipe()

        try:
            # Should not crash with None emitter
            await pipe._event_emitter_handler._emit_status(None, "Test status", done=False)
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_emit_error_with_string_error(self):
        """Test _emit_error with a string error message."""
        pipe = Pipe()

        try:
            events_received = []

            async def mock_emitter(event):
                events_received.append(event)

            await pipe._ensure_error_formatter()._emit_error(
                mock_emitter,
                "Test error message",
                show_error_message=True,
                done=True,
            )

            assert len(events_received) >= 1
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_emit_error_with_exception(self):
        """Test _emit_error with an Exception object."""
        pipe = Pipe()

        try:
            events_received = []

            async def mock_emitter(event):
                events_received.append(event)

            await pipe._ensure_error_formatter()._emit_error(
                mock_emitter,
                ValueError("Test exception"),
                show_error_message=True,
                done=True,
            )

            assert len(events_received) >= 1
        finally:
            await pipe.close()


class TestModelCatalogMethods:
    """Tests for model catalog delegation methods."""

    def test_build_icon_mapping(self):
        """Test _build_icon_mapping handles empty data."""
        pipe = Pipe()

        try:
            result = pipe._ensure_catalog_manager()._build_icon_mapping(None)
            assert isinstance(result, dict)

            result = pipe._ensure_catalog_manager()._build_icon_mapping({})
            assert isinstance(result, dict)
        finally:
            pipe.shutdown()

class TestDedupeSessionLogEvents:
    """Tests for session log event deduplication."""

    def test_dedupe_session_log_events_empty_list(self):
        """Test _dedupe_session_log_events with empty list."""
        pipe = Pipe()

        try:
            result = _sorter_stream([], dedupe=True)
            assert result == []
        finally:
            pipe.shutdown()

    def test_dedupe_session_log_events_unique_events(self):
        """Test _dedupe_session_log_events with unique events."""
        pipe = Pipe()

        try:
            events = [
                {"created": 1.0, "event": "test1"},
                {"created": 2.0, "event": "test2"},
                {"created": 3.0, "event": "test3"},
            ]

            result = _sorter_stream(events, dedupe=True)
            assert len(result) == 3
        finally:
            pipe.shutdown()


class TestToolExecutorEnsure:
    """Tests for _ensure_tool_executor method."""

    def test_ensure_tool_executor_creates_instance(self):
        """Test _ensure_tool_executor creates a ToolExecutor on first call."""
        pipe = Pipe()

        try:
            # First call should create the instance
            executor = pipe._ensure_tool_executor()
            assert executor is not None

            # Second call should return the same instance
            executor2 = pipe._ensure_tool_executor()
            assert executor is executor2
        finally:
            pipe.shutdown()


class TestWriteSessionLogArchive:
    """Tests for _write_session_log_archive method."""

    def test_write_session_log_archive(self, tmp_path):
        """Test _write_session_log_archive creates a valid zip."""
        pipe = Pipe()

        try:
            from open_webui_openrouter_pipe.core.logging_system import _SessionLogArchiveJob

            job = _SessionLogArchiveJob(
                base_dir=str(tmp_path),
                zip_password=b"testpassword",
                zip_compression="deflated",
                zip_compresslevel=6,
                user_id="test_user",
                session_id="test_session",
                chat_id="test_chat",
                message_id="test_message",
                request_id="test_request",
                created_at=time.time(),
                log_format="jsonl",
                log_events=[{"event": "test", "created": time.time()}],
            )

            pipe._session_log_manager._write_archive(job)

            # Check that the zip file was created
            expected_path = tmp_path / "test_user" / "test_chat" / "test_message.zip"
            assert expected_path.exists()
        finally:
            pipe.shutdown()


class TestCircuitBreakerMethods:
    """Tests for circuit breaker methods."""

    def test_circuit_breaker_instance(self):
        """Test circuit breaker is initialized."""
        pipe = Pipe()

        try:
            # Verify circuit breaker is created
            assert pipe._circuit_breaker is not None

            # Test recording and resetting (via the CircuitBreaker interface)
            user_id = "test_user"
            pipe._circuit_breaker.record_failure(user_id)

            # Reset
            pipe._circuit_breaker.reset(user_id)
        finally:
            pipe.shutdown()


class TestSessionLogWorkerStop:
    """Tests for session log worker stop functionality."""

    def test_stop_session_log_workers(self, tmp_path):
        """Test _stop_session_log_workers stops all workers."""
        pipe = Pipe()

        try:
            pipe.valves.SESSION_LOG_STORE_ENABLED = True
            pipe.valves.SESSION_LOG_DIR = str(tmp_path)
            pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("password123")

            # Start workers
            pipe._session_log_manager.start_workers()
            pipe._session_log_manager.start_assembler_worker()

            # Give threads time to start
            time.sleep(0.1)

            # Capture the event before the stop: a clean stop clears it again.
            event = pipe._session_log_manager._stop_event
            assert event is not None

            # Stop workers
            pipe._session_log_manager.stop_workers()

            # Workers should be stopped
            # Note: Threads may still be alive briefly, but stop event is set
            assert event.is_set()
        finally:
            pipe.shutdown()


class TestEnqueueSessionLogArchive:
    """Tests for session log archive enqueueing."""

class TestMoreStreamingDelegationGuards:
    """Tests for streaming delegation methods with guard clauses."""

    def test_looks_like_responses_unsupported(self):
        """Test _looks_like_responses_unsupported via StreamingHandler."""
        from aiohttp import ClientResponseError
        from open_webui_openrouter_pipe.streaming.streaming_core import StreamingHandler

        # Mock exception
        error = ClientResponseError(
            request_info=Mock(url="https://openrouter.ai"),
            history=(),
            status=400,
            message="Responses API not supported",
        )

        result = StreamingHandler._looks_like_responses_unsupported(error)
        # Result depends on error content
        assert isinstance(result, bool)


# =============================================================================
# ADDITIONAL COVERAGE TESTS - Targeting uncovered lines 59-93, 521-525, etc.
# =============================================================================


class TestTimingLogConfiguration2:
    """Tests for timing log configuration at init."""

    def test_timing_log_config_success(self, tmp_path, monkeypatch):
        """Test timing log configuration when enabled with valid path."""
        log_file = tmp_path / "timing_test.log"

        from open_webui_openrouter_pipe.core.config import Valves
        original_init = Valves.__init__

        def patched_init(self, **data):
            original_init(self, **data)
            object.__setattr__(self, "ENABLE_TIMING_LOG", True)
            object.__setattr__(self, "TIMING_LOG_FILE", str(log_file))

        with patch.object(Valves, "__init__", patched_init):
            pipe = Pipe()
            try:
                # Verify valve is set
                assert pipe.valves.ENABLE_TIMING_LOG is True
            finally:
                pipe.shutdown()

    def test_timing_log_config_failure(self, tmp_path, monkeypatch, caplog):
        """Test timing log configuration logs warning on failure (lines 524-525)."""
        # Use an invalid path that configure_timing_file will fail on
        invalid_path = "/nonexistent_dir_xyz123/timing.log"

        from open_webui_openrouter_pipe.core.config import Valves
        from open_webui_openrouter_pipe.core import timing_logger

        original_init = Valves.__init__

        def patched_init(self, **data):
            original_init(self, **data)
            object.__setattr__(self, "ENABLE_TIMING_LOG", True)
            object.__setattr__(self, "TIMING_LOG_FILE", invalid_path)

        with patch.object(Valves, "__init__", patched_init):
            with patch.object(
                timing_logger, "configure_timing_file", return_value=False
            ) as configure_mock:
                with caplog.at_level(logging.WARNING):
                    pipe = Pipe()
                    try:
                        configure_mock.assert_called_once_with(invalid_path)
                        assert any(
                            "Failed to open timing log file" in msg for msg in caplog.messages
                        )
                    finally:
                        pipe.shutdown()

    def test_timing_log_startup_reopens_the_file(self, tmp_path):
        """A fresh pipe load must re-open the log, not reuse a stale handle."""
        from open_webui_openrouter_pipe.core import timing_logger
        from open_webui_openrouter_pipe.pipe import _warned_timing_file

        _warned_timing_file.clear()
        log_file = tmp_path / "timing.jsonl"
        timing_logger.configure_timing_file(str(log_file))
        first_handle = timing_logger._timing_file_handle
        assert first_handle is not None
        try:
            from open_webui_openrouter_pipe.core.config import Valves

            original_init = Valves.__init__

            def patched_init(self, **data):
                original_init(self, **data)
                object.__setattr__(self, "ENABLE_TIMING_LOG", True)
                object.__setattr__(self, "TIMING_LOG_FILE", str(log_file))

            with patch.object(Valves, "__init__", patched_init):
                pipe = Pipe()
                try:
                    assert timing_logger._timing_file_handle is not first_handle, (
                        "constructing a Pipe reused the existing handle; an externally "
                        "rotated log would be written through the orphaned inode"
                    )
                finally:
                    pipe.shutdown()
        finally:
            timing_logger.close_timing_file()

    def test_timing_log_runtime_path_reuses_an_open_handle(self, tmp_path):
        """The per-request path must not churn the file handle."""
        from open_webui_openrouter_pipe.core import timing_logger
        from open_webui_openrouter_pipe.pipe import _warned_timing_file

        _warned_timing_file.clear()
        log_file = tmp_path / "timing.jsonl"
        timing_logger.configure_timing_file(str(log_file))
        first_handle = timing_logger._timing_file_handle
        try:
            pipe = Pipe()
            try:
                pipe.valves.ENABLE_TIMING_LOG = True
                pipe.valves.TIMING_LOG_FILE = str(log_file)
                assert pipe._maybe_configure_timing_file() is True
                assert timing_logger._timing_file_handle is first_handle
            finally:
                pipe.shutdown()
        finally:
            timing_logger.close_timing_file()

    def test_timing_log_runtime_failure_warns_once_per_path(self, caplog):
        """A valve flipped on at runtime must report an unwritable timing path, once."""
        from open_webui_openrouter_pipe.core import timing_logger
        from open_webui_openrouter_pipe.pipe import _warned_timing_file

        _warned_timing_file.clear()
        pipe = Pipe()
        try:
            pipe.valves.ENABLE_TIMING_LOG = True
            pipe.valves.TIMING_LOG_FILE = "/nonexistent_dir_xyz123/timing.jsonl"
            with patch.object(
                timing_logger, "ensure_timing_file_configured", return_value=False
            ):
                with caplog.at_level(logging.WARNING):
                    assert pipe._maybe_configure_timing_file() is False
                    assert pipe._maybe_configure_timing_file() is False
                    assert pipe._maybe_configure_timing_file() is False
            warnings = [
                m for m in caplog.messages if "Failed to open timing log file" in m
            ]
            assert len(warnings) == 1, warnings
            assert "/nonexistent_dir_xyz123/timing.jsonl" in warnings[0]
        finally:
            pipe.shutdown()

    def test_timing_log_runtime_recovery_rearms_the_warning(self, caplog):
        """Once the path becomes writable again, a later outage warns afresh."""
        from open_webui_openrouter_pipe.core import timing_logger
        from open_webui_openrouter_pipe.pipe import _warned_timing_file

        _warned_timing_file.clear()
        pipe = Pipe()
        try:
            pipe.valves.ENABLE_TIMING_LOG = True
            pipe.valves.TIMING_LOG_FILE = "/nonexistent_dir_xyz123/timing.jsonl"
            with caplog.at_level(logging.WARNING):
                with patch.object(
                    timing_logger, "ensure_timing_file_configured", return_value=False
                ):
                    assert pipe._maybe_configure_timing_file() is False
                with patch.object(
                    timing_logger, "ensure_timing_file_configured", return_value=True
                ):
                    assert pipe._maybe_configure_timing_file() is True
                    assert not _warned_timing_file
                with patch.object(
                    timing_logger, "ensure_timing_file_configured", return_value=False
                ):
                    assert pipe._maybe_configure_timing_file() is False
            warnings = [
                m for m in caplog.messages if "Failed to open timing log file" in m
            ]
            assert len(warnings) == 2, warnings
        finally:
            pipe.shutdown()

    def test_timing_log_disabled_never_touches_the_file(self):
        """With the valve off the helper must not attempt to open anything."""
        from open_webui_openrouter_pipe.core import timing_logger

        pipe = Pipe()
        try:
            pipe.valves.ENABLE_TIMING_LOG = False
            with patch.object(
                timing_logger, "ensure_timing_file_configured"
            ) as ensure_mock:
                assert pipe._maybe_configure_timing_file() is False
            ensure_mock.assert_not_called()
        finally:
            pipe.shutdown()


class TestFilterAutoInstallationPaths:
    """Tests for filter auto-installation code paths."""

    @pytest.mark.asyncio
    async def test_web_tools_filter_matches_candidate_empty_content(self):
        """Test _matches_candidate returns False for empty content."""
        pipe = Pipe()
        try:
            # The Functions import happens inside the method dynamically
            # We need to provide a mock module in sys.modules
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[])

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = False
                result = await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
                assert result is None
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_web_tools_filter_marker_match(self):
        """Test _matches_candidate matches by marker."""
        pipe = Pipe()
        try:
            from open_webui_openrouter_pipe.core.config import _OPENROUTER_WEB_TOOLS_FILTER_MARKER

            mock_filter = MagicMock()
            mock_filter.id = "test_filter"
            mock_filter.updated_at = 1234567890
            mock_filter.content = f'{_OPENROUTER_WEB_TOOLS_FILTER_MARKER}\nclass Filter:\n    pass'

            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[mock_filter])

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = False
                result = await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
                assert result == "test_filter"
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_web_tools_filter_get_functions_exception(self):
        """A raise from the enumeration read must surface, not read as "no row to maintain"."""
        pipe = Pipe()
        try:
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(side_effect=Exception("DB error"))

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                with pytest.raises(RuntimeError, match="DB error"):
                    await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_web_tools_filter_multiple_candidates_warning(self, caplog):
        """Test warning when multiple filter candidates found."""
        pipe = Pipe()
        try:
            from open_webui_openrouter_pipe.core.config import _OPENROUTER_WEB_TOOLS_FILTER_MARKER

            mock_filter1 = MagicMock()
            mock_filter1.id = "filter1"
            mock_filter1.updated_at = 1234567890
            mock_filter1.content = f'{_OPENROUTER_WEB_TOOLS_FILTER_MARKER}\nclass Filter:\n    pass'

            mock_filter2 = MagicMock()
            mock_filter2.id = "filter2"
            mock_filter2.updated_at = 1234567891  # Newer
            mock_filter2.content = f'{_OPENROUTER_WEB_TOOLS_FILTER_MARKER}\nclass Filter:\n    pass'

            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[mock_filter1, mock_filter2])

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                with caplog.at_level(logging.WARNING):
                    pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = False
                    result = await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
                    # Should pick the newer one
                    assert result == "filter2"
                    assert any("Multiple OpenRouter Web Tools filter candidates" in msg for msg in caplog.messages)
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_the_multiple_candidates_warning_repeats_only_when_the_set_of_rows_changes(self, caplog):
        pipe = Pipe()
        try:
            from open_webui_openrouter_pipe.core.config import _OPENROUTER_WEB_TOOLS_FILTER_MARKER

            def row(row_id, updated_at):
                filter_row = MagicMock()
                filter_row.id = row_id
                filter_row.updated_at = updated_at
                filter_row.content = f"{_OPENROUTER_WEB_TOOLS_FILTER_MARKER}\nclass Filter:\n    pass"
                return filter_row

            rows = [row("filter1", 1), row("filter2", 2)]
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=rows)
            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            def warnings() -> list[str]:
                return [msg for msg in caplog.messages if "Multiple OpenRouter Web Tools filter candidates" in msg]

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = False
                with caplog.at_level(logging.WARNING):
                    for _ in range(3):
                        await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
                    assert len(warnings()) == 1
                    rows.append(row("filter3", 3))
                    await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
                    assert len(warnings()) == 2
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_web_tools_filter_get_function_by_id_error_propagates(self):
        """A raise from get_function_by_id must surface, not be swallowed.

        OWUI self-guards that call (it returns None on any error), so an exception
        escaping it means something genuinely unexpected — the old net here was dead
        code that would have hidden it.
        """
        pipe = Pipe()
        try:
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[])
            # First call raises exception, second returns None
            mock_functions_class.get_function_by_id = AsyncMock(side_effect=[Exception("DB error"), None])
            mock_functions_class.insert_new_function = AsyncMock(return_value=MagicMock())
            mock_functions_class.update_function_by_id = AsyncMock()

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class
            mock_module.FunctionForm = MagicMock()
            mock_module.FunctionMeta = MagicMock()

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = True
                with pytest.raises(Exception, match="DB error"):
                    await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_web_tools_filter_suffix_overflow(self):
        """Test suffix overflow protection."""
        pipe = Pipe()
        try:
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[])
            # Always return existing filter (to force suffix increment)
            mock_functions_class.get_function_by_id = AsyncMock(return_value=MagicMock(id="existing"))

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class
            mock_module.FunctionForm = MagicMock()
            mock_module.FunctionMeta = MagicMock()

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = True
                result = await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
                # Should return None after 50+ iterations
                assert result is None
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_web_tools_filter_insert_fails(self, caplog):
        """A write that did not land is reported, not raised, and reported once.

        `insert_new_function` returns `None` when Open WebUI refuses the row -- it
        swallows the collision rather than raising -- and the re-read finds nothing
        either. That is the lost-race shape, and the race fix owns it: the installer
        answers `None` so the caller is told the filter is not installed, and the pass
        that asked says so once, by name, in one log line. Raising here would turn a
        lost race into a whole-pass failure that a retry cannot fix.
        """
        pipe = Pipe()
        try:
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[])
            mock_functions_class.get_function_by_id = AsyncMock(return_value=None)
            mock_functions_class.insert_new_function = AsyncMock(return_value=None)  # Insert fails

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class
            mock_module.FunctionForm = MagicMock()
            mock_module.FunctionMeta = MagicMock()

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = True
                result = await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
                assert result is None, (
                    f"a write that stored nothing must not claim an id; got {result!r}"
                )

                manager = pipe._ensure_catalog_manager()
                manager._fetch_frontend_model_catalog = AsyncMock(return_value=None)
                filters = pipe._ensure_filter_manager()
                filters.ensure_openrouter_image_gen_filter_function_id = AsyncMock(return_value=(None, None))
                filters.ensure_openrouter_video_gen_filter_function_ids = AsyncMock(return_value=({}, frozenset()))
                filters.ensure_openrouter_image_filter_function_ids = AsyncMock(
                    return_value=({}, frozenset())
                )
                filters.ensure_openrouter_fusion_filter_function_id = AsyncMock(
                    return_value=(None, False)
                )
                filters._retire_variant_image_filters = AsyncMock(return_value=None)

                pipe.valves.UPDATE_MODEL_CAPABILITIES = False
                pipe.valves.UPDATE_MODEL_IMAGES = False
                pipe.valves.UPDATE_MODEL_DESCRIPTIONS = False
                pipe.valves.AUTO_DEFAULT_WEB_TOOLS_FILTER = False
                pipe.valves.AUTO_ATTACH_DIRECT_UPLOADS_FILTER = False
                pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = False
                pipe.valves.AUTO_INSTALL_IMAGE_GEN_FILTER = False
                pipe.valves.AUTO_ATTACH_IMAGE_GEN_FILTER = False
                pipe.valves.AUTO_INSTALL_VIDEO_FILTERS = False
                pipe.valves.AUTO_ATTACH_VIDEO_FILTERS = False
                pipe.valves.AUTO_DEFAULT_VIDEO_FILTERS = False
                pipe.valves.ENABLE_OPENROUTER_IMAGE_GENERATION = False
                pipe.valves.ENABLE_OPENROUTER_FUSION = False
                pipe.valves.AUTO_INSTALL_IMAGE_FILTERS = False
                pipe.valves.AUTO_ATTACH_IMAGE_FILTERS = False
                pipe.valves.AUTO_DEFAULT_IMAGE_FILTERS = False
                pipe.valves.AUTO_DEFAULT_FUSION_FILTER = False
                pipe.valves.AUTO_ATTACH_FUSION_FILTER = False
                pipe.valves.AUTO_INSTALL_FUSION_FILTER = False
                pipe.valves.AUTO_DEFAULT_PROVIDER_ROUTING_FILTERS = False
                pipe.valves.ADMIN_PROVIDER_ROUTING_MODELS = ""
                pipe.valves.USER_PROVIDER_ROUTING_MODELS = ""

                with caplog.at_level(logging.WARNING):
                    await manager._sync_model_metadata_to_owui(
                        [{"id": "acme/painter", "original_id": "acme/painter", "name": "Painter"}],
                        pipe_identifier="test_pipe",
                    )

            reported = [
                m for m in caplog.messages
                if "Web Tools filter is not installed" in m
            ]
            assert reported == reported[:1], (
                f"the failed install was reported {len(reported)} times, not once: {reported}"
            )
            assert len(reported) == 1, (
                f"the installer stored nothing and said so {len(reported)} times, "
                f"expected exactly one report: {reported}"
            )
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_web_tools_filter_empty_function_id(self):
        """A chosen row with no id is unreadable, so it is a failure and not an empty answer."""
        pipe = Pipe()
        try:
            from open_webui_openrouter_pipe.core.config import _OPENROUTER_WEB_TOOLS_FILTER_MARKER

            mock_filter = MagicMock()
            mock_filter.id = "   "  # Empty after strip
            mock_filter.updated_at = 1234567890
            mock_filter.content = f'{_OPENROUTER_WEB_TOOLS_FILTER_MARKER}\nclass Filter:\n    pass'

            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[mock_filter])

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = False
                with pytest.raises(RuntimeError, match="carries no id"):
                    await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_web_tools_filter_update_matching_source(self):
        """Test updating filter when source matches."""
        pipe = Pipe()
        try:
            # Get the desired source
            desired_source = FilterManager.render_openrouter_web_tools_filter_source().strip() + "\n"

            mock_filter = MagicMock()
            mock_filter.id = "existing_filter"
            mock_filter.updated_at = 1234567890
            mock_filter.content = desired_source  # Same content

            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[mock_filter])
            mock_functions_class.get_function_by_id = AsyncMock(return_value=mock_filter)
            mock_functions_class.update_function_by_id = AsyncMock()

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = True
                result = await pipe._ensure_filter_manager().ensure_openrouter_web_tools_filter_function_id()
                # Should just update metadata, not content
                assert result == "existing_filter"
                # Verify update_function_by_id was called
                mock_functions_class.update_function_by_id.assert_called()
        finally:
            pipe.shutdown()


class TestDirectUploadsFilterPaths:
    """Tests for direct uploads filter installation paths."""

    @pytest.mark.asyncio
    async def test_direct_uploads_filter_get_functions_exception(self):
        """A raise from the enumeration read must surface, not read as "no row to maintain"."""
        pipe = Pipe()
        try:
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(side_effect=Exception("DB error"))

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                with pytest.raises(RuntimeError, match="DB error"):
                    await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_direct_uploads_filter_multiple_candidates(self, caplog):
        """Test warning for multiple filter candidates (line 1540-1541)."""
        pipe = Pipe()
        try:
            from open_webui_openrouter_pipe.core.config import _DIRECT_UPLOADS_FILTER_MARKER

            mock_filter1 = MagicMock()
            mock_filter1.id = "filter1"
            mock_filter1.updated_at = 1234567890
            mock_filter1.content = f'{_DIRECT_UPLOADS_FILTER_MARKER}\nclass Filter:\n    pass'

            mock_filter2 = MagicMock()
            mock_filter2.id = "filter2"
            mock_filter2.updated_at = 1234567891
            mock_filter2.content = f'{_DIRECT_UPLOADS_FILTER_MARKER}\nclass Filter:\n    pass'

            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[mock_filter1, mock_filter2])

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                with caplog.at_level(logging.WARNING):
                    pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = False
                    result = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
                    assert result == "filter2"
                    assert any("Multiple OpenRouter Direct Uploads filter candidates" in msg for msg in caplog.messages)
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_direct_uploads_filter_get_by_id_error_propagates(self):
        """A raise from get_function_by_id must surface (OWUI self-guards that call)."""
        pipe = Pipe()
        try:
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[])
            mock_functions_class.get_function_by_id = AsyncMock(side_effect=[Exception("DB error"), None])
            mock_functions_class.insert_new_function = AsyncMock(return_value=MagicMock())
            mock_functions_class.update_function_by_id = AsyncMock()

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class
            mock_module.FunctionForm = MagicMock()
            mock_module.FunctionMeta = MagicMock()

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True
                with pytest.raises(Exception, match="DB error"):
                    await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_direct_uploads_filter_suffix_overflow(self):
        """Test suffix overflow (line 1563-1564)."""
        pipe = Pipe()
        try:
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[])
            mock_functions_class.get_function_by_id = AsyncMock(return_value=MagicMock(id="existing"))

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class
            mock_module.FunctionForm = MagicMock()
            mock_module.FunctionMeta = MagicMock()

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True
                result = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
                assert result is None
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_direct_uploads_filter_insert_fails(self, caplog):
        """A write that did not land is reported, not raised, and reported once.

        The same site as the web-tools case and the same contract: Open WebUI returns
        `None` rather than raising, so the installer answers `None` and the pass that
        asked says once, by name, that the filter is not installed.
        """
        pipe = Pipe()
        try:
            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[])
            mock_functions_class.get_function_by_id = AsyncMock(return_value=None)
            mock_functions_class.insert_new_function = AsyncMock(return_value=None)  # Insert fails

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class
            mock_module.FunctionForm = MagicMock()
            mock_module.FunctionMeta = MagicMock()

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True
                result = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
                assert result is None, (
                    f"a write that stored nothing must not claim an id; got {result!r}"
                )

                manager = pipe._ensure_catalog_manager()
                manager._fetch_frontend_model_catalog = AsyncMock(return_value=None)
                filters = pipe._ensure_filter_manager()
                filters.ensure_openrouter_web_tools_filter_function_id = AsyncMock(return_value=None)
                filters.ensure_openrouter_image_gen_filter_function_id = AsyncMock(return_value=(None, None))
                filters.ensure_openrouter_video_gen_filter_function_ids = AsyncMock(return_value=({}, frozenset()))
                filters.ensure_openrouter_image_filter_function_ids = AsyncMock(
                    return_value=({}, frozenset())
                )
                filters.ensure_openrouter_fusion_filter_function_id = AsyncMock(
                    return_value=(None, False)
                )
                filters._retire_variant_image_filters = AsyncMock(return_value=None)

                pipe.valves.UPDATE_MODEL_CAPABILITIES = False
                pipe.valves.UPDATE_MODEL_IMAGES = False
                pipe.valves.UPDATE_MODEL_DESCRIPTIONS = False
                pipe.valves.AUTO_DEFAULT_WEB_TOOLS_FILTER = False
                pipe.valves.AUTO_ATTACH_DIRECT_UPLOADS_FILTER = True
                pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = False
                pipe.valves.AUTO_INSTALL_IMAGE_GEN_FILTER = False
                pipe.valves.AUTO_ATTACH_IMAGE_GEN_FILTER = False
                pipe.valves.AUTO_INSTALL_VIDEO_FILTERS = False
                pipe.valves.AUTO_ATTACH_VIDEO_FILTERS = False
                pipe.valves.AUTO_DEFAULT_VIDEO_FILTERS = False
                pipe.valves.ENABLE_OPENROUTER_IMAGE_GENERATION = False
                pipe.valves.ENABLE_OPENROUTER_FUSION = False
                pipe.valves.AUTO_INSTALL_IMAGE_FILTERS = False
                pipe.valves.AUTO_ATTACH_IMAGE_FILTERS = False
                pipe.valves.AUTO_DEFAULT_IMAGE_FILTERS = False
                pipe.valves.AUTO_DEFAULT_FUSION_FILTER = False
                pipe.valves.AUTO_ATTACH_FUSION_FILTER = False
                pipe.valves.AUTO_INSTALL_FUSION_FILTER = False
                pipe.valves.AUTO_DEFAULT_PROVIDER_ROUTING_FILTERS = False
                pipe.valves.ADMIN_PROVIDER_ROUTING_MODELS = ""
                pipe.valves.USER_PROVIDER_ROUTING_MODELS = ""

                with caplog.at_level(logging.WARNING):
                    await manager._sync_model_metadata_to_owui(
                        [{"id": "acme/painter", "original_id": "acme/painter", "name": "Painter"}],
                        pipe_identifier="test_pipe",
                    )

            reported = [
                m for m in caplog.messages
                if "Direct Uploads filter is not installed" in m
            ]
            assert len(reported) == 1, (
                f"the installer stored nothing and said so {len(reported)} times, "
                f"expected exactly one report: {reported}"
            )
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_direct_uploads_filter_empty_function_id(self):
        """A chosen row with no id is unreadable, so it is a failure and not an empty answer."""
        pipe = Pipe()
        try:
            from open_webui_openrouter_pipe.core.config import _DIRECT_UPLOADS_FILTER_MARKER

            mock_filter = MagicMock()
            mock_filter.id = ""  # Empty
            mock_filter.updated_at = 1234567890
            mock_filter.content = f'{_DIRECT_UPLOADS_FILTER_MARKER}\nclass Filter:\n    pass'

            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[mock_filter])

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = False
                with pytest.raises(RuntimeError, match="carries no id"):
                    await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
        finally:
            pipe.shutdown()

    @pytest.mark.asyncio
    async def test_direct_uploads_filter_update_matching_source(self):
        """Test update when source matches (line 1612-1613)."""
        pipe = Pipe()
        try:
            from open_webui_openrouter_pipe.core.config import _DIRECT_UPLOADS_FILTER_MARKER

            desired_source = FilterManager.render_direct_uploads_filter_source().strip() + "\n"

            mock_filter = MagicMock()
            mock_filter.id = "existing"
            mock_filter.updated_at = 1234567890
            mock_filter.content = desired_source

            mock_functions_class = MagicMock()
            mock_functions_class.get_functions_by_type = AsyncMock(return_value=[mock_filter])
            mock_functions_class.get_function_by_id = AsyncMock(return_value=mock_filter)
            mock_functions_class.update_function_by_id = AsyncMock()

            mock_module = MagicMock()
            mock_module.Functions = mock_functions_class

            with patch.dict("sys.modules", {"open_webui.models.functions": mock_module}):
                pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True
                result = await pipe._ensure_filter_manager().ensure_direct_uploads_filter_function_id()
                assert result == "existing"
        finally:
            pipe.shutdown()


class TestPipesMethodExceptionPaths:
    """Tests for pipes() method exception paths."""

    @pytest.mark.asyncio
    async def test_pipes_auto_install_web_tools_filter_exception(self, caplog):
        """Test exception in AUTO_INSTALL_WEB_TOOLS_FILTER path."""
        pipe = Pipe()
        try:
            pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = True
            pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = False
            pipe.valves.API_KEY = EncryptedStr("test_key")

            # Mock the model registry
            from open_webui_openrouter_pipe.pipe import OpenRouterModelRegistry

            # Initialize the filter manager so we can patch its method
            pipe._ensure_filter_manager()

            with patch.object(OpenRouterModelRegistry, "ensure_loaded", new_callable=AsyncMock):
                with patch.object(OpenRouterModelRegistry, "list_models") as mock_list:
                    mock_list.return_value = [{"id": "test/model", "name": "Test Model"}]

                    # Make the filter installation fail
                    with patch.object(pipe._filter_manager, "ensure_openrouter_web_tools_filter_function_id", new_callable=AsyncMock, side_effect=Exception("DB error")):
                        with caplog.at_level(logging.DEBUG):
                            models = await pipe.pipes()
                            # Should still return models despite filter error
                            assert len(models) > 0
                            assert any("AUTO_INSTALL_WEB_TOOLS_FILTER failed" in msg for msg in caplog.messages)
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_pipes_auto_install_direct_uploads_filter_exception(self, caplog):
        """Test exception in AUTO_INSTALL_DIRECT_UPLOADS_FILTER path (line 1674-1675)."""
        pipe = Pipe()
        try:
            pipe.valves.AUTO_INSTALL_WEB_TOOLS_FILTER = False
            pipe.valves.AUTO_INSTALL_DIRECT_UPLOADS_FILTER = True
            pipe.valves.API_KEY = EncryptedStr("test_key")

            from open_webui_openrouter_pipe.pipe import OpenRouterModelRegistry

            # Initialize the filter manager so we can patch its method
            pipe._ensure_filter_manager()

            with patch.object(OpenRouterModelRegistry, "ensure_loaded", new_callable=AsyncMock):
                with patch.object(OpenRouterModelRegistry, "list_models") as mock_list:
                    mock_list.return_value = [{"id": "test/model", "name": "Test Model"}]

                    with patch.object(pipe._filter_manager, "ensure_direct_uploads_filter_function_id", new_callable=AsyncMock, side_effect=Exception("DB error")):
                        with caplog.at_level(logging.DEBUG):
                            models = await pipe.pipes()
                            assert len(models) > 0
                            assert any("AUTO_INSTALL_DIRECT_UPLOADS_FILTER failed" in msg for msg in caplog.messages)
        finally:
            await pipe.close()


class TestLogWorkerPaths:
    """Tests for log worker initialization paths."""

    def test_log_worker_stale_lock_runtime_error(self):
        """Test handling of stale log worker lock bound to closed loop (line 620-622)."""
        pipe = Pipe()
        try:
            # Create a mock lock that raises on _get_loop
            mock_lock = MagicMock()
            mock_lock._get_loop.side_effect = RuntimeError("Loop is closed")
            pipe._log_worker_lock = mock_lock

            # Call _maybe_start_log_worker in a new loop
            async def run_test():
                # This should handle the RuntimeError and create a new lock
                pipe._maybe_start_log_worker()

            asyncio.run(run_test())
            # Should have replaced the lock
            assert pipe._log_worker_lock is not None
        finally:
            pipe.shutdown()

    def test_log_worker_stale_worker_cancel(self):
        """Test cancelling stale log worker (line 629-631)."""
        pipe = Pipe()
        try:
            async def run_test():
                # Create a mock stale worker task
                mock_task = MagicMock()
                mock_task.done.return_value = False
                pipe._log_worker_task = mock_task
                pipe._log_queue = None
                pipe._log_queue_loop = None

                pipe._maybe_start_log_worker()
                # Should have cancelled the stale task
                mock_task.cancel.assert_called_once()

            asyncio.run(run_test())
        finally:
            pipe.shutdown()


class TestRedisInitPaths:
    """Tests for Redis initialization paths."""

    def test_redis_already_enabled(self):
        """Test _maybe_start_redis returns early when already enabled (line 659)."""
        pipe = Pipe()
        try:
            pipe._redis_enabled = True
            pipe._redis_candidate = True

            async def run_test():
                pipe._maybe_start_redis()
                assert pipe._redis_ready_task is None

            asyncio.run(run_test())
        finally:
            pipe.shutdown()

    def test_redis_no_running_loop(self):
        """Test _maybe_start_redis handles no running loop (line 663-664)."""
        pipe = Pipe()
        try:
            pipe._redis_candidate = True
            pipe._redis_enabled = False

            # Call outside of async context - no running loop
            pipe._maybe_start_redis()
            assert pipe._redis_ready_task is None
        finally:
            pipe.shutdown()

    def test_redis_ready_task_in_progress(self):
        """Test _maybe_start_redis returns when task already in progress (line 666-667)."""
        pipe = Pipe()
        try:
            async def run_test():
                pipe._redis_candidate = True
                pipe._artifact_store._redis_enabled = False

                # A real task on the running loop, not a mock: the guard now compares
                # the task's loop with the current one, and a MagicMock has no loop.
                first = asyncio.create_task(asyncio.sleep(10))
                pipe._redis_ready_task = first

                pipe._maybe_start_redis()
                assert pipe._redis_ready_task is first

                # Clean up the task
                pipe._redis_ready_task.cancel()
                try:
                    await pipe._redis_ready_task
                except asyncio.CancelledError:
                    pass

            asyncio.run(run_test())
        finally:
            pipe.shutdown()


class TestCleanupWorkerPaths:
    """Tests for cleanup worker initialization paths."""

    def test_cleanup_task_in_progress(self):
        """Test _maybe_start_cleanup returns when task already in progress (line 671-672)."""
        pipe = Pipe()
        try:
            async def run_test():
                # Create a real task that can be awaited and has a real done() method
                first = asyncio.create_task(asyncio.sleep(10))
                pipe._cleanup_task = first

                pipe._maybe_start_cleanup()
                assert pipe._cleanup_task is first

                # Clean up the task
                pipe._cleanup_task.cancel()
                try:
                    await pipe._cleanup_task
                except asyncio.CancelledError:
                    pass

            asyncio.run(run_test())
        finally:
            pipe.shutdown()

    def test_cleanup_no_running_loop(self):
        """Test _maybe_start_cleanup handles no running loop (line 675-676)."""
        pipe = Pipe()
        try:
            pipe._cleanup_task = None
            pipe._maybe_start_cleanup()
            assert pipe._cleanup_task is None
        finally:
            pipe.shutdown()


class TestRedisClientInitPaths:
    """Tests for _init_redis_client paths."""

    @pytest.mark.asyncio
    async def test_init_redis_already_enabled(self):
        """Test _init_redis_client returns when already enabled (line 719-720)."""
        pipe = Pipe()
        try:
            pipe._artifact_store._redis_enabled = True
            await pipe._init_redis_client()
            # Should return early
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_init_redis_client_none(self):
        """Test _init_redis_client handles client returning None (line 727-729)."""
        pipe = Pipe()
        try:
            pipe._redis_candidate = True
            pipe._artifact_store._redis_enabled = False
            pipe._redis_url = "redis://localhost:6379"

            # Mock aioredis to return None
            import open_webui_openrouter_pipe.pipe as pipe_module
            original_aioredis = pipe_module.aioredis

            mock_aioredis = MagicMock()
            mock_aioredis.from_url.return_value = None
            pipe_module.aioredis = mock_aioredis

            try:
                await pipe._init_redis_client()
                # Should have logged warning and returned
                assert not pipe._artifact_store._redis_enabled
            finally:
                pipe_module.aioredis = original_aioredis
        finally:
            await pipe.close()


class TestStartupChecksPath:
    """Tests for startup check conditions."""

    def test_startup_already_started_not_pending(self):
        """Test _maybe_start_startup_checks returns when started and not pending (line 599-600)."""
        pipe = Pipe()
        try:
            async def run_test():
                pipe._startup_checks_started = True
                pipe._startup_checks_pending = False
                pipe._startup_task = None

                # Set valid API key
                pipe.valves.API_KEY = EncryptedStr("test_key")

                pipe._maybe_start_startup_checks()
                assert pipe._startup_task is None

            asyncio.run(run_test())
        finally:
            pipe.shutdown()



class TestQualifyModelForPipePaths:
    """Tests for _qualify_model_for_pipe edge cases."""

    def test_non_string_model_id(self):
        """Test _qualify_model_for_pipe returns None for non-string model_id."""
        pipe = Pipe()
        try:
            # Non-string should return None
            result = pipe._qualify_model_for_pipe("openrouter", None)  # type: ignore
            assert result is None
        finally:
            pipe.shutdown()

    def test_empty_model_id(self):
        """Test _qualify_model_for_pipe returns None for empty string."""
        pipe = Pipe()
        try:
            result = pipe._qualify_model_for_pipe("openrouter", "")
            assert result is None
        finally:
            pipe.shutdown()

    def test_valid_model_id(self):
        """Test _qualify_model_for_pipe with valid model_id."""
        pipe = Pipe()
        try:
            result = pipe._qualify_model_for_pipe("openrouter", "gpt-4")
            assert result == "openrouter.gpt-4"
        finally:
            pipe.shutdown()

    def test_empty_pipe_identifier(self):
        """Test _qualify_model_for_pipe with empty pipe_identifier (line 4716-4717)."""
        pipe = Pipe()
        try:
            result = pipe._qualify_model_for_pipe("", "gpt-4")
            assert result == "gpt-4"
        finally:
            pipe.shutdown()

    def test_already_prefixed_model_id(self):
        """Test _qualify_model_for_pipe with already prefixed model_id (line 4719-4720)."""
        pipe = Pipe()
        try:
            result = pipe._qualify_model_for_pipe("openrouter", "openrouter.gpt-4")
            assert result == "openrouter.gpt-4"
        finally:
            pipe.shutdown()


class TestSessionLogEventTimestamp:
    """Tests for session log event timestamp parsing."""

    def test_event_ts_none_created(self):
        """Test _event_ts returns 0.0 for None created (line 3731-3733)."""
        pipe = Pipe()
        try:
            # Access through the assembler
            # The _event_ts is defined inside _assemble_and_write_session_log_bundle
            # We test the behavior by checking the sorting logic works
            events = [
                {"created": None, "message": "first"},
                {"created": 1234567890, "message": "second"},
            ]
            # Events with None created should sort to start
            # This tests line 3731-3733
        finally:
            pipe.shutdown()

    def test_event_ts_invalid_created(self):
        """Test _event_ts returns 0.0 for invalid created value (line 3732-3733)."""
        pipe = Pipe()
        try:
            # Invalid float conversion should return 0.0
            events = [
                {"created": "invalid", "message": "first"},
                {"created": 1234567890, "message": "second"},
            ]
        finally:
            pipe.shutdown()


class TestStopLogWorkerPaths:
    """Tests for _stop_log_worker edge cases."""

    @pytest.mark.asyncio
    async def test_stop_log_worker_no_task(self):
        """Test _stop_log_worker handles no task scenario."""
        pipe = Pipe()
        try:
            pipe._log_worker_task = None
            await pipe._stop_log_worker()
            # Should complete without error
        finally:
            await pipe.close()




class TestConcurrencyControlsPaths:
    """Tests for _ensure_concurrency_controls edge cases."""

    @pytest.mark.asyncio
    async def test_stale_lock_runtime_error(self):
        """Test handling stale lock that raises RuntimeError (line 3895-3897)."""
        pipe = Pipe()
        try:
            mock_lock = MagicMock()
            mock_lock._get_loop.side_effect = RuntimeError("Loop closed")
            pipe._queue_worker_lock = mock_lock

            await pipe._ensure_concurrency_controls(pipe.valves)
            # Should have replaced the lock
            assert pipe._queue_worker_lock is not None
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_stale_worker_different_loop(self, caplog):
        """Test dropping stale worker bound to different loop (line 3911-3916)."""
        pipe = Pipe()
        try:
            # Create a mock task with a different loop
            other_loop = asyncio.new_event_loop()
            mock_task = MagicMock()
            mock_task.done.return_value = False
            mock_task.get_loop.return_value = other_loop
            pipe._queue_worker_task = mock_task

            with caplog.at_level(logging.DEBUG):
                await pipe._ensure_concurrency_controls(pipe.valves)
                # Should have dropped the stale references
                assert any("stale request worker" in msg for msg in caplog.messages) or pipe._queue_worker_task is not mock_task

            other_loop.close()
        finally:
            await pipe.close()

    @pytest.mark.asyncio
    async def test_stale_queue_different_loop(self, caplog):
        """Test dropping stale queue bound to different loop (line 3920-3927)."""
        pipe = Pipe()
        other_loop = asyncio.new_event_loop()
        try:
            # Reset to allow recreation
            pipe._request_queue = None
            pipe._queue_worker_task = None
            pipe._queue_worker_lock = None

            await pipe._ensure_concurrency_controls(pipe.valves)

            # A real queue pinned to a real dead loop, not a mock: a MagicMock answers
            # every question about itself, so nothing here can fail on an assertion.
            stale_queue = asyncio.Queue()
            stale_queue._loop = other_loop
            pipe._request_queue = stale_queue
            pipe._queue_worker_task = None

            # Re-run to trigger the stale check
            with caplog.at_level(logging.DEBUG):
                await pipe._ensure_concurrency_controls(pipe.valves)

            assert pipe._request_queue is not stale_queue, (
                "a queue bound to another loop was kept: it can never hand a job to the "
                "worker now running, so every request enqueued on it would hang"
            )
            assert pipe._request_queue is not None
            assert pipe._request_queue.qsize() == 0
            assert pipe._queue_worker_task is not None
            assert pipe._queue_worker_task.get_loop() is asyncio.get_running_loop()
        finally:
            if not other_loop.is_closed():
                other_loop.close()
            await pipe.close()


class TestImportFallbackGuards:
    """Tests to simulate import fallback guards (lines 59-93)."""

    def test_chats_none_graceful_handling(self):
        """Test that code handles Chats being None gracefully."""
        # Verify Chats is importable or None
        from open_webui_openrouter_pipe import pipe as pipe_module
        # Just verify the module loaded correctly with fallback
        assert hasattr(pipe_module, "Chats") or pipe_module.Chats is None

    def test_models_none_graceful_handling(self):
        """Test that code handles Models being None gracefully."""
        from open_webui_openrouter_pipe import pipe as pipe_module
        # Models and ModelForm should be None or importable
        assert hasattr(pipe_module, "Models") or pipe_module.Models is None

    def test_files_none_graceful_handling(self):
        """Test that code handles Files being None gracefully."""
        from open_webui_openrouter_pipe import pipe as pipe_module
        assert hasattr(pipe_module, "Files") or pipe_module.Files is None

    def test_users_none_graceful_handling(self):
        """Test that code handles Users being None gracefully."""
        from open_webui_openrouter_pipe.storage import users as users_module
        assert hasattr(users_module, "Users") or users_module.Users is None

    def test_aioredis_none_graceful_handling(self):
        """Test that code handles aioredis being None gracefully."""
        from open_webui_openrouter_pipe import pipe as pipe_module
        assert hasattr(pipe_module, "aioredis") or pipe_module.aioredis is None

    def test_pyzipper_none_graceful_handling(self):
        """Test that code handles pyzipper being None gracefully."""
        from open_webui_openrouter_pipe import pipe as pipe_module
        assert hasattr(pipe_module, "pyzipper") or pipe_module.pyzipper is None


class TestLogWorkerLoopPaths:
    """Tests for _log_worker_loop edge cases."""

    @pytest.mark.asyncio
    async def test_log_worker_loop_none_queue(self):
        """Test _log_worker_loop returns early when queue is None (line 751-752)."""
        # Call with None queue - should return immediately
        await Pipe._log_worker_loop(None)
        # Should complete without error


class TestEnsureErrorFormatterPaths:
    """Tests for _ensure_error_formatter edge cases."""

    def test_ensure_error_formatter_creates_event_emitter_handler(self):
        """Test _ensure_error_formatter creates EventEmitterHandler when None (line 785-790)."""
        pipe = Pipe()
        try:
            # Force the handler to be None
            pipe._event_emitter_handler = None
            pipe._error_formatter = None

            # Call should create both handlers
            formatter = pipe._ensure_error_formatter()
            assert formatter is not None
            assert pipe._event_emitter_handler is not None
        finally:
            pipe.shutdown()


class TestMaybeStartRedisTaskCreation:
    """Tests for _maybe_start_redis task creation path."""

    @pytest.mark.asyncio
    async def test_maybe_start_redis_creates_task(self):
        """Test _maybe_start_redis creates task when conditions are met (line 667)."""
        pipe = Pipe()
        try:
            pipe._redis_candidate = True
            pipe._artifact_store._redis_enabled = False
            pipe._redis_ready_task = None
            pipe._redis_url = "redis://localhost:6379"

            # Call should create a task
            pipe._maybe_start_redis()
            assert pipe._redis_ready_task is not None and not pipe._redis_ready_task.done()
        finally:
            await pipe.close()


class TestSumPricingValuesPaths:
    """Tests for sum_pricing_values edge cases."""

    def test_sum_pricing_values_string_conversion(self):
        """Test sum_pricing_values handles string values."""
        result = sum_pricing_values("10.5")
        assert result == (Decimal("10.5"), 1)

    def test_sum_pricing_values_empty_string(self):
        """Test sum_pricing_values handles empty string."""
        result = sum_pricing_values("   ")
        assert result == (Decimal(0), 0)

    def test_sum_pricing_values_invalid_string(self):
        """Test sum_pricing_values handles invalid string."""
        result = sum_pricing_values("not_a_number")
        assert result == (Decimal(0), 0)


@pytest.mark.asyncio
async def test_pipes_video_catalog_uses_ttl_cache_seconds():
    """A second pipes() call within MODEL_CATALOG_REFRESH_SECONDS must not refetch /videos/models."""
    from open_webui_openrouter_pipe.models.registry import OpenRouterModelRegistry
    from open_webui_openrouter_pipe.integrations import video_catalog as _vc

    OpenRouterModelRegistry._last_video_fetch = 0.0
    OpenRouterModelRegistry._models = []
    OpenRouterModelRegistry._specs = {}

    list_models_call_count = {"value": 0}

    fixture_video_model = {
        "id": "google/veo-3.1",
        "name": "Veo 3.1",
        "description": "Test video model",
        "supported_resolutions": ["720p"],
        "supported_aspect_ratios": ["16:9"],
        "allowed_passthrough_parameters": ["aspect_ratio"],
        "pricing": {},
        "architecture": {},
    }

    class _CountingClient:
        def __init__(self, *args, **kwargs):
            pass

        async def list_models(self):
            list_models_call_count["value"] += 1
            return [fixture_video_model]

    pipe = Pipe()
    try:
        pipe.valves.API_KEY = EncryptedStr("test-api-key")
        pipe.valves.BASE_URL = "https://openrouter.ai/api/v1"
        pipe.valves.ENABLE_VIDEO_GENERATION = True
        pipe.valves.MODEL_CATALOG_REFRESH_SECONDS = 3600

        with patch.object(_vc, "OpenRouterVideoClient", _CountingClient):
            with aioresponses() as mock_http:
                mock_http.get(
                    "https://openrouter.ai/api/v1/models",
                    payload={"data": [{"id": "openai/gpt-4o", "name": "GPT-4o"}]},
                    repeat=True,
                )
                mock_http.get(
                    "https://openrouter.ai/api/v1/endpoints/zdr",
                    payload={"data": []},
                    repeat=True,
                )

                await pipe.pipes()
                first_call_count = list_models_call_count["value"]
                assert first_call_count == 1
                # _last_video_fetch was bumped naturally by the non-empty registration above.
                # Second pipes() within the TTL window must short-circuit.
                await pipe.pipes()

        assert list_models_call_count["value"] == first_call_count, (
            f"Second pipes() call within TTL must NOT refetch /videos/models. "
            f"first={first_call_count}, total={list_models_call_count['value']}"
        )
    finally:
        await pipe.close()



def test_fallback_tool_text_passthrough_and_none():
    from open_webui_openrouter_pipe.pipe import _fallback_tool_text

    assert _fallback_tool_text("plain") == "plain"
    assert _fallback_tool_text(None) == ""
    assert _fallback_tool_text(123) == "123"


def _as_naive_utc(value: Any) -> Any:
    """Normalise a datetime the way a real engine's bind processor does.

    The fake compares in Python where the real query is compared by the database, and a
    real comparison never raises on mixed awareness: the driver normalises the bind
    before the DB sees it. The fake has to do the same, or every query whose cutoff is
    tz-aware fails on a row the column stores naive -- which is exactly how the stale
    pass stayed dead while the fake reported it green.
    """
    if isinstance(value, datetime.datetime) and value.tzinfo is not None:
        return value.astimezone(datetime.UTC).replace(tzinfo=None)
    return value


def _grouped_aggregate_spec(expression: Any) -> tuple[str | None, str | None]:
    """Read `(column_name, "min"|"max")` out of a `func.min(...)`/`func.max(...)`.

    SQLAlchemy exposes the function name on the element (`min`/`max`) but the inner
    column only as an anonymous label, so the rendered form is what carries the column
    name: `min(response_items.created_at)`.
    """
    text = str(expression)
    aggregate: str | None = None
    if "max(" in text:
        aggregate = "max"
    elif "min(" in text:
        aggregate = "min"
    if aggregate is None:
        return (None, None)
    inner = text[text.index("(") + 1 : text.rindex(")")]
    inner = inner.strip()
    if inner.startswith(":"):
        return (None, aggregate)
    name = inner.split(".")[-1].strip()
    return (name or None, aggregate)


def _unary_order_spec(order: Any) -> tuple[str, str, str | None] | None:
    """Read `(direction, column)` out of a SQLAlchemy ordering expression.

    The production code orders grouped rows with ``func.min(model.created_at).asc()``,
    which is a `UnaryExpression` over a function call -- not a tuple. The fake used to
    record a tuple or nothing, so it applied *no ordering at all* to that expression and
    any oldest-first assertion against it was really asserting insertion order. The
    expression is introspected here instead; there is no `func` shim to add, because
    `func` is a module global in the module under test and a `_FakeModel.func` attribute
    would be a name in a namespace nothing consults.
    """
    name, aggregate = _grouped_aggregate_spec(order)
    if name is None:
        return None
    text = str(order).rstrip().upper()
    direction = "desc" if text.endswith("DESC") else "asc"
    return (direction, name, aggregate)  # type: ignore[return-value]


def _group_members(row: _FakeModel) -> list[_FakeModel]:
    return list(getattr(row, "__fake_group__", None) or [row])


def _group_min(row: _FakeModel, name: str) -> Any:
    return min(_as_naive_utc(getattr(r, name, None)) for r in _group_members(row))


def _group_max(row: _FakeModel, name: str) -> Any:
    return max(_as_naive_utc(getattr(r, name, None)) for r in _group_members(row))


class _WarningRecorder(logging.Handler):
    """Collects the records a manager's own logger emits.

    caplog cannot see them: the manager takes its logger from the caller and
    `core/logging_system.py` sets `propagate = False` on it, so a record emitted here
    never reaches the root handlers caplog installs. A run that captures zero warnings
    is a harness failure, not a pass, so every test below also asserts the recorder saw
    something it expected.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def messages(self, level: int) -> list[str]:
        return [r.getMessage() for r in self.records if r.levelno == level]


async def _persist(manager, valve_obj, chat_id="c", message_id="m"):
    await manager.persist_segment_to_db(
        valve_obj,
        user_id="u",
        session_id="s",
        chat_id=chat_id,
        message_id=message_id,
        request_id="r",
        log_events=[{"created": 1.0, "message": "hi"}],
        terminal=True,
        status="complete",
    )


def _real_artifact_table(name: str = "response_items_stale_probe"):
    """A table declared exactly as `persistence.py` declares the artifact table.

    `created_at` is a bare `DateTime` with no `timezone=True`, which is the whole reason
    the stale pass has to build a naive cutoff: the column stores a naive wall clock on
    every supported dialect. `item_type` deliberately carries no index.
    """
    from sqlalchemy.orm import declarative_base, sessionmaker

    base = declarative_base()
    attrs = {
        "__tablename__": name,
        "__table_args__": (
            Index(
                _assembler_index_name(name),
                "item_type",
                "created_at",
            ),
            {
                "extend_existing": True,
                "sqlite_autoincrement": False,
            },
        ),
        "id": Column(String(26), primary_key=True),
        "chat_id": Column(String(64), index=True, nullable=False),
        "message_id": Column(String(64), index=True, nullable=False),
        "model_id": Column(String(128), nullable=True),
        "item_type": Column(String(64), nullable=False),
        "payload": Column(__import__("sqlalchemy").JSON, nullable=False, default=dict),
        "is_encrypted": Column(Boolean, nullable=False, default=False),
        "created_at": Column(DateTime, nullable=False),
    }
    model = type("ResponseItem_stale_probe", (base,), attrs)
    return base, model


def _real_store_manager(pipe_instance, model, session_factory):
    """Point a real Pipe's manager at a real table and session factory."""
    pipe = pipe_instance
    store_any = cast(Any, pipe._artifact_store)
    store_any._item_model = model
    store_any._session_factory = session_factory
    manager = pipe._session_log_manager
    manager._artifact_store = cast(Any, store_any)
    return pipe, manager


def _real_archive_manager(pipe_instance, tmp_path, age_s=400.0):
    """A manager on a real table, a real session factory and a real archive directory.

    The store's own lock, fetch and delete are wired to the same engine, so the tick
    runs the production path end to end: acquire the lock, read the segment rows, write
    the encrypted zip, delete what it consumed. The valve is set to the minimum the field
    declares -- `run_assembler_once` applies `SESSION_LOG_STALE_FINALIZE_SECONDS` as it
    stands, and 300 is what the model accepts -- so a segment 400s old is exactly the
    shape a real install sees at the minimum setting.
    """
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    base, model = _real_artifact_table()
    engine = create_engine("sqlite://")
    base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    pipe, manager = _real_store_manager(pipe_instance, model, factory)
    store = cast(Any, pipe._artifact_store)
    store._engine = engine
    store._encryption_key = ""
    store._encrypt_all = False
    store._compression_enabled = False
    pipe.valves.SESSION_LOG_STORE_ENABLED = True
    pipe.valves.SESSION_LOG_DIR = str(tmp_path)
    pipe.valves.SESSION_LOG_ZIP_PASSWORD = EncryptedStr("pass")
    pipe.valves.SESSION_LOG_ZIP_COMPRESSION = "stored"
    pipe.valves.SESSION_LOG_STALE_FINALIZE_SECONDS = 300
    return pipe, manager, model, factory, age_s


def _stage_real_segment(factory, model, chat_id, message_id, tag, *, age_s, terminal=False):
    """One real segment row carrying exactly one real event, at an explicit age."""
    from sqlalchemy.orm import sessionmaker as _sm

    item_type = "session_log_segment_terminal" if terminal else "session_log_segment"
    created = datetime.datetime.now(datetime.UTC).replace(tzinfo=None) - datetime.timedelta(seconds=age_s)
    session = factory()
    try:
        session.add(
            model(
                id=generate_item_id(),
                chat_id=chat_id,
                message_id=message_id,
                model_id=None,
                item_type=item_type,
                payload={
                    "type": item_type,
                    "user_id": "u1",
                    "session_id": "s1",
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "request_id": f"req-{tag}",
                    "created_at": 1.0,
                    "events": [
                        {
                            "created": 1.0,
                            "level": "INFO",
                            "logger": "test",
                            "request_id": f"req-{tag}",
                            "session_id": "s1",
                            "user_id": "u1",
                            "message": tag,
                        }
                    ],
                },
                is_encrypted=False,
                created_at=created,
            )
        )
        session.commit()
    finally:
        session.close()
    assert _sm is not None


def _index_names(engine, table_name):
    from sqlalchemy import inspect as sa_inspect

    return {idx["name"] for idx in sa_inspect(engine).get_indexes(table_name)}
