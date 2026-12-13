"""Tests for the rendered OpenRouter Fusion filter."""
# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportOptionalSubscript=false, reportIndexIssue=false, reportMissingImports=false
from __future__ import annotations

import asyncio
import ast
import re
import sys
from types import ModuleType

import pytest

from open_webui_openrouter_pipe.filters.fusion_filter_renderer import (
    FUSION_FILTER_FUNCTION_ID,
    canonical_model_slug,
    is_fusion_model,
    render_openrouter_fusion_filter_source,
)

MARKER = "openrouter_pipe:fusion_filter:v1"
FUSION = "openrouter/fusion"                               # raw OpenRouter slug
PREFIXED = "openrouter.openrouter/fusion"                  # pipe-prefix + raw slug
SANITIZED = "openrouter.fusion"                            # sanitize_model_id: '/'->'.'
OWUI_FULL = "open_webui_openrouter_pipe.openrouter.fusion"  # real runtime body["model"]
OWUI_SHORT = "openrouter.openrouter.fusion"                # pipe-prefix == "openrouter"


def _exec_as(source: str, module_name: str) -> ModuleType:
    """Execute ``source`` into a module named ``module_name``, the way OWUI installs a row.

    ``open_webui/utils/plugin.py`` execs a filter function's stored source into a module
    called ``function_{function_id}``, and re-execs a *new* module object under that same
    name when the stored content changed.  A stand-in class defined in this test file
    carries this file's name instead, which is neither this row's nor any other row's."""
    if "open_webui.env" not in sys.modules:
        env_mock = ModuleType("open_webui.env")
        env_mock.SRC_LOG_LEVELS = {}  # type: ignore[attr-defined]
        sys.modules["open_webui.env"] = env_mock
    module = ModuleType(module_name)
    module.__file__ = f"<{module_name}_rendered>"
    sys.modules[module_name] = module
    exec(compile(source, f"<{module_name}>", "exec"), module.__dict__)  # noqa: S102 - testing generated source
    return module


def _load(module_name: str = "fusion_filter_rendered") -> ModuleType:
    """Load the rendered filter as a real module — the way OWUI installs it — so
    pydantic can resolve the Literal forward refs (mirrors
    tests/test_image_generation.py:_load_filter_from_source)."""
    src = render_openrouter_fusion_filter_source(marker=MARKER)
    ast.parse(src)  # rendered source must be valid Python
    module = _exec_as(src, module_name)
    module.Filter.UserValves.model_rebuild()
    module.Filter.Valves.model_rebuild()
    return module


async def _inlet(body, *, valves=None, metadata=None, allow_non_fusion=False):
    mod = _load()
    f = mod.Filter()
    if allow_non_fusion:
        f.valves.ALLOW_ON_NON_FUSION_MODELS = True
    # A built `UserValves`, not a raw dict: Open WebUI's `apply_user_valves` runs
    # `UserValves(**row)` and assigns the result (`utils/filter.py:44-47`, `:147-156`),
    # so a dict in that slot is a shape the host never produces and the filter is not
    # required to read one.
    return await f.inlet(body, metadata, {"valves": mod.Filter.UserValves(**(valves or {}))})


def _fusion_plugin(body):
    plugins = body.get("plugins") or []
    return next((p for p in plugins if isinstance(p, dict) and p.get("id") == "fusion"), None)


# --- rendering / identity ----------------------------------------------------

def test_rendered_source_is_valid_python_and_self_contained():
    src = render_openrouter_fusion_filter_source(marker=MARKER)
    ast.parse(src)
    assert MARKER in src
    assert f"id: {FUSION_FILTER_FUNCTION_ID}" in src
    assert "class Filter" in src
    assert "open_webui_openrouter_pipe" not in src  # must not import the pipe at runtime


# --- model gating ------------------------------------------------------------

@pytest.mark.parametrize("mid", [FUSION, PREFIXED, SANITIZED, OWUI_FULL, OWUI_SHORT])
def test_is_fusion_model_matches(mid):
    assert is_fusion_model(mid) is True


@pytest.mark.parametrize("mid", [
    "openai/gpt-4o", "openrouter/fusion-pro", "x/openrouter/fusion", "fusion", "", 123,
])
def test_is_fusion_model_rejects(mid):
    assert is_fusion_model(mid) is False


def test_canonical_slug_strips_pipe_prefix():
    assert canonical_model_slug(PREFIXED) == FUSION
    assert canonical_model_slug(FUSION) == FUSION


# --- fusion-flash forward-compat ---------------------------------------------

FLASH = "openrouter/fusion-flash"
FLASH_PREFIXED = "openrouter.openrouter/fusion-flash"
FLASH_SANITIZED = "openrouter.fusion-flash"
FLASH_OWUI_FULL = "open_webui_openrouter_pipe.openrouter.fusion-flash"


FLASH_OWUI_SHORT = "openrouter.openrouter.fusion-flash"


@pytest.mark.parametrize("mid", [FLASH, FLASH_PREFIXED, FLASH_SANITIZED, FLASH_OWUI_FULL, FLASH_OWUI_SHORT])
def test_is_fusion_model_matches_flash_forms(mid):
    assert is_fusion_model(mid) is True


@pytest.mark.parametrize("mid", [
    "openrouter/fusion-flashy", "openrouter/fusion-flash-pro", "openrouter/flash",
])
def test_is_fusion_model_rejects_flash_lookalikes(mid):
    assert is_fusion_model(mid) is False


@pytest.mark.asyncio
async def test_rendered_filter_inlet_handles_flash_id():
    """The BAKED pattern copy inside the rendered filter source must match flash too
    (the module-level and baked regexes are independent copies)."""
    body = {"model": FLASH_OWUI_FULL, "input": "hi"}
    out = await _inlet(body, valves={"FUSION_PRESET": "general-high"})
    cfg = _fusion_plugin(out)
    assert cfg is not None
    assert cfg.get("preset") == "general-high"


# --- hard lock ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_noop_on_non_fusion_model_by_default():
    body = {"model": "openai/gpt-4o", "input": "hi"}
    out = await _inlet(body, valves={"FUSION_PRESET": "general-high"})
    assert "plugins" not in out  # untouched


@pytest.mark.asyncio
async def test_acts_on_non_fusion_model_when_allowed():
    body = {"model": "openai/gpt-4o", "input": "hi"}
    out = await _inlet(body, valves={"FUSION_PRESET": "general-high"}, allow_non_fusion=True)
    assert _fusion_plugin(out) == {"id": "fusion", "preset": "general-high"}


@pytest.mark.asyncio
async def test_inlet_acts_on_real_owui_model_id():
    # Regression: the real runtime body["model"] is the sanitized, function-prefixed
    # all-dots id (sanitize_model_id rewrites '/'->'.'), NOT the raw slug. The inlet
    # must still recognize it as the fusion model and inject config — otherwise the
    # filter is a no-op on the very model it is auto-attached to.
    out = await _inlet({"model": OWUI_FULL}, valves={"FUSION_PRESET": "general-high"})
    assert _fusion_plugin(out) == {"id": "fusion", "preset": "general-high"}


# --- config mapping ----------------------------------------------------------

@pytest.mark.asyncio
async def test_alias_with_no_overrides_adds_no_plugin():
    body = {"model": PREFIXED, "input": "hi"}
    out = await _inlet(body)
    assert "plugins" not in out  # don't append an empty {"id":"fusion"} on the alias


@pytest.mark.asyncio
async def test_preset_maps():
    out = await _inlet({"model": FUSION}, valves={"FUSION_PRESET": "general-budget"})
    assert _fusion_plugin(out) == {"id": "fusion", "preset": "general-budget"}


@pytest.mark.asyncio
async def test_panel_and_judge_and_max_tool_calls_map():
    out = await _inlet({"model": FUSION}, valves={
        "FUSION_ANALYSIS_MODELS": "openai/gpt-4o-mini, anthropic/claude-3.5-haiku",
        "FUSION_JUDGE_MODEL": "openai/gpt-4o-mini",
        "FUSION_MAX_TOOL_CALLS": 5,
    })
    p = _fusion_plugin(out)
    assert p["analysis_models"] == ["openai/gpt-4o-mini", "anthropic/claude-3.5-haiku"]
    assert p["model"] == "openai/gpt-4o-mini"
    assert p["max_tool_calls"] == 5


@pytest.mark.parametrize("n,raises", [(8, False), (9, True)])
def test_panel_cardinality_fails_visibly(n, raises):
    panel = ",".join(f"v/m{i}" for i in range(n))
    mod = _load()
    f = mod.Filter()

    def call():
        return asyncio.run(f.inlet(
            {"model": FUSION}, None,
            {"valves": mod.Filter.UserValves(FUSION_ANALYSIS_MODELS=panel)},
        ))

    if raises:
        with pytest.raises(mod.FusionConfigError):
            call()
    else:
        out = call()
        p = _fusion_plugin(out)
        if n == 0:
            assert p is None or "analysis_models" not in p
        else:
            assert len(p["analysis_models"]) == n


# --- merge-not-clobber -------------------------------------------------------

@pytest.mark.asyncio
async def test_existing_fusion_plugin_keys_preserved_and_position_kept():
    body = {
        "model": FUSION,
        "plugins": [
            {"id": "web"},
            {"id": "fusion", "enabled": False, "model": "x/keep-judge"},
            {"id": "file-parser"},
        ],
    }
    out = await _inlet(body, valves={"FUSION_PRESET": "general-high"})
    plugins = out["plugins"]
    assert [p["id"] for p in plugins] == ["web", "fusion", "file-parser"]  # position kept
    fp = plugins[1]
    assert fp["enabled"] is False          # preserved
    assert fp["model"] == "x/keep-judge"   # preserved
    assert fp["preset"] == "general-high"  # added


# --- forcing -----------------------------------------------------------------
# Forcing is a single client-side flag: the inlet sets body["tool_choice"]="required"
# directly, exactly as OpenRouter documents (fusion-router.md "Forcing fusion on
# every request"). On the openrouter/fusion alias Fusion is the only injected tool,
# so "required" forces it; with other tools present the model may pick one of those
# (documented OpenRouter behaviour — the filter does not try to defend against it).

@pytest.mark.asyncio
async def test_force_sets_tool_choice_required():
    out = await _inlet({"model": FUSION}, valves={"FUSION_FORCE_TOOL_CALL": True, "FUSION_PRESET": "general-high"})
    assert out["tool_choice"] == "required"


@pytest.mark.asyncio
async def test_force_default_off_leaves_tool_choice_unset():
    out = await _inlet({"model": FUSION}, valves={"FUSION_PRESET": "general-high"})
    assert "tool_choice" not in out


@pytest.mark.asyncio
async def test_force_sets_required_even_when_other_tools_present():
    # Documented OpenRouter behaviour: with other tools the model MAY pick one, but
    # the client still sets tool_choice="required" — we don't second-guess the docs.
    out = await _inlet({"model": FUSION, "tools": [{"type": "function", "function": {"name": "x"}}]},
                 valves={"FUSION_FORCE_TOOL_CALL": True})
    assert out["tool_choice"] == "required"


@pytest.mark.asyncio
@pytest.mark.parametrize(("body_extra", "expected"), [
    ({"function_call": {"name": "x"}}, {"function_call": {"name": "x"}}),
    ({"tool_choice": ""}, {"tool_choice": ""}),   # explicit (falsy) caller value must still block
])
async def test_force_not_applied_when_caller_set_tool_choice_or_function_call(body_extra, expected):
    out = await _inlet({"model": FUSION, **body_extra}, valves={"FUSION_FORCE_TOOL_CALL": True})
    for key, value in expected.items():
        assert out.get(key) == value, "the caller's own choice must survive byte for byte"
    assert out.get("tool_choice") != "required"


@pytest.mark.asyncio
async def test_force_not_applied_when_any_fusion_plugin_disabled():
    # A LATER duplicate {"id":"fusion","enabled":false} must still block forcing —
    # "required" with no active Fusion tool would force some OTHER tool.
    body = {"model": FUSION, "plugins": [{"id": "fusion"}, {"id": "fusion", "enabled": False}]}
    out = await _inlet(body, valves={"FUSION_FORCE_TOOL_CALL": True})
    assert "tool_choice" not in out


# --- every family form the rendered help names is one the inlet acts on --------
# The `ALLOW_ON_NON_FUSION_MODELS` description is the only Fusion surface an admin
# reads to learn which rows the filter covers, and every backticked family form in it
# has to be an id the real inlet recognises. A form spelled wrong there is a row the
# admin is told is covered and finds the filter does nothing on.

_BACKTICKED = re.compile(r"`([^`]+)`")
_FUSION_ID = re.compile(r"(?:~)?openrouter/fusion(?:-flash)?")


def _family_forms() -> list[str]:
    """The backticked model-id forms the rendered `ALLOW_ON_NON_FUSION_MODELS`
    description names, in the order it names them."""
    source = render_openrouter_fusion_filter_source(marker=MARKER)
    description = (
        source.split("ALLOW_ON_NON_FUSION_MODELS: bool = Field(", 1)[1]
        .split("description=(", 1)[1]
        .split("),", 1)[0]
    )
    return [
        token
        for token in dict.fromkeys(_BACKTICKED.findall(description))
        if token[:1] in {":", "@", "~"} or _FUSION_ID.fullmatch(token)
    ]


def _picker_id(token: str) -> str:
    """A concrete model id in the form Open WebUI's picker publishes, built from one
    backticked family form: ``@preset/…`` and ``:preset/…`` become a slug-bearing row."""
    concrete = token.replace("…", "email-copywriter").replace("...", "email-copywriter")
    if _FUSION_ID.fullmatch(concrete):
        base = concrete
    elif concrete.startswith("~"):
        base = "~openrouter/fusion"
    else:
        base = "openrouter/fusion" + concrete
    return "open_webui_openrouter_pipe." + base.replace("/", ".")
