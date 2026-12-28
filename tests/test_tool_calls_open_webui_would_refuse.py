from __future__ import annotations

from typing import Any, Literal

import pytest

from tests.test_tool_breaker_trips import _with_tool_context
from tests.test_tool_timeouts import _open_webui_tool_wrapper


def _tool(name: str, ran: list[str], *, tool_type: str, tool_id: str, result: Any = "done") -> dict[str, Any]:
    async def run(**kwargs):
        ran.append(name)
        return result

    return {
        "type": tool_type,
        "tool_id": tool_id,
        "callable": run,
        "spec": {"name": name, "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
    }


def _text(output: dict[str, Any]) -> str:
    value = output["output"]
    return value if isinstance(value, str) else value[0]["text"]


@pytest.mark.asyncio
async def test_a_built_in_tool_given_an_argument_it_does_not_take_is_refused_instead_of_run(pipe_instance_async):
    ran: list[str] = []
    registry = {"view_file": _tool("view_file", ran, tool_type="builtin", tool_id="builtin:view_file")}

    async def one_call(executor):
        return await executor._execute_function_calls(
            [{"name": "view_file", "call_id": "c1", "arguments": '{"path": "a", "colour": "red"}'}], registry
        )

    [output] = await _with_tool_context(pipe_instance_async, one_call)
    assert ran == []
    assert _text(output) == "Error: view_file does not take colour. Its arguments are: path."


@pytest.mark.asyncio
async def test_a_machine_that_is_offline_is_not_called_again_in_the_same_reply(pipe_instance_async):
    ran: list[str] = []
    offline = ({"error": "The machine is not connected.", "code": "tether_unavailable", "retryable": False}, None)
    registry = {
        "run_command": _tool("run_command", ran, tool_type="terminal", tool_id="terminal:laptop", result=offline),
        "read_file": _tool("read_file", ran, tool_type="terminal", tool_id="terminal:laptop"),
        "lookup": _tool("lookup", ran, tool_type="function", tool_id="lookup_tools"),
    }

    async def three_rounds(executor):
        outputs = []
        for name in registry:
            outputs.extend(await executor._execute_function_calls(
                [{"name": name, "call_id": f"call-{name}", "arguments": '{"path": "a"}'}], registry
            ))
        return outputs

    outputs = await _with_tool_context(pipe_instance_async, three_rounds)
    assert ran == ["run_command", "lookup"]
    assert "The machine is not connected." in _text(outputs[1])
    assert _text(outputs[2]) == "done"


@pytest.mark.asyncio
async def test_a_value_open_webui_refuses_for_a_tool_does_not_switch_the_tool_off(pipe_instance_async):
    ran: list[str] = []

    async def forecast(span: Literal["day", "week"]) -> str:
        ran.append(span)
        return "sunny"

    forecast.__annotations__["span"] = Literal["day", "week"]
    registry = {
        "forecast": {
            "type": "function",
            "tool_id": "weather",
            "callable": await _open_webui_tool_wrapper()(forecast, {}),
            "spec": {"name": "forecast", "parameters": {"type": "object", "properties": {"span": {"type": "string"}}}},
        }
    }
    wrong_calls = pipe_instance_async.valves.BREAKER_MAX_FAILURES + 1

    async def rounds(executor):
        outputs = []
        for index, span in enumerate(["month"] * wrong_calls + ["week"]):
            outputs.extend(await executor._execute_function_calls(
                [{"name": "forecast", "call_id": f"c{index}", "arguments": f'{{"span": "{span}"}}'}], registry
            ))
        return outputs

    outputs = await _with_tool_context(pipe_instance_async, rounds)
    assert "span must be one of: day, week" in _text(outputs[0])
    assert ran == ["week"]
