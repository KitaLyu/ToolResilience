"""A text protocol with a single marked JSON tool call per reply."""

from __future__ import annotations

import json

from cs329z_hw1.types import ParsedResponse, ToolCall


_CALL_PREFIX = "TOOL_CALL:"


def format_tool_call(text: str, call: ToolCall) -> str:
    """Write optional assistant text followed by a single tool call line."""
    payload = json.dumps({"name": call.name, "args": call.args}, ensure_ascii=False, allow_nan=False)
    call_line = f"{_CALL_PREFIX} {payload}"
    return f"{text}\n{call_line}" if text else call_line


def render_tools(schemas: list[dict]) -> str:
    """Describe the registered tools and how to request one call."""
    example = format_tool_call("", ToolCall("tool_name", {"parameter": "value"}))
    tools = json.dumps(schemas, ensure_ascii=False, indent=2)
    return f"""Available tools and their parameter schemas:
{tools}

To call a tool, write one line in this format:
{example}

Never use DSML, XML tags, native function calls, or any other tool call format.
Start the line with {_CALL_PREFIX} and put the entire JSON object on that line.
Do not wrap it in Markdown or add text to the call line. Use the exact name of
a registered tool. The args object must follow that tool's parameters schema.
Preserve the requested argument values and their types. Use an empty args
object when the tool takes no arguments. Escape newlines inside JSON strings.
You may include ordinary text on separate lines. Use at most one call per
reply. If no tool is needed, respond with ordinary text only."""


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_non_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def parse_response(text: str) -> ParsedResponse:
    """Separate assistant text from the optional call and report malformed calls."""
    plain_lines = []
    call_payloads = []
    for line in text.split("\n"):
        if line.startswith(_CALL_PREFIX):
            call_payloads.append(line[len(_CALL_PREFIX):])
        else:
            plain_lines.append(line)

    plain_text = "\n".join(plain_lines).strip()
    if not call_payloads:
        return ParsedResponse(text=plain_text)
    if len(call_payloads) > 1:
        return ParsedResponse(text=plain_text, error="Expected at most one tool call per reply.")

    try:
        payload = json.loads(
            call_payloads[0], object_pairs_hook=_unique_object, parse_constant=_reject_non_json_constant
        )
    except (ValueError, RecursionError) as exc:
        return ParsedResponse(text=plain_text, error=f"Invalid tool call JSON: {exc}")

    if not isinstance(payload, dict) or payload.keys() != {"name", "args"}:
        return ParsedResponse(text=plain_text, error="Tool call must contain exactly name and args.")

    name, args = payload["name"], payload["args"]
    if not isinstance(name, str) or not isinstance(args, dict):
        return ParsedResponse(text=plain_text, error="Tool call name must be a string and args an object.")
    return ParsedResponse(text=plain_text, tool_call=ToolCall(name=name, args=args))
