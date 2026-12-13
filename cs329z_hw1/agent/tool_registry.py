"""Register tools, validate their arguments, and execute valid calls."""

from __future__ import annotations

from copy import deepcopy

from jsonschema import Draft202012Validator

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]) -> None:
        self._tools = tuple(tools)
        self._by_name = {
            tool.name: (tool, Draft202012Validator(tool.parameters))
            for tool in self._tools
        }

    def schemas(self) -> list[dict]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": deepcopy(tool.parameters),
            }
            for tool in self._tools
        ]

    def validate(self, name: str, args: dict) -> ToolResult | None:
        entry = self._by_name.get(name) if isinstance(name, str) else None
        if entry is None:
            return ToolResult("unknown_tool", f"Unknown tool: {name!r}")
        if not isinstance(args, dict) or any(not isinstance(key, str) for key in args):
            return ToolResult(
                "invalid_args", f"Arguments for {name!r} must be an object with string keys."
            )

        _, validator = entry
        try:
            error = next(validator.iter_errors(args), None)
        except Exception as exc:
            return ToolResult("invalid_args", f"Could not validate arguments for {name!r}: {exc}")
        if error is not None:
            return ToolResult(
                "invalid_args", f"Invalid arguments for {name!r} at {error.json_path}: {error.message}"
            )
        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        rejection = self.validate(name, args)
        if rejection is not None:
            return rejection

        tool, _ = self._by_name[name]
        try:
            content = str(tool.fn(**args))
        except Exception as exc:
            return ToolResult("tool_error", f"Tool {name!r} failed: {exc}")
        return ToolResult("ok", content)
