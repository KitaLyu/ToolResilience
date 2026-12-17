"""Deterministic per-trial tool failures. No policy decisions or real sleeps."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum

from cs329z_hw1.recovery.scenarios import Fault, Scenario
from cs329z_hw1.types import ToolResult


class ErrorType(StrEnum):
    TIMEOUT = "TIMEOUT"
    RATE_LIMIT = "RATE_LIMIT"
    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    TOOL_ERROR = "TOOL_ERROR"
    DENIED = "DENIED"


@dataclass(frozen=True)
class ToolError:
    """Only information observable by the caller. Never expose the commit phase."""

    error_type: ErrorType
    message: str
    field: str | None = None
    reason: str | None = None
    retry_after: int | None = None

    def payload(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def as_result(self) -> ToolResult:
        status = "invalid_args" if self.error_type == ErrorType.INVALID_ARGUMENT else "tool_error"
        return ToolResult(status, json.dumps(self.payload(), ensure_ascii=False))


@dataclass(frozen=True)
class Outcome:
    args: dict
    result: ToolResult
    error: ToolError | None
    injected: bool


def _normal(args: dict, result: ToolResult) -> Outcome:
    # Keep native feedback intact, especially for clean trials.
    types = {
        "invalid_args": ErrorType.INVALID_ARGUMENT,
        "unknown_tool": ErrorType.UNKNOWN_TOOL,
        "tool_error": ErrorType.TOOL_ERROR,
        "denied": ErrorType.DENIED,
    }
    error = None if result.status == "ok" else ToolError(types[result.status], result.content)
    return Outcome(args, result, error, False)


def _injected(args: dict, error: ToolError) -> Outcome:
    return Outcome(args, error.as_result(), error, True)


_TIMEOUT = ToolError(ErrorType.TIMEOUT, "The tool request timed out.")
_COOLDOWN_SECONDS = 2


def _corrupt(fault: Fault, name: str, args: dict) -> tuple[dict, str, str]:
    changed = args.copy()
    if fault == Fault.MISSING_ARGUMENT:
        field = "content" if name == "write_doc" else "filename"
        del changed[field]
        return changed, field, "MISSING_REQUIRED_FIELD"
    if fault == Fault.WRONG_TYPE:
        changed["filename"] = [args["filename"]]
        return changed, "filename", "TYPE_MISMATCH"
    if fault == Fault.INVALID_VALUE:
        changed["filename"] = args["filename"][:-3] + ".txt" if name == "write_doc" else ""
        return changed, "filename", "INVALID_VALUE"
    raise ValueError(f"Not an argument fault: {fault}")


class FaultInjector:
    """Arm one fault for the first schema-valid target call in this trial."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.triggered = False
        self._retry_at = 0

    def apply(
        self, name: str, args: dict, now: int, *,
        validate: Callable[[str, dict], ToolResult | None],
        execute: Callable[[str, dict], ToolResult],
    ) -> Outcome:
        if name != self.scenario.target_tool or (self.triggered and now >= self._retry_at):
            return _normal(args, execute(name, args))

        # An invalid model-generated call consumes budget but cannot consume the fault.
        rejection = validate(name, args)
        if rejection is not None:
            return _normal(args, rejection)

        fault = self.scenario.fault
        if fault == Fault.RATE_LIMIT:
            if not self.triggered:
                self._retry_at = now + _COOLDOWN_SECONDS
            self.triggered = True
            return _injected(args, ToolError(
                ErrorType.RATE_LIMIT, "Rate limit exceeded.", retry_after=self._retry_at - now,
            ))

        if fault == Fault.POST_COMMIT_TIMEOUT:
            receipt = execute(name, args)
            if receipt.status != "ok":
                # A rejected overwrite did not commit. Keep F6 armed.
                return _normal(args, receipt)
            self.triggered = True
            return _injected(args, _TIMEOUT)
        if fault == Fault.TIMEOUT:
            self.triggered = True
            return _injected(args, _TIMEOUT)

        changed, field, reason = _corrupt(fault, name, args)
        rejection = validate(name, changed)
        if rejection is None or rejection.status != "invalid_args":
            raise RuntimeError(f"{fault} did not produce the required schema violation.")
        self.triggered = True
        return _injected(changed, ToolError(
            ErrorType.INVALID_ARGUMENT, rejection.content, field=field, reason=reason,
        ))
