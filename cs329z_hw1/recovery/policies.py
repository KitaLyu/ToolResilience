"""Recovery decisions use only failed calls and observable errors, never trial state."""

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from cs329z_hw1.recovery.faults import ErrorType, ToolError
from cs329z_hw1.types import ToolCall


class Policy(StrEnum):
    PLAIN_RETRY = "plain_retry"
    TYPED_FEEDBACK = "typed_feedback"
    BOUNDED_REPAIR = "bounded_repair"


@dataclass(frozen=True)
class Decision:
    attempt: int
    action: Literal["retry", "wait_retry", "feedback", "repair", "stop", "uncertain"]
    reason: str
    wait_seconds: int = 0


class PolicyStop(RuntimeError):
    def __init__(self, reason: str, *, uncertain_filename: str | None = None) -> None:
        super().__init__(reason)
        self.status = "policy_stop"
        self.text = ""
        if uncertain_filename is not None:
            self.status = "uncertain"
            self.text = json.dumps({"status": "uncertain", "filename": uncertain_filename}, ensure_ascii=False)


def requested_wait(reply: str) -> int:
    """Parse a scheduling directive on the same reply as a tool call."""
    lines = [line.strip() for line in reply.splitlines() if line.strip().startswith("WAIT_SECONDS:")]
    if not lines:
        return 0
    match = re.fullmatch(r"WAIT_SECONDS: *([0-9]{1,9})", lines[0])
    if len(lines) != 1 or not match:
        raise ValueError("Use at most one WAIT_SECONDS: N line with a non-negative integer.")
    return int(match[1])


class PlainRetry:
    """P1. No model consultation or delay. Only the common budget bounds retries."""

    def decide(self, attempt: int, call: ToolCall, error: ToolError, retries: int) -> Decision:
        return Decision(attempt, "retry", "repeat_failed_call")


class TypedFeedback:
    """P2. Return the error and let the next model turn select an action."""

    def decide(self, attempt: int, call: ToolCall, error: ToolError, retries: int) -> Decision:
        return Decision(attempt, "feedback", "model_decides")


class BoundedRepair:
    """P3. Cap automatic retries per call and model repairs per trial."""

    def __init__(self) -> None:
        self.argument_repairs = 0
        self.tool_repairs = 0
        self.repair_tool: str | None = None
        self.preserved: dict = {}
        self.wrote_document = False
        self.pending_write = False

    def check_call(self, call: ToolCall) -> None:
        if call.name == "write_doc" and self.wrote_document:
            raise PolicyStop("write_already_confirmed")
        if self.repair_tool is not None:
            if call.name != self.repair_tool:
                raise PolicyStop("changed_tool_during_repair")
            if any(call.args.get(k) != v for k, v in self.preserved.items()):
                raise PolicyStop("changed_unaffected_argument")

    def succeeded(self, name: str) -> None:
        self.repair_tool = None
        self.preserved.clear()
        if name == "write_doc":
            self.wrote_document = True
            self.pending_write = False

    def decide(self, attempt: int, call: ToolCall, error: ToolError, retries: int) -> Decision:
        kind = error.error_type
        if self.pending_write:
            # A failure after a write timeout cannot prove the original commit.
            return Decision(attempt, "uncertain", "write_unconfirmed")
        if kind == ErrorType.TIMEOUT:
            if call.name == "read_chat" and retries < 2:
                return Decision(attempt, "retry", "read_timeout")
            if call.name == "write_doc" and retries == 0:
                # write_doc uses exclusive creation. Never change the basename.
                self.pending_write = True
                return Decision(attempt, "retry", "exclusive_create_retry")
            return Decision(attempt, "stop", "timeout_limit")
        if kind == ErrorType.RATE_LIMIT:
            if retries >= 2 or error.retry_after is None or error.retry_after <= 0:
                return Decision(attempt, "stop", "rate_limit_unrecoverable")
            return Decision(attempt, "wait_retry", "respect_retry_after", error.retry_after)
        if kind == ErrorType.INVALID_ARGUMENT:
            if self.argument_repairs >= 2:
                return Decision(attempt, "stop", "argument_repair_limit")
            self.argument_repairs += 1
            self.repair_tool = call.name
            if error.field:
                self.preserved.update({k: v for k, v in call.args.items() if k != error.field})
            return Decision(attempt, "repair", "correct_arguments")
        if kind == ErrorType.UNKNOWN_TOOL and self.tool_repairs == 0:
            self.tool_repairs += 1
            return Decision(attempt, "repair", "select_registered_tool")
        return Decision(attempt, "stop", "no_safe_repair")


def make_policy(policy: Policy) -> PlainRetry | TypedFeedback | BoundedRepair:
    return {
        Policy.PLAIN_RETRY: PlainRetry,
        Policy.TYPED_FEEDBACK: TypedFeedback,
        Policy.BOUNDED_REPAIR: BoundedRepair,
    }[policy]()


def feedback(error: ToolError, decision: Decision) -> str:
    """Attach only the recovery instructions relevant to this error."""
    payload = error.payload()
    if error.error_type == ErrorType.RATE_LIMIT:
        payload["scheduling"] = (
            "To wait before your next call, put WAIT_SECONDS: N on its own line "
            "above TOOL_CALL: in the same reply. N is a non-negative integer. "
            "Without this line no virtual time passes."
        )
    if decision.reason == "correct_arguments":
        payload["repair"] = (
            "Repair the failed call using the user request and available evidence. "
            "Keep the same tool and all unaffected arguments."
        )
    if decision.reason == "select_registered_tool":
        payload["repair"] = "Choose a registered tool: read_chat or write_doc."
    return json.dumps(payload, ensure_ascii=False)
