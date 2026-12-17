"""Capture the exact messages after compaction and the model's raw response."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import LMCallable, Message


@dataclass(frozen=True)
class ModelCall:
    number: int
    role: str
    model: str
    messages: list[Message]
    reply: str
    truncated: bool
    input_tokens: int
    output_tokens: int
    provider_input_tokens: int | None
    provider_output_tokens: int | None
    cached: bool
    cost_usd: float | None
    seconds: float


def trace_model(lm: LMCallable, role: str, calls: list[ModelCall]) -> LMCallable:
    """Use per-call deltas even when main and auxiliary roles share one LM."""
    usage = getattr(lm, "usage", None)

    def call(messages: list[Message]) -> str:
        sent = deepcopy(messages)
        before = usage() if callable(usage) else {}
        start = perf_counter()
        try:
            reply = lm(messages)
        except OutputTruncated as exc:
            record(sent, exc.text, True, before, perf_counter() - start)
            raise
        record(sent, reply, False, before, perf_counter() - start)
        return reply

    def record(sent: list[Message], reply: str, truncated: bool, before: dict, seconds: float) -> None:
        after = usage() if callable(usage) else {}

        def delta(key: str):
            return after[key] - before[key] if key in before and key in after else None

        calls.append(ModelCall(
            number=len(calls) + 1, role=role, model=after.get("model", getattr(lm, "model", "unknown")),
            messages=sent, reply=reply, truncated=truncated,
            input_tokens=count_message_tokens(sent), output_tokens=count_tokens(reply),
            provider_input_tokens=delta("input_tokens"), provider_output_tokens=delta("output_tokens"),
            cached=bool(delta("cached_calls")), cost_usd=delta("cost_usd"), seconds=seconds,
        ))

    return call
