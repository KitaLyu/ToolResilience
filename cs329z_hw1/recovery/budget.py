"""One logical budget shared by all model and tool calls in a trial."""

from dataclasses import dataclass, field

from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import LMCallable, Message


@dataclass(frozen=True)
class Limits:
    model_calls: int = 8
    tool_calls: int = 6
    tokens: int = 20_000
    wait_seconds: int = 10

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


class BudgetExhausted(RuntimeError):
    """Stop the trial before another action can take place."""


@dataclass
class Budget:
    limits: Limits = field(default_factory=Limits)
    model_calls: int = field(default=0, init=False)
    tool_calls: int = field(default=0, init=False)
    input_tokens: int = field(default=0, init=False)
    output_tokens: int = field(default=0, init=False)
    wait_seconds: int = field(default=0, init=False)

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def charge_tool(self) -> None:
        # Charge before validation so invalid calls and automatic retries count.
        if self.tool_calls >= self.limits.tool_calls:
            raise BudgetExhausted("tool_budget")
        self.tool_calls += 1

    def wait(self, seconds: int) -> None:
        """Advance only simulated time, never sleep or charge model latency."""
        if type(seconds) is not int or seconds < 0:
            raise ValueError("Wait time must be a non-negative integer")
        if self.wait_seconds + seconds > self.limits.wait_seconds:
            raise BudgetExhausted("wait_budget")
        self.wait_seconds += seconds

    def wrap_model(self, lm: LMCallable) -> LMCallable:
        def call(messages: list[Message]) -> str:
            if self.model_calls >= self.limits.model_calls:
                raise BudgetExhausted("max_turns")
            prompt_tokens = count_message_tokens(messages)
            if self.tokens + prompt_tokens >= self.limits.tokens:
                raise BudgetExhausted("token_budget")
            self.model_calls += 1
            self.input_tokens += prompt_tokens
            try:
                reply = lm(messages)
            except OutputTruncated as exc:
                self._charge_output(exc.text)
                raise
            self._charge_output(reply)
            return reply

        return call

    def _charge_output(self, reply: str) -> None:
        # LMCallable returns a complete string. Count even an overrun, but never
        # pass an over-budget reply to the parser or execute a call from it.
        self.output_tokens += count_tokens(reply)
        if self.tokens > self.limits.tokens:
            raise BudgetExhausted("token_budget")
