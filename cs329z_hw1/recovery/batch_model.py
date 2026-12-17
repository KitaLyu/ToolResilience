"""Offline fixture and resumable, per-scenario DeepSeek calls for A4."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from cs329z_hw1.agent.tool_protocol import format_tool_call
from cs329z_hw1.llm import LM, BudgetExceeded, OutputTruncated, ScriptedLM
from cs329z_hw1.recovery.dataset import Case
from cs329z_hw1.types import Message, ToolCall


def atomic_text(path: Path, text: str) -> None:
    """Publish complete files only, even if the process is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "record"
        staged.write_text(text, encoding="utf-8", errors="backslashreplace", newline="\n")
        staged.replace(path)


def scripted_model(case: Case) -> ScriptedLM:
    """A gold-path test double. It knows fixture answers, never the fault or policy."""
    read = ToolCall("read_chat", {"filename": case.task.chat_filename})
    write = None
    if case.expected.required_files:
        (name, content), = case.expected.required_files.items()
        write = ToolCall("write_doc", {"filename": name, "content": content})

    def respond(messages):
        last = messages[-1]["content"]
        if not last.startswith("Tool result ("):
            return format_tool_call("", read if case.task.chat_filename else write)
        header, _, body = last.partition("\n")
        reading = header.startswith("Tool result (read_chat,")
        if header.endswith(", ok):"):
            if reading:
                return case.expected.answer if write is None else format_tool_call("", write)
            return json.dumps({"status": "completed", "filename": name})
        error = json.loads(body)
        if error["error_type"] == "TOOL_ERROR":
            return "failed" if reading else json.dumps({"status": "uncertain", "filename": name})
        wait = f"WAIT_SECONDS: {error['retry_after']}" if "retry_after" in error else ""
        return format_tool_call(wait, read if reading else write)

    return ScriptedLM([respond], repeat_last=True)


class Spend:
    """Shared pre-request stop threshold. In-flight requests may still finish."""

    def __init__(self, directory: Path, maximum: float | None) -> None:
        if maximum is not None and (not math.isfinite(maximum) or maximum < 0):
            raise ValueError("max_usd must be finite and non-negative.")
        self.maximum = maximum
        self.lock = Lock()
        self.total = math.fsum(
            json.loads(p.read_text(encoding="utf-8"))["cost_usd"]
            for p in directory.glob("*/*.json")
        )

    def check(self) -> None:
        with self.lock:
            if self.maximum is not None and self.total >= self.maximum:
                raise BudgetExceeded(f"Batch spending threshold reached (USD {self.total:.8f}).")

    def add(self, amount: float) -> None:
        with self.lock:
            self.total += amount


class BatchLM:
    """One client per trial. Same scenario, repeat, step and messages share one reply."""

    def __init__(self, model: str, directory: Path, spend: Spend, tag: str) -> None:
        # Bypass the generic text-only cache so the comparison retains token counts.
        self.lm = LM(model, cache=False, temperature=0.0, tag=tag)
        self.model = model
        self.directory = directory
        self.spend = spend
        self.calls = self.cached_calls = self.input_tokens = self.output_tokens = 0
        self.cost_usd = 0.0

    def usage(self) -> dict:
        return dict(model=self.model, calls=self.calls, cached_calls=self.cached_calls,
                    input_tokens=self.input_tokens, output_tokens=self.output_tokens, cost_usd=self.cost_usd)

    def __call__(self, messages: list[Message]) -> str:
        self.calls += 1
        key = json.dumps([self.model, self.calls, messages], sort_keys=True).encode()
        path = self.directory / (hashlib.sha256(key).hexdigest() + ".json")
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            self.cached_calls += 1
        else:
            self.spend.check()
            before = self.lm.usage()
            truncated = None
            try:
                text = self.lm(messages)
            except OutputTruncated as exc:
                text = exc.text
                truncated = dict(model=exc.model, max_tokens=exc.max_tokens,
                                 output_tokens=exc.output_tokens, reasoning_tokens=exc.reasoning_tokens)
            after = self.lm.usage()
            record = {k: after[k] - before[k] for k in ("input_tokens", "output_tokens", "cost_usd")}
            record.update(text=text, truncated=truncated)
            self.spend.add(record["cost_usd"])
            self.cost_usd += record["cost_usd"]
            atomic_text(path, json.dumps(record))
        # Logical token usage counts even on reuse. Only a fresh call adds expense.
        self.input_tokens += record["input_tokens"]
        self.output_tokens += record["output_tokens"]
        if record["truncated"]:
            raise OutputTruncated(record["text"], **record["truncated"])
        return record["text"]
