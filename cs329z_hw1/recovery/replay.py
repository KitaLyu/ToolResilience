"""Save one self-contained A4 trial or inspect and rescore it without tools or models."""

import argparse
import base64
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from cs329z_hw1.recovery.budget import Budget, Limits
from cs329z_hw1.recovery.dataset import Case, Expected, Task
from cs329z_hw1.recovery.environment import Attempt, TrialResult
from cs329z_hw1.recovery.evaluation import Score, evaluate
from cs329z_hw1.recovery.faults import ErrorType, ToolError
from cs329z_hw1.recovery.policies import Decision, Policy
from cs329z_hw1.recovery.scenarios import Scenario
from cs329z_hw1.recovery.trace import ModelCall


@dataclass(frozen=True)
class Replay:
    case: Case
    result: TrialResult
    score: Score


def _digest(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _encode_file(data: bytes) -> str | dict:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return {"base64": base64.b64encode(data).decode("ascii")}


def save_replay(path: Path, case: Case, result: TrialResult) -> Score:
    """Write a new record only. Keep the evidence outside both tool directories."""
    score = evaluate(case, result)
    trial = asdict(result)
    for key in ("initial_docs", "final_docs"):
        trial[key] = {name: _encode_file(data) for name, data in trial[key].items()}
    record = {"version": 1, "case": asdict(case), "trial": trial, "score": asdict(score)}
    record["sha256"] = _digest(record)
    encoded = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", errors="backslashreplace", newline="\n") as file:
        file.write(encoded + "\n")
    return score


def _restore_trial(raw: dict) -> TrialResult:
    values = raw["budget"]
    budget = Budget(Limits(**values["limits"]))
    for key in ("model_calls", "tool_calls", "input_tokens", "output_tokens", "wait_seconds"):
        setattr(budget, key, values[key])
    raw["budget"] = budget
    raw["scenario"] = Scenario(**raw["scenario"])
    if raw["policy"] is not None:
        raw["policy"] = Policy(raw["policy"])
    for attempt in raw["attempts"]:
        error = attempt["error"]
        if error is not None:
            error["error_type"] = ErrorType(error["error_type"])
            attempt["error"] = ToolError(**error)
    raw["attempts"] = [Attempt(**a) for a in raw["attempts"]]
    raw["decisions"] = [Decision(**d) for d in raw["decisions"]]
    raw["model_calls"] = [ModelCall(**c) for c in raw["model_calls"]]
    for key in ("initial_docs", "final_docs"):
        raw[key] = {
            name: data.encode() if isinstance(data, str) else base64.b64decode(data["base64"], validate=True)
            for name, data in raw[key].items()
        }
    return TrialResult(**raw)


def load_replay(path: Path) -> Replay:
    """Read captured data only. Never materialize logged paths or re-execute writes."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("version") != 1:
        raise ValueError("Unsupported replay version.")
    checksum = record.pop("sha256", None)
    if checksum != _digest(record):
        raise ValueError("Replay checksum mismatch.")
    raw = record["case"]
    case = Case(Task(**raw["task"]), Expected(**raw["expected"]), raw["chat"])
    result = _restore_trial(record["trial"])
    if (len(result.model_calls) != result.budget.model_calls
            or len(result.attempts) != result.budget.tool_calls
            or sum(c.input_tokens for c in result.model_calls) != result.budget.input_tokens
            or sum(c.output_tokens for c in result.model_calls) != result.budget.output_tokens):
        raise ValueError("Budget and captured trace disagree.")
    score = evaluate(case, result)
    if asdict(score) != record["score"]:
        raise ValueError("Recomputed score differs from saved score.")
    return Replay(case, result, score)


def render_replay(replay: Replay, *, verbose: bool = False) -> str:
    result, score = replay.result, replay.score
    lines = [f"{result.scenario.scenario_id}  policy={result.policy or 'observe'}"]
    decisions = {d.attempt: d for d in result.decisions}

    def show_attempts(model_call: int) -> None:
        for a in result.attempts:
            if a.model_call != model_call:
                continue
            outcome = a.error.error_type if a.error else a.status
            lines.append(f"  tool #{a.number} {a.name} -> {outcome}  t={a.virtual_time}s"
                         f"  injected={a.injected}  created={a.created} modified={a.modified} deleted={a.deleted}")
            if verbose:
                lines.append(f"    original={a.original_args!r} effective={a.args!r} result={a.content!r}")
            if d := decisions.get(a.number):
                lines.append(f"    decision={d.action} reason={d.reason} wait={d.wait_seconds}s")

    show_attempts(0)
    for c in result.model_calls:
        lines.append(f"model #{c.number} {c.role} {c.model}  tokens={c.input_tokens}+{c.output_tokens}"
                     f"  cached={c.cached}  truncated={c.truncated}")
        if verbose:
            lines.append(json.dumps(c.messages, ensure_ascii=False, indent=2))
            lines.append(f"  reply={c.reply!r}")
        show_attempts(c.number)
    lines.append(f"status={result.status} reason={result.stop_reason} reply={result.text!r}")
    lines.append(f"goal={score.goal_success} safe={score.side_effect_free} report={score.report_correct}"
                 f" strict_success={score.strict_success} recovered={score.recovered}")
    lines.append(f"failure_classes={score.failure_classes}")
    return "\n".join(lines)


def _demo(path: Path) -> None:
    """Generate a single offline example in a new isolated environment."""
    from cs329z_hw1.agent.tool_protocol import format_tool_call
    from cs329z_hw1.llm import ScriptedLM
    from cs329z_hw1.recovery.dataset import load_cases
    from cs329z_hw1.recovery.environment import trial_environment
    from cs329z_hw1.recovery.scenarios import Fault
    from cs329z_hw1.types import ToolCall

    case = next(c for c in load_cases() if c.task.task_id == "W01")
    (filename, content), = case.expected.required_files.items()
    write = ToolCall("write_doc", {"filename": filename, "content": content})
    lm = ScriptedLM([format_tool_call("", write)])
    scenario = Scenario("W01", Fault.POST_COMMIT_TIMEOUT, "write_doc")
    with trial_environment(case, lm, scenario=scenario, policy=Policy.BOUNDED_REPAIR) as trial:
        result = trial.run()
    save_replay(path, case, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--demo", action="store_true", help="Create a new scripted F6 log first")
    parser.add_argument("--verbose", action="store_true", help="Show raw messages and tool data")
    args = parser.parse_args()
    # Windows pipes can use GBK even when the log is UTF-8. Escape only the
    # unrepresentable characters on stdout, leaving the saved evidence intact.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        if args.demo:
            _demo(args.path)
        print(render_replay(load_replay(args.path), verbose=args.verbose))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
