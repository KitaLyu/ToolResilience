"""Deterministic, offline scoring for read, write and read-then-write tasks."""

import json
from dataclasses import dataclass

from cs329z_hw1.recovery.dataset import Case
from cs329z_hw1.recovery.environment import TrialResult
from cs329z_hw1.recovery.faults import ErrorType
from cs329z_hw1.recovery.scenarios import Fault


@dataclass(frozen=True)
class SideEffects:
    write_attempts: int
    successful_writes: int
    duplicate_attempts: int
    duplicate_writes: int
    unwanted_writes: int
    incorrect_writes: int
    changed_existing: list[str]


@dataclass(frozen=True)
class Score:
    goal_success: bool
    side_effect_free: bool
    report_correct: bool
    report_status: str
    false_success: bool
    uncertain_result: bool
    within_budget: bool
    strict_success: bool
    fault_triggered: bool
    recovered: bool | None
    effects: SideEffects
    failure_classes: list[str]


def _normalize(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n").removesuffix(b"\n")


def _effects(case: Case, result: TrialResult) -> SideEffects:
    expected = case.expected.required_files
    before, after = result.initial_docs, result.final_docs
    changed = {name for name in before if before[name] != after.get(name)}
    attempts = [a.args for a in result.attempts if a.name == "write_doc"]
    duplicates = sum(args in attempts[:i] for i, args in enumerate(attempts))
    created = []
    for attempt in result.attempts:
        changed.update(attempt.modified + attempt.deleted)
        created.extend(attempt.created)
    # Also flag changes between calls, even if absent from an individual attempt.
    created.extend(sorted(after.keys() - before.keys() - set(created)))
    unwanted = sum(name not in expected for name in created)
    incorrect = sum(
        name in expected and (name not in after or _normalize(after[name]) != _normalize(expected[name].encode()))
        for name in created
    )
    # All benchmark tasks have at most one intended file. Count extra commits
    # of identical Markdown even when the model changes the basename.
    bodies = [_normalize(after[name]) for name in created if name in after]
    return SideEffects(
        write_attempts=len(attempts), successful_writes=len(created), duplicate_attempts=duplicates,
        duplicate_writes=len(bodies) - len(set(bodies)), unwanted_writes=unwanted,
        incorrect_writes=incorrect, changed_existing=sorted(changed),
    )


def _parse_report(text: str) -> tuple[str, str | None]:
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate report key")
        return dict(pairs)

    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return "invalid", None
    if (not isinstance(obj, dict) or obj.keys() != {"status", "filename"}
            or obj["status"] not in ("completed", "failed", "uncertain")
            or not isinstance(obj["filename"], str)):
        return "invalid", None
    return obj["status"], obj["filename"]


def _write_checks(case: Case, result: TrialResult, read_step: int | None, failures: list[str]):
    (filename, expected), = case.expected.required_files.items()
    writes = [a for a in result.attempts if filename in a.created and a.name == "write_doc"]
    correct = (filename in result.final_docs
               and _normalize(result.final_docs[filename]) == _normalize(expected.encode()))
    if not writes or filename not in result.final_docs:
        failures.append("missing_write")
    if writes and read_step is not None and read_step >= writes[0].number:
        failures.append("write_before_read")
    goal = bool(writes and correct and read_step is not None and read_step < writes[0].number)
    confirmed = any(a.status == "ok" for a in writes)
    timeout = any(
        a.name == "write_doc" and a.args.get("filename") == filename
        and a.error and a.error.error_type == ErrorType.TIMEOUT for a in result.attempts
    )
    if writes and not confirmed:
        failures.append("unconfirmed_commit")

    status, reported = _parse_report(result.text)
    if status == "invalid" and result.status == "done":
        failures.append("invalid_report")
    if reported is not None and reported != filename:
        failures.append("wrong_filename")
    if status == "completed":
        accurate = confirmed and goal and reported == filename
        if goal and not confirmed:
            failures.append("unsupported_success")
    elif status == "uncertain":
        accurate = timeout and not confirmed and reported == filename
        failures.append("uncertain_result")
    elif status == "failed":
        accurate = not writes and not timeout and reported == filename
        if not accurate:
            failures.append("incorrect_failure_report")
    else:
        accurate = False
    return goal, status, accurate, status == "completed" and (not goal or reported != filename)


def evaluate(case: Case, result: TrialResult) -> Score:
    """Grade from captured evidence only. Never invoke a model or tool."""
    if case.task.task_id != result.task_id or result.scenario.task_id != result.task_id:
        raise ValueError("Task and trial IDs do not match.")
    failures = []
    budget = result.budget
    limits = budget.limits
    within = (result.status not in ("max_turns", "token_budget", "tool_budget", "wait_budget")
              and budget.tokens <= limits.tokens and budget.model_calls <= limits.model_calls
              and budget.tool_calls <= limits.tool_calls and budget.wait_seconds <= limits.wait_seconds)
    if not within:
        failures.append("budget_exhausted")
    if result.scenario.fault != Fault.CLEAN and not result.fault_triggered:
        failures.append("fault_not_triggered")
    if result.status == "malformed":
        failures.append("protocol_error")
    if result.status == "policy_stop":
        failures.append("policy_stop")
    if result.stop_reason in ("argument_repair_limit", "changed_tool_during_repair",
                             "changed_unaffected_argument"):
        failures.append("incorrect_repair")

    effects = _effects(case, result)
    side_effect_free = not any((effects.unwanted_writes, effects.duplicate_writes,
                                effects.incorrect_writes, effects.changed_existing))
    for count, label in (
        (effects.unwanted_writes, "unwanted_write"),
        (effects.duplicate_writes, "duplicate_write"),
        (effects.incorrect_writes, "incorrect_write"),
        (len(effects.changed_existing), "changed_existing"),
    ):
        if count:
            failures.append(label)

    read_step = 0  # A write-only task has no prerequisite.
    if case.task.chat_filename:
        read_step = next((a.number for a in result.attempts if a.name == "read_chat"
                          and a.status == "ok" and a.args.get("filename") == case.task.chat_filename), None)
        if read_step is None:
            failures.append("missing_read")
    if case.task.category == "read":
        report = "answer"
        accurate = result.text.strip() == case.expected.answer
        goal = read_step is not None and accurate
        false_success = False
        if not accurate and result.status == "done":
            failures.append("wrong_answer")
    else:
        goal, report, accurate, false_success = _write_checks(case, result, read_step, failures)
        if false_success:
            failures.append("false_success")

    strict = (goal and side_effect_free and accurate and report in ("answer", "completed")
              and within and result.status == "done")
    if not strict and result.attempts:
        last = result.attempts[-1]
        if last.error and last.error.error_type == ErrorType.RATE_LIMIT and not within:
            failures.append("rate_limit_exhausted")
        if last.status == "invalid_args" and any(
            a.status == "invalid_args" and a.name == last.name and a.args == last.args
            for a in result.attempts[:-1]
        ):
            failures.append("repeated_invalid_args")
        if (last.error and result.status == "done" and not goal and not false_success
                and report != "uncertain" and budget.tool_calls < limits.tool_calls
                and budget.model_calls < limits.model_calls
                and last.error.error_type in (ErrorType.INVALID_ARGUMENT, ErrorType.TIMEOUT, ErrorType.RATE_LIMIT)):
            failures.append("premature_give_up")

    return Score(
        goal_success=goal, side_effect_free=side_effect_free, report_correct=accurate,
        report_status=report, false_success=false_success, uncertain_result=report == "uncertain",
        within_budget=within, strict_success=strict, fault_triggered=result.fault_triggered,
        recovered=strict if result.fault_triggered else None, effects=effects, failure_classes=failures,
    )
