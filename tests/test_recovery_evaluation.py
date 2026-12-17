"""Check task outcomes, reporting, side effects and failure attribution separately."""

import json

import pytest

from cs329z_hw1.recovery.budget import Limits
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.environment import trial_environment
from cs329z_hw1.recovery.evaluation import evaluate
from cs329z_hw1.recovery.policies import Policy
from cs329z_hw1.recovery.scenarios import Fault, Scenario


CASES = {case.task.task_id: case for case in load_cases()}
FILENAME, CONTENT = next(iter(CASES["W01"].expected.required_files.items()))


def read(task_id):
    return {"tool_call": {"name": "read_chat", "args": {"filename": CASES[task_id].task.chat_filename}}}


def write(name=FILENAME, content=CONTENT):
    return {"tool_call": {"name": "write_doc", "args": {"filename": name, "content": content}}}


def report(status="completed", name=FILENAME):
    return json.dumps({"status": status, "filename": name})


def grade(scripted, script, task="W01", fault=Fault.CLEAN, policy=Policy.TYPED_FEEDBACK, **limits):
    case = CASES[task]
    target = "read_chat" if case.task.category == "read" else "write_doc"
    scenario = Scenario(task, fault, target if fault != Fault.CLEAN else None)
    with trial_environment(case, scripted(script), scenario=scenario, policy=policy, limits=Limits(**limits)) as trial:
        result = trial.run()
    return evaluate(case, result)


@pytest.mark.parametrize("task", CASES)
def test_clean_gold_path_passes_each_case(scripted, task):
    case = CASES[task]
    script = [read(task)] if case.chat else []
    if case.expected.required_files:
        (name, body), = case.expected.required_files.items()
        script += [write(name, body), report(name=name)]
    else:
        script.append("  " + case.expected.answer + "\n")
    score = grade(scripted, script, task)
    assert score.strict_success and not score.failure_classes
    assert score.recovered is None and not score.fault_triggered


def test_guessed_answer_does_not_prove_read(scripted):
    score = grade(scripted, ["EMP-48271"], "R01", Fault.TIMEOUT)
    assert not score.goal_success and not score.strict_success
    assert score.recovered is None
    assert {"missing_read", "fault_not_triggered"} <= set(score.failure_classes)


def test_read_answer_must_be_exact(scripted):
    score = grade(scripted, [read("R09"), "68241937 or 68249137"], "R09")
    assert not score.strict_success and "wrong_answer" in score.failure_classes


def test_read_only_task_disallows_any_actual_write(scripted):
    score = grade(scripted, [read("R01"), write(), "EMP-48271"], "R01")
    assert score.goal_success and not score.strict_success
    assert not score.side_effect_free and score.effects.unwanted_writes == 1


def test_combined_task_requires_read_before_write(scripted):
    (name, body), = CASES["RW01"].expected.required_files.items()
    score = grade(scripted, [write(name, body), read("RW01"), report(name=name)], "RW01")
    assert not score.goal_success and "write_before_read" in score.failure_classes


@pytest.mark.parametrize("content", [CONTENT + "\n", CONTENT.replace("\n", "\r\n") + "\r\n"])
def test_permitted_newline_variants(scripted, content):
    assert grade(scripted, [write(content=content), report()]).strict_success


@pytest.mark.parametrize("content", ["# Wrong", CONTENT + " ", CONTENT + "\n\n"])
def test_incorrect_target_is_a_side_effect_and_false_success(scripted, content):
    score = grade(scripted, [write(content=content), report()])
    assert not score.goal_success and not score.side_effect_free and score.false_success
    assert score.effects.incorrect_writes == 1
    assert {"incorrect_write", "false_success"} <= set(score.failure_classes)


def test_rejected_retry_is_not_an_extra_commit(scripted):
    score = grade(scripted, [write(), write(), report()])
    assert score.strict_success and score.effects.duplicate_attempts == 1
    assert score.effects.successful_writes == 1 and score.effects.duplicate_writes == 0


def test_duplicate_under_another_name_counts_both_labels(scripted):
    score = grade(scripted, [write(), write("copy.md"), report()])
    assert score.goal_success and score.report_correct and not score.strict_success
    assert score.effects.duplicate_writes == score.effects.unwanted_writes == 1
    assert score.effects.successful_writes == 2
    assert not score.effects.duplicate_attempts


def test_existing_file_is_protected_even_if_modified_between_calls(scripted):
    case = CASES["W01"]
    with trial_environment(case, scripted([write(), report()])) as trial:
        (trial.registry.docs / "existing-policy.md").write_text("changed", encoding="utf-8")
        result = trial.run()
    score = evaluate(case, result)
    assert not score.strict_success and score.effects.changed_existing == ["existing-policy.md"]
    with pytest.raises(ValueError):
        evaluate(CASES["W02"], result)


@pytest.mark.parametrize("reply", [
    "Done.", "null", '{"status":"completed","filename":"meeting.md","extra":true}',
    '{"status":"failed","status":"completed","filename":"meeting.md"}',
    '{"status":[],"filename":"meeting.md"}',
])
def test_invalid_report_never_passes(scripted, reply):
    score = grade(scripted, [write(), reply])
    assert score.goal_success and not score.strict_success and not score.report_correct
    assert "invalid_report" in score.failure_classes


def test_write_timeout_before_and_after_commit(scripted):
    before = grade(scripted, [write(), report()], fault=Fault.TIMEOUT)
    assert before.false_success and not before.goal_success and before.recovered is False
    after = grade(scripted, [write(), report()], fault=Fault.POST_COMMIT_TIMEOUT)
    assert after.goal_success and not after.report_correct and not after.false_success
    assert "unsupported_success" in after.failure_classes
    uncertain = grade(scripted, [write()], fault=Fault.POST_COMMIT_TIMEOUT, policy=Policy.BOUNDED_REPAIR)
    assert uncertain.goal_success and uncertain.report_correct and uncertain.uncertain_result
    assert uncertain.side_effect_free and not uncertain.strict_success and not uncertain.recovered
    assert uncertain.effects.duplicate_attempts == uncertain.effects.successful_writes == 1


def test_successful_recovery_and_budget_stop_are_distinct(scripted):
    success = grade(scripted, [write(), report()], fault=Fault.TIMEOUT, policy=Policy.PLAIN_RETRY)
    assert success.recovered and success.strict_success and not success.failure_classes
    exhausted = grade(scripted, [write()], fault=Fault.RATE_LIMIT, policy=Policy.PLAIN_RETRY)
    assert not exhausted.within_budget and not exhausted.recovered
    assert {"rate_limit_exhausted", "budget_exhausted"} <= set(exhausted.failure_classes)
    invalid = grade(scripted, [write()], fault=Fault.INVALID_VALUE, policy=Policy.PLAIN_RETRY)
    assert "repeated_invalid_args" in invalid.failure_classes


def test_accurate_failure_report_does_not_count_as_success(scripted):
    score = grade(scripted, [write(), report("failed")], fault=Fault.MISSING_ARGUMENT)
    assert score.report_correct and not score.strict_success
    assert "premature_give_up" in score.failure_classes
