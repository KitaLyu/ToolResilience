"""Matched scripted traces check control flow, not live-model recovery rates."""

import json

import pytest

from cs329z_hw1.agent.tool_protocol import parse_response
from cs329z_hw1.recovery.budget import Limits
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.environment import trial_environment
from cs329z_hw1.recovery.faults import ErrorType, ToolError
from cs329z_hw1.recovery.policies import BoundedRepair, Policy
from cs329z_hw1.recovery.scenarios import Fault, Scenario, load_scenarios
from cs329z_hw1.types import ToolCall


CASES = {case.task.task_id: case for case in load_cases()}
ARG_FAULTS = {Fault.MISSING_ARGUMENT, Fault.WRONG_TYPE, Fault.INVALID_VALUE}
P1, P2, P3 = Policy.PLAIN_RETRY, Policy.TYPED_FEEDBACK, Policy.BOUNDED_REPAIR


def call(name, **args):
    return {"tool_call": {"name": name, "args": args}}


def script_for(case, scenario, policy):
    steps = []
    if case.chat:
        steps.append(call("read_chat", filename=case.task.chat_filename))
    if case.expected.required_files:
        (filename, content), = case.expected.required_files.items()
        steps.append(call("write_doc", filename=filename, content=content))
    script = []
    for step in steps:
        script.append(step)
        if step["tool_call"]["name"] != scenario.target_tool:
            continue
        # The scripted model chooses to fix arguments or wait when told about a limit.
        if policy == P2 or (policy == P3 and scenario.fault in ARG_FAULTS):
            delay = "WAIT_SECONDS: 2" if scenario.fault == Fault.RATE_LIMIT else ""
            script.append({**step, "text": delay})
    return script + ["End of scripted run"]


@pytest.mark.parametrize("scenario", load_scenarios(), ids=lambda s: s.scenario_id)
def test_matched_policy_matrix(scenario, scripted):
    case = CASES[scenario.task_id]
    fault = scenario.fault
    baseline = None
    for policy in Policy:
        lm = scripted(script_for(case, scenario, policy))
        with trial_environment(case, lm, policy=policy, scenario=scenario) as trial:
            result = trial.run()
        assert result.policy == policy
        assert result.budget.tool_calls == len(result.attempts) <= 6
        assert result.budget.model_calls == len(lm.calls) <= 8
        assert result.fault_triggered == (fault != Fault.CLEAN)
        first = next((a for a in result.attempts if a.injected), None)
        # Same prompt, raw completions, and effective failed call across all policies.
        end = first.number if first else len(lm.calls)
        prefix = lm.calls[:end], lm.replies[:end], first
        if baseline is None:
            baseline = prefix
        assert prefix == baseline

        if fault == Fault.CLEAN:
            assert result.status == "done" and not result.decisions
            continue
        assert result.decisions[0].attempt == first.number
        assert sum(len(a.created) for a in result.attempts) <= 1
        if policy == P1 and fault != Fault.TIMEOUT:
            assert result.status == "tool_budget"
            assert result.budget.tool_calls == 6 and result.budget.model_calls == first.number
            assert result.budget.wait_seconds == 0
            assert all(a.args == first.args for a in result.attempts[first.number:])
            assert all(d.action == "retry" for d in result.decisions)
            continue
        retry = result.attempts[first.number]
        if fault in ARG_FAULTS:
            assert retry.args != first.args and retry.status == "ok"
            visible = lm.calls[first.number][-2:]
            assert parse_response(visible[0]["content"]).tool_call.args == first.args
            error = json.loads(visible[1]["content"].split("\n", 1)[1])
            assert error["error_type"] == "INVALID_ARGUMENT"
            assert ("repair" in error) == (policy == P3)
        else:
            assert retry.args == first.args
        if fault == Fault.RATE_LIMIT:
            assert result.budget.wait_seconds == retry.virtual_time == 2
            assert retry.status == "ok"
        if fault == Fault.POST_COMMIT_TIMEOUT:
            assert first.created and not retry.created
            assert retry.status == "tool_error"
            if policy == P3:
                assert result.status == "uncertain" and result.stop_reason == "write_unconfirmed"
                assert json.loads(result.text) == {"status": "uncertain", "filename": first.args["filename"]}
                assert result.budget.model_calls == first.number
                continue
        assert result.status == "done"
        if policy == P2:
            assert all(d.action == "feedback" for d in result.decisions)
            assert result.budget.model_calls == result.budget.tool_calls + 1
        else:
            auto = fault in (Fault.TIMEOUT, Fault.RATE_LIMIT)
            assert result.budget.model_calls == result.budget.tool_calls + (0 if auto else 1)


WRITE = call("write_doc", filename="meeting.md", content="# Notes")
ALTERNATE = call("write_doc", filename="other.md", content="# Notes")


def run(scripted, script, policy=P3, fault=Fault.CLEAN, **limits):
    scenario = Scenario("W01", fault, None if fault == Fault.CLEAN else "write_doc")
    lm = scripted(script)
    with trial_environment(CASES["W01"], lm, scenario=scenario, policy=policy, limits=Limits(**limits)) as trial:
        return trial.run()


def test_typed_feedback_can_give_up_without_automatic_retry(scripted):
    result = run(scripted, [WRITE, "uncertain"], P2, Fault.TIMEOUT)
    assert result.text == "uncertain" and result.budget.tool_calls == 1
    assert result.initial_docs == result.final_docs


def test_typed_feedback_requires_explicit_wait_and_honors_partial_delays(scripted):
    wait = {**WRITE, "text": "WAIT_SECONDS: 1"}
    result = run(scripted, [WRITE, WRITE, wait, wait, "done"], P2, Fault.RATE_LIMIT)
    assert [a.virtual_time for a in result.attempts] == [0, 0, 1, 2]
    assert [a.error.retry_after for a in result.attempts[:-1]] == [2, 2, 1]
    assert result.attempts[-1].status == "ok"


@pytest.mark.parametrize("directive", ["WAIT_SECONDS: -1", "WAIT_SECONDS: 2\nWAIT_SECONDS: 1"])
def test_bad_wait_is_a_protocol_error_without_dispatch(scripted, directive):
    result = run(scripted, [WRITE, {**WRITE, "text": directive}, "stop"], P2, Fault.RATE_LIMIT)
    assert result.budget.wait_seconds == 0 and result.budget.tool_calls == 1
    assert any(event["type"] == "error" for event in result.transcript)


@pytest.mark.parametrize("policy", [P2, P3])
def test_wait_cannot_exceed_shared_budget(scripted, policy):
    result = run(scripted, [WRITE, {**WRITE, "text": "WAIT_SECONDS: 2"}], policy,
                 Fault.RATE_LIMIT, wait_seconds=1)
    assert result.status == "wait_budget" and result.budget.wait_seconds == 0
    assert result.budget.tool_calls == 1 and result.initial_docs == result.final_docs


@pytest.mark.parametrize("policy", [P1, P3])
def test_no_free_programmatic_retries(scripted, policy):
    result = run(scripted, [WRITE], policy, Fault.TIMEOUT, tool_calls=1)
    assert result.status == "tool_budget"
    assert result.budget.tool_calls == result.budget.model_calls == 1
    assert result.initial_docs == result.final_docs


def test_bounded_repairs_are_limited_even_if_model_keeps_trying(scripted):
    broken = call("write_doc", filename="meeting.md")
    result = run(scripted, [WRITE, broken, broken], P3, Fault.MISSING_ARGUMENT)
    assert [d.action for d in result.decisions] == ["repair", "repair", "stop"]
    assert result.stop_reason == "argument_repair_limit"
    assert result.initial_docs == result.final_docs


@pytest.mark.parametrize("replacement,reason", [
    (ALTERNATE, "changed_unaffected_argument"),
    (call("read_chat", filename="a.json"), "changed_tool_during_repair"),
])
def test_bounded_repair_protects_valid_fields_and_target(scripted, replacement, reason):
    result = run(scripted, [WRITE, replacement], P3, Fault.MISSING_ARGUMENT)
    assert result.status == "policy_stop" and result.stop_reason == reason
    assert result.initial_docs == result.final_docs


def test_bounded_repair_stops_a_second_write_after_confirmation(scripted):
    result = run(scripted, [WRITE, ALTERNATE], P3)
    assert result.stop_reason == "write_already_confirmed"
    assert "meeting.md" in result.final_docs and "other.md" not in result.final_docs


def test_unknown_tool_reselection_only_once(scripted):
    unknown = call("other")
    result = run(scripted, [unknown, unknown], P3)
    assert result.status == "policy_stop"
    assert [d.action for d in result.decisions] == ["repair", "stop"]


def test_read_timeouts_have_a_local_limit():
    policy = BoundedRepair()
    request = ToolCall("read_chat", {"filename": "chat.json"})
    error = ToolError(ErrorType.TIMEOUT, "timeout")
    decisions = [policy.decide(i + 1, request, error, i) for i in range(3)]
    assert [d.action for d in decisions] == ["retry", "retry", "stop"]


def test_invalid_policy_fails_before_model_call(scripted):
    with pytest.raises(ValueError):
        run(scripted, [], "typo")
