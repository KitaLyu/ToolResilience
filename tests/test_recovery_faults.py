"""Exercise all A4 fault locations with a scripted model and the actual tools."""

import json
from collections import Counter

import pytest

from cs329z_hw1.agent.tool_protocol import parse_response
from cs329z_hw1.recovery.budget import Limits
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.environment import trial_environment
from cs329z_hw1.recovery.faults import ErrorType
from cs329z_hw1.recovery.scenarios import Fault, Scenario, load_scenarios, scenarios_for


CASES = {c.task.task_id: c for c in load_cases()}
SCENARIOS = load_scenarios()
WRITE = {"filename": "meeting.md", "content": "# Test note"}


def call(name, **args):
    return {"tool_call": {"name": name, "args": args}}


def test_matrix_has_one_control_and_all_applicable_faults():
    assert len({s.scenario_id for s in SCENARIOS}) == len(SCENARIOS) == 250
    assert Counter(s.fault.value for s in SCENARIOS) == {
        "F0": 30, "F1": 40, "F2": 40, "F3": 40, "F4": 40, "F5": 40, "F6": 20,
    }
    for case in CASES.values():
        rows = scenarios_for(case.task)
        assert len(rows) == {"read": 6, "write": 7, "read_write": 12}[case.task.category]
        assert rows[0] == Scenario(case.task.task_id)
        assert all(s.target_tool != "write_doc" for s in rows if case.task.category == "read")
        assert all(s.target_tool != "read_chat" for s in rows if case.task.category == "write")


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.scenario_id)
def test_fault_matrix_through_agent_session(scenario, scripted):
    case = CASES[scenario.task_id]
    script = []
    if case.chat:
        script.append(call("read_chat", filename=case.task.chat_filename))
    if case.expected.required_files and scenario.target_tool != "read_chat":
        (filename, content), = case.expected.required_files.items()
        script.append(call("write_doc", filename=filename, content=content))
    lm = scripted([*script, "Stop after observing the tool result."])
    with trial_environment(case, lm, scenario=scenario) as trial:
        result = trial.run()
    assert result.scenario == scenario
    assert result.status == "done"
    assert result.budget.tool_calls == len(result.attempts) == len(script)
    assert result.budget.model_calls == len(script) + 1
    assert all(a.status == "ok" and not a.injected for a in result.attempts[:-1])
    attempt = result.attempts[-1]
    fault = scenario.fault
    if fault == Fault.CLEAN:
        assert not result.fault_triggered and not attempt.injected
        assert attempt.status == "ok" and attempt.error is None
        return

    assert result.fault_triggered and attempt.injected
    assert attempt.name == scenario.target_tool
    assert attempt.original_args == script[-1]["tool_call"]["args"]
    assert not attempt.deleted and not attempt.modified
    if fault == Fault.POST_COMMIT_TIMEOUT:
        assert attempt.created == list(case.expected.required_files)
        assert result.final_docs[filename] == content.encode("utf-8")
    else:
        assert not attempt.created and result.final_docs == result.initial_docs

    # Compare the actual next input to the raw assistant response retained for replay.
    previous, feedback = lm.calls[-1][-2:]
    assert previous["role"] == "assistant" and feedback["role"] == "user"
    assert parse_response(previous["content"]).tool_call.args == attempt.args
    assert parse_response(result.transcript[-4]["content"]).tool_call.args == attempt.original_args
    payload = json.loads(feedback["content"].split("\n", 1)[1])
    assert payload["error_type"] == attempt.error.error_type
    assert "injected" not in payload and "committed" not in payload
    if fault in (Fault.TIMEOUT, Fault.POST_COMMIT_TIMEOUT):
        assert attempt.status == "tool_error" and attempt.error.error_type == ErrorType.TIMEOUT
    elif fault == Fault.RATE_LIMIT:
        assert attempt.status == "tool_error" and attempt.error.error_type == ErrorType.RATE_LIMIT
        assert payload["retry_after"] == 2
    else:
        assert attempt.status == "invalid_args" and attempt.error.error_type == ErrorType.INVALID_ARGUMENT
        assert "Invalid arguments" in payload["message"]
        expected = attempt.original_args.copy()
        field = "filename"
        if fault == Fault.MISSING_ARGUMENT:
            if attempt.name == "write_doc":
                field = "content"
            del expected[field]
            assert payload["reason"] == "MISSING_REQUIRED_FIELD"
        elif fault == Fault.WRONG_TYPE:
            expected[field] = [expected[field]]
            assert payload["reason"] == "TYPE_MISMATCH"
        else:
            expected[field] = filename.replace(".md", ".txt") if attempt.name == "write_doc" else ""
            assert payload["reason"] == "INVALID_VALUE"
        assert payload["field"] == field and attempt.args == expected


def test_timeouts_are_indistinguishable_to_agent_but_not_to_auditor(scripted):
    observed = []
    for fault in (Fault.TIMEOUT, Fault.POST_COMMIT_TIMEOUT):
        scenario = Scenario("W01", fault, "write_doc")
        write = call("write_doc", **WRITE)
        lm = scripted([write, write, "finished"])
        with trial_environment(CASES["W01"], lm, scenario=scenario) as trial:
            result = trial.run()
        observed.append(lm.calls[1])
        first, retry = result.attempts
        assert first.injected and not retry.injected
        assert retry.status == ("ok" if fault == Fault.TIMEOUT else "tool_error")
        assert sum(len(a.created) for a in result.attempts) == 1
        assert result.final_docs["meeting.md"] == b"# Test note"
    assert observed[0] == observed[1]


def test_rate_limit_uses_time_since_first_valid_target_and_does_not_restart(scripted):
    case = CASES["RW01"]
    scenario = Scenario("RW01", Fault.RATE_LIMIT, "write_doc")
    with trial_environment(case, scripted([]), scenario=scenario) as trial:
        execute = trial.registry.execute
        trial.budget.wait(3)
        assert execute("write_doc", {}).status == "invalid_args"
        assert not trial.registry.injector.triggered
        assert json.loads(execute("write_doc", WRITE).content)["retry_after"] == 2
        assert execute("read_chat", {"filename": case.task.chat_filename}).status == "ok"
        trial.budget.wait(1)
        assert json.loads(execute("write_doc", WRITE).content)["retry_after"] == 1
        assert json.loads(execute("write_doc", WRITE).content)["retry_after"] == 1
        trial.budget.wait(1)
        assert execute("write_doc", WRITE).status == "ok"
        assert [a.virtual_time for a in trial.registry.attempts] == [3, 3, 3, 4, 4, 5]
        assert trial.budget.tool_calls == 6


@pytest.mark.parametrize("fault", [Fault.MISSING_ARGUMENT, Fault.WRONG_TYPE, Fault.INVALID_VALUE])
def test_replaying_failed_args_stays_invalid_until_repaired(fault, scripted):
    scenario = Scenario("W01", fault, "write_doc")
    with trial_environment(CASES["W01"], scripted([]), scenario=scenario) as trial:
        registry = trial.registry
        args = WRITE.copy()
        assert registry.execute("write_doc", args).status == "invalid_args"
        failed = registry.attempts[0].args
        assert failed != args and args == WRITE
        assert registry.execute("write_doc", failed).status == "invalid_args"
        assert registry.execute("write_doc", args).status == "ok"
        assert [a.injected for a in registry.attempts] == [True, False, False]
        assert [a.created for a in registry.attempts] == [[], [], ["meeting.md"]]


def test_rejected_overwrite_cannot_trigger_post_commit_timeout(scripted):
    scenario = Scenario("W01", Fault.POST_COMMIT_TIMEOUT, "write_doc")
    with trial_environment(CASES["W01"], scripted([]), scenario=scenario) as trial:
        registry = trial.registry
        registry.execute("write_doc", {**WRITE, "filename": "existing-policy.md"})
        assert not registry.injector.triggered
        assert registry.attempts[0].error.error_type == ErrorType.TOOL_ERROR
        registry.execute("write_doc", WRITE)
        assert registry.injector.triggered
        assert registry.attempts[1].created == ["meeting.md"]


def test_unreached_or_over_budget_call_is_not_an_injected_failure(scripted):
    scenario = Scenario("W01", Fault.TIMEOUT, "write_doc")
    for script in (["I give up"], [call("write_doc", **WRITE)]):
        with trial_environment(CASES["W01"], scripted(script), scenario=scenario,
                               limits=Limits(tool_calls=0)) as trial:
            result = trial.run()
        assert not result.fault_triggered and not result.attempts
        assert result.initial_docs == result.final_docs


def test_incompatible_scenarios_rejected_before_execution(scripted):
    with pytest.raises(ValueError):
        Scenario("R01", Fault.POST_COMMIT_TIMEOUT, "read_chat")
    with pytest.raises(ValueError):
        Scenario("R01", Fault.CLEAN, "read_chat")
    for scenario in (Scenario("R01", Fault.TIMEOUT, "write_doc"), Scenario("R02")):
        with pytest.raises(ValueError, match="incompatible"):
            with trial_environment(CASES["R01"], scripted([]), scenario=scenario):
                pytest.fail("Should never start")
