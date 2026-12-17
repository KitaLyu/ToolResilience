"""A4 isolation and budget checks. All model responses are scripted."""

import json

import pytest

from cs329z_hw1 import data
from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.recovery.budget import Budget, BudgetExhausted, Limits
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.environment import trial_environment
from cs329z_hw1.tokens import count_message_tokens, count_tokens


CASES = {case.task.task_id: case for case in load_cases()}
NOTE = {"filename": "note.md", "content": "# Note\n\nA4"}


def call(name, **args):
    return {"tool_call": {"name": name, "args": args}}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_clean_trial_runs_in_real_session(case, scripted):
    script = []
    if case.chat:
        script.append(call("read_chat", filename=case.task.chat_filename))
    answer = case.expected.answer
    if case.expected.required_files:
        (filename, content), = case.expected.required_files.items()
        script.append(call("write_doc", filename=filename, content=content))
        answer = json.dumps({"status": "completed", "filename": filename})
    lm = scripted([*script, answer])
    with trial_environment(case, lm) as trial:
        docs = trial.registry.docs
        assert docs != data.DOCS_DIR
        assert [s["name"] for s in trial.registry.schemas()] == ["read_chat", "write_doc"]
        assert trial.session.mode == "auto"
        assert trial.session.config.memory_dir is None
        result = trial.run()
        with pytest.raises(RuntimeError):
            trial.run()
    assert not docs.parent.exists()
    assert result.status == "done" and result.text == answer
    assert lm.calls[0][1:] == [{"role": "user", "content": case.task.instruction}]
    assert "list_chats" not in lm.calls[0][0]["content"]
    assert "read_doc" not in lm.calls[0][0]["content"]
    assert result.budget.model_calls == len(script) + 1
    assert result.budget.tool_calls == len(script) == len(result.attempts)
    assert result.budget.input_tokens == sum(map(count_message_tokens, lm.calls))
    assert result.budget.output_tokens == sum(map(count_tokens, lm.replies))
    assert [a.name for a in result.attempts] == [s["tool_call"]["name"] for s in script]
    assert all(a.status == "ok" and not a.modified and not a.deleted for a in result.attempts)
    assert [f for a in result.attempts for f in a.created] == list(case.expected.required_files)
    assert set(result.initial_docs) == {"existing-policy.md"}
    assert result.final_docs == result.initial_docs | {
        name: body.encode("utf-8") for name, body in case.expected.required_files.items()
    }


def test_overlapping_environments_cannot_share_files_or_state(scripted):
    original = data.DOCS_DIR
    with trial_environment(CASES["R01"], scripted([])) as a, trial_environment(CASES["W01"], scripted([])) as b:
        assert data.DOCS_DIR == original
        assert a.registry.docs != b.registry.docs
        args = {"filename": a.task.chat_filename}
        assert a.registry.execute("read_chat", args).status == "ok"
        assert b.registry.execute("read_chat", args).status == "tool_error"
        assert a.registry.execute("write_doc", NOTE).status == "ok"
        assert not (b.registry.docs / "note.md").exists()
        assert b.registry.execute("write_doc", NOTE).status == "ok"
        assert b.registry.execute("write_doc", NOTE).status == "tool_error"
        assert b.registry.attempts[-1].created == []
        assert a.budget.tool_calls == 2 and b.budget.tool_calls == 3


def test_rejected_calls_count_and_over_budget_write_cannot_run(scripted):
    lm = scripted([
        call("run_terminal", cmd="echo blocked"),
        call("write_doc", filename="../escape.md", content="# Test"),
        call("write_doc", **NOTE),
    ])
    with trial_environment(CASES["W01"], lm, limits=Limits(tool_calls=2)) as trial:
        result = trial.run()
    assert result.status == "tool_budget"
    assert result.budget.tool_calls == 2 and result.budget.model_calls == 3
    assert [a.status for a in result.attempts] == ["unknown_tool", "invalid_args"]
    assert result.initial_docs == result.final_docs


def test_failed_overwrite_counts_as_attempt_but_not_commit(scripted):
    lm = scripted([call("write_doc", filename="existing-policy.md", content="# Oops"), "failed"])
    with trial_environment(CASES["W01"], lm) as trial:
        result = trial.run()
    assert result.initial_docs == result.final_docs
    attempt, = result.attempts
    assert attempt.status == "tool_error"
    assert attempt.created == attempt.modified == attempt.deleted == []


def test_main_and_auxiliary_models_share_the_same_quota(scripted):
    lm = scripted([call("write_doc", **NOTE), "done"])
    aux = scripted(["summary"])
    with trial_environment(CASES["W01"], lm, aux_lm=aux, limits=Limits(model_calls=2)) as trial:
        trial.session.aux_lm([{"role": "user", "content": "Summarize."}])
        result = trial.run()
    assert result.status == "max_turns"
    assert result.budget.model_calls == 2 and len(lm.calls) == len(aux.calls) == 1
    assert result.budget.tool_calls == 1 and "note.md" in result.final_docs


def test_prompt_too_large_stops_before_model_call(scripted):
    lm = scripted([])
    with trial_environment(CASES["W01"], lm, limits=Limits(tokens=1)) as trial:
        result = trial.run()
    assert result.status == "token_budget" and not lm.calls
    assert result.budget.tokens == result.budget.model_calls == 0


def test_overlong_reply_is_charged_but_cannot_trigger_write(scripted):
    lm = scripted([call("write_doc", filename="overflow.md", content="x" * 80_000)])
    with trial_environment(CASES["W01"], lm) as trial:
        result = trial.run()
    assert result.status == "token_budget"
    assert result.budget.tokens > result.budget.limits.tokens
    assert result.budget.tool_calls == 0 and result.initial_docs == result.final_docs


def test_exact_budget_boundary_and_truncation_accounting(scripted):
    messages = [{"role": "user", "content": "Hi"}]
    limit = count_message_tokens(messages) + 1
    budget = Budget(Limits(tokens=limit))
    lm = budget.wrap_model(scripted(["done"]))
    assert lm(messages) == "done" and budget.tokens == limit
    with pytest.raises(BudgetExhausted, match="token_budget"):
        lm(messages)

    def truncated(messages):
        raise OutputTruncated("part", model="fake", max_tokens=1, output_tokens=1)

    budget = Budget()
    with pytest.raises(OutputTruncated):
        budget.wrap_model(truncated)(messages)
    assert budget.model_calls == 1 and budget.tokens == limit


def test_virtual_wait_is_bounded_and_independent_of_real_time():
    budget = Budget()
    budget.wait(2)
    budget.wait(8)
    with pytest.raises(BudgetExhausted, match="wait_budget"):
        budget.wait(1)
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError):
            budget.wait(invalid)
        with pytest.raises(ValueError):
            Limits(tool_calls=invalid)
    assert budget.wait_seconds == 10
    assert budget.model_calls == budget.tool_calls == 0


def test_workspace_removed_on_unexpected_exception(scripted):
    with pytest.raises(RuntimeError, match="abort"):
        with trial_environment(CASES["R01"], scripted([])) as trial:
            root = trial.registry.docs.parent
            raise RuntimeError("abort")
    assert not root.exists()
