"""Replay frozen trial evidence without executing a model, tool, or workspace."""

import io
import json
import sys

import pytest

from cs329z_hw1.agent.cardinal_tools import DocumentTools
from cs329z_hw1.agent.tool_protocol import parse_response
from cs329z_hw1.llm import OutputTruncated, ScriptedLM
from cs329z_hw1.recovery.budget import Limits
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.environment import trial_environment
from cs329z_hw1.recovery.policies import Policy
from cs329z_hw1.recovery.replay import load_replay, main, render_replay, save_replay
from cs329z_hw1.recovery.scenarios import Fault, Scenario


CASE = next(c for c in load_cases() if c.task.task_id == "W07")
NAME, CONTENT = next(iter(CASE.expected.required_files.items()))
WRITE = {"tool_call": {"name": "write_doc", "args": {"filename": NAME, "content": CONTENT}}}
DONE = json.dumps({"status": "completed", "filename": NAME})


@pytest.mark.parametrize("fault", list(Fault))
def test_replay_round_trip_all_faults(fault, scripted, tmp_path, monkeypatch):
    script = [WRITE]
    if fault in (Fault.MISSING_ARGUMENT, Fault.WRONG_TYPE, Fault.INVALID_VALUE):
        script.append(WRITE)
    lm = scripted([*script, DONE])
    scenario = Scenario("W07", fault, None if fault == Fault.CLEAN else "write_doc")
    with trial_environment(CASE, lm, scenario=scenario, policy=Policy.BOUNDED_REPAIR) as trial:
        docs = trial.registry.docs
        result = trial.run()
    assert not docs.exists()
    path = tmp_path / "traces" / "trial.json"
    score = save_replay(path, CASE, result)
    with pytest.raises(FileExistsError):
        save_replay(path, CASE, result)

    def forbidden(*args, **kwargs):
        pytest.fail("Replay attempted external execution")

    monkeypatch.setattr(DocumentTools, "write_doc", forbidden)
    monkeypatch.setattr(ScriptedLM, "__call__", forbidden)
    monkeypatch.setattr("cs329z_hw1.recovery.dataset.load_cases", forbidden)
    replay = load_replay(path)
    assert replay.case == CASE and replay.result == result and replay.score == score
    assert [c.messages for c in replay.result.model_calls] == lm.calls
    assert [c.reply for c in replay.result.model_calls] == lm.replies
    assert replay.result.final_docs[NAME] == CONTENT.encode()
    assert not docs.exists()
    assert "TOOL_CALL:" in render_replay(replay, verbose=True)
    if fault == Fault.POST_COMMIT_TIMEOUT:
        assert [a.model_call for a in result.attempts] == [1, 1]
        assert "decision=uncertain" in render_replay(replay)
    if fault == Fault.MISSING_ARGUMENT:
        first, repair = result.model_calls[:2]
        assert "content" in parse_response(first.reply).tool_call.args
        assert "content" not in parse_response(repair.messages[-2]["content"]).tool_call.args


def test_checksum_and_version_are_checked(tmp_path, scripted):
    path = tmp_path / "trial.json"
    with trial_environment(CASE, scripted([WRITE, DONE])) as trial:
        save_replay(path, CASE, trial.run())
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj["trial"]["final_docs"][NAME] = "changed"
    path.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_replay(path)
    obj["version"] = 7
    path.write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        load_replay(path)


def test_verbose_cli_survives_windows_gbk_pipe(tmp_path, scripted, monkeypatch):
    path = tmp_path / "trial.json"
    with trial_environment(CASE, scripted(["🙂"])) as trial:
        save_replay(path, CASE, trial.run())
    original = path.read_bytes()
    pipe = io.TextIOWrapper(io.BytesIO(), encoding="gbk")
    monkeypatch.setattr(sys, "stdout", pipe)
    monkeypatch.setattr(sys, "argv", ["replay", str(path), "--verbose"])
    main()
    pipe.flush()
    output = pipe.buffer.getvalue().decode("gbk")
    assert "failure_classes=" in output and r"\U0001f642" in output
    assert path.read_bytes() == original


def test_record_keeps_output_even_when_budget_prevents_dispatch(scripted, tmp_path):
    path = tmp_path / "overrun.json"
    with trial_environment(CASE, scripted(["x" * 9000]), limits=Limits(tokens=2000)) as trial:
        result = trial.run()
    save_replay(path, CASE, result)
    replay = load_replay(path)
    assert replay.result.status == "token_budget" and not replay.score.within_budget
    assert replay.result.model_calls[0].output_tokens == 2250
    assert not replay.result.attempts


def test_truncated_output_is_preserved(scripted, tmp_path):
    def truncated(_):
        raise OutputTruncated("cut", model="fake", max_tokens=1, output_tokens=1)

    path = tmp_path / "cut.json"
    with trial_environment(CASE, scripted([truncated, WRITE, DONE])) as trial:
        save_replay(path, CASE, trial.run())
    replay = load_replay(path)
    first = replay.result.model_calls[0]
    assert first.reply == "cut" and first.truncated
    assert replay.result.attempts[0].model_call == 2
    assert replay.score.strict_success


def test_main_aux_usage_deltas_and_cache_hits(tmp_path):
    class FakeLM:
        def __init__(self):
            self.calls = 0

        def usage(self):
            return {"model": "fake", "cached_calls": max(0, self.calls - 1),
                    "input_tokens": 100 * min(self.calls, 1), "output_tokens": 10 * min(self.calls, 1),
                    "cost_usd": 0.25 * min(self.calls, 1)}

        def __call__(self, messages):
            self.calls += 1
            return "summary" if self.calls == 1 else DONE

    path = tmp_path / "usage.json"
    with trial_environment(CASE, FakeLM()) as trial:
        trial.session.aux_lm([{"role": "user", "content": "Summarize."}])
        save_replay(path, CASE, trial.run())
    aux, main = load_replay(path).result.model_calls
    assert aux.role == "aux" and main.role == "main"
    assert aux.cost_usd == 0.25 and aux.provider_input_tokens == 100 and aux.provider_output_tokens == 10
    assert main.cost_usd == 0 and main.cached and not aux.cached
