"""Windows policy tests use a recording stub, never the real shell."""

import pytest

from cs329z_hw1 import adapters
from cs329z_hw1.agent import terminal
from cs329z_hw1.cardinal import cardinal_spec
from cs329z_hw1.types import AgentConfig
from cs329z_hw1.user import ScriptedUser


@pytest.mark.parametrize("mode", ["auto", "confirm"])
@pytest.mark.parametrize("cmd", [
    "shutdown",
    'shut"down"',
    r'"C:\Windows\System32\SHUTDOWN.EXE"',
    "echo hello && Restart-Computer",
    "Stop-Computer",
    "logoff",
    "SetSuspendState",
    "diskpart.exe",
    "format Z:",
    "Clear-Disk",
    "bcdedit.exe",
])
def test_windows_policy_precedes_approval_and_execution(monkeypatch, scripted, mode, cmd):
    monkeypatch.setattr(terminal, "_WINDOWS", True)
    calls = []
    tool = cardinal_spec("run_terminal", "Recording stub", lambda cmd: calls.append(cmd))
    user = ScriptedUser(approvals=[True])
    lm = scripted([{"tool_call": {"name": "run_terminal", "args": {"cmd": cmd}}}, "Stopped."])
    config = AgentConfig(mode=mode, user=user, deny_rules=())
    session = adapters.run_agent_session(lm, [tool], config)
    result = session.send("Check policy.")
    assert result.status == "done"
    assert not calls and not user.log
    assert "Tool result (run_terminal, denied)" in lm.calls[1][-1]["content"]
    assert "Windows safety policy" in lm.calls[1][-1]["content"]


def test_windows_policy_scope(monkeypatch):
    monkeypatch.setattr(terminal, "_WINDOWS", True)
    config = AgentConfig(deny_rules=(r"^echo private$",))
    rules = terminal.compile_deny_rules(config)
    assert any(rule.matches("shutdown") for rule in rules)
    assert any(rule.matches("echo private") for rule in rules)
    for cmd in ["wc -l emails.jsonl", "python3 -c 'print(\"{}\".format(42))'", "echo 'private'", "echo PRIVATE"]:
        assert not any(rule.matches(cmd) for rule in rules)
    monkeypatch.setattr(terminal, "_WINDOWS", False)
    rules = terminal.compile_deny_rules(config)
    assert not any(rule.matches("shutdown") for rule in rules)
    assert any(rule.matches("echo private") for rule in rules)
