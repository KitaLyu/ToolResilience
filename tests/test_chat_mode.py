"""Exercise local chat commands without contacting a model provider."""

import json
import sys

from cs329z_hw1 import chat
from cs329z_hw1.tokens import count_message_tokens
from cs329z_hw1.types import AgentConfig


def test_help_and_context_are_local(monkeypatch, tmp_path, scripted, capsys):
    lm = scripted(["Hello!"])
    monkeypatch.setattr(lm, "usage", lambda: {}, raising=False)
    aux = scripted(["Greeting"])
    monkeypatch.setattr(chat, "LM", lambda tag: aux if tag == "chat/aux" else lm)
    monkeypatch.setattr(sys, "argv", ["chat", "--out", str(tmp_path), "--memory-dir", str(tmp_path)])
    inputs = iter(["/help", "/context", "Hi", "/CONTEXT", "/context", "quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    chat.main()

    output = capsys.readouterr().out
    for command in ("/help", "/context", "/mode confirm", "/mode auto", "exit", "quit"):
        assert command in output
    assert len(lm.calls) == 1
    before = count_message_tokens(lm.calls[0][:-1])
    after = count_message_tokens(lm.calls[0] + [{"role": "assistant", "content": "Hello!"}])
    limit = AgentConfig().context_budget
    assert [line for line in output.splitlines() if line.startswith("Context (estimated)")] == [
        f"Context (estimated): {used:,} / {limit:,} tokens ({used / limit:.1%})"
        for used in (before, after, after)
    ]
    record = json.loads(next(tmp_path.glob("chat-*.json")).read_text(encoding="utf-8"))
    assert [event["content"] for event in record["transcript"]] == ["Hi", "Hello!"]


def test_mode_commands_preserve_session_and_skip_model(monkeypatch, tmp_path, scripted, capsys):
    lm = scripted(["First reply", "Second reply", "Third reply"])
    monkeypatch.setattr(lm, "usage", lambda: {}, raising=False)
    aux = scripted(["Mode switching"])
    monkeypatch.setattr(chat, "LM", lambda tag: aux if tag == "chat/aux" else lm)
    monkeypatch.setattr(sys, "argv", [
        "chat", "--out", str(tmp_path), "--memory-dir", str(tmp_path / "memory")
    ])
    inputs = iter([
        "/mode", "First", "/mode auto", "/mode invalid", "/mode confirm extra",
        "/mode", "Second", "/mode confirm", "Third", "exit",
    ])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    chat.main()

    output = capsys.readouterr().out
    assert "Current mode: confirm" in output and "Current mode: auto" in output
    assert output.count("Usage: /mode") == 2
    assert len(lm.calls) == 3
    assert any(m["content"] == "First reply" for m in lm.calls[-1])
    assert all("/mode" not in m["content"] for call in lm.calls for m in call)
    record = json.loads(next(tmp_path.glob("chat-*.json")).read_text(encoding="utf-8"))
    assert [turn["mode"] for turn in record["turns"]] == ["confirm", "auto", "confirm"]
    assert [e["content"] for e in record["transcript"] if e["type"] == "user"] == [
        "First", "Second", "Third"
    ]
