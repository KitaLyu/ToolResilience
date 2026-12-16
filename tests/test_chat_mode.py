"""Exercise local chat commands without contacting a model provider."""

import json
import sys

from cs329z_hw1 import chat


def test_mode_commands_preserve_session_and_skip_model(monkeypatch, tmp_path, scripted, capsys):
    lm = scripted(["First reply", "Second reply", "Third reply"])
    monkeypatch.setattr(lm, "usage", lambda: {}, raising=False)
    monkeypatch.setattr(chat, "LM", lambda tag: lm)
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
