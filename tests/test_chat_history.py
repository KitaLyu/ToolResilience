"""End-to-end chat history tests without network access."""

import json
import sys

import pytest

from cs329z_hw1 import chat
from cs329z_hw1.agent.chat_history import ChatHistory, generate_title
from cs329z_hw1.agent.compaction import ConversationContext


def test_exit_then_read_history(monkeypatch, scripted, tmp_path):
    directory = tmp_path / "chats"
    monkeypatch.setattr(sys, "argv", [
        "chat", "--out", str(directory), "--memory-dir", str(tmp_path / "memory")
    ])
    monkeypatch.setattr(chat.time, "strftime", lambda *_: "20261217-082030")

    def run(question, replies):
        lm = scripted(replies)
        aux = scripted(["邮件: 数量?/"])
        monkeypatch.setattr(chat, "LM", lambda tag: aux if tag == "chat/aux" else lm)
        inputs = iter(["/mode auto", question, "exit"])
        monkeypatch.setattr("builtins.input", lambda _: next(inputs))
        chat.main()
        assert len(aux.calls) == 1
        return lm, aux

    lm, aux = run("几封邮件？", ["两封。"])
    name = "chat-20261217-082030-邮件 数量.json"
    path = directory / name
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["title"] == "邮件 数量"
    assert record["usage"]["aux"]["calls"] == 1
    assert record["final_mode"] == "auto"
    assert json.loads(aux.calls[0][1]["content"]) == [{"user": "几封邮件？", "agent": "两封。"}]
    restored = ConversationContext.from_dict(record["context"], aux)
    assert restored.messages() == lm.calls[0] + [{"role": "assistant", "content": "两封。"}]
    lm, _ = run("上一轮聊了什么？", [
        {"tool_call": {"name": "list_chats", "args": {}}},
        {"tool_call": {"name": "read_chat", "args": {"filename": name}}},
        "邮件数量。",
    ])
    assert json.loads(lm.calls[1][-1]["content"].split("\n", 1)[1]) == [name]
    assert json.loads(lm.calls[2][-1]["content"].split("\n", 1)[1]) == record["turns"]
    assert len(list(directory.glob("*.json"))) == 2
    assert json.loads(path.read_text(encoding="utf-8")) == record


def test_old_records_and_directory_scope(tmp_path):
    history = ChatHistory(tmp_path)
    assert json.loads(history.list_chats()) == []
    old = "chat-20261216-221502.json"
    new = "chat-20261217-070246-title.json"
    for name in (old, new, "unrelated.json"):
        (tmp_path / name).write_text('{"turns": [], "context": "private"}', encoding="utf-8")
    assert json.loads(history.list_chats()) == [new, old]
    assert json.loads(history.read_chat(old)) == []
    for bad in ("unrelated.json", "../" + old, "..\\" + old, str(tmp_path / old), "chat-20261216-000000.json"):
        with pytest.raises(ValueError):
            history.read_chat(bad)
    assert all(tool.read_only for tool in history.tools())


def test_title_fallback():
    def unavailable(messages):
        raise TimeoutError

    turns = [{"user": "Hello", "agent": "Hi"}]
    assert generate_title(turns, unavailable) == "Untitled"
    assert generate_title(turns, lambda _: " /:*? ") == "Untitled"


def test_context_round_trip_preserves_request_and_tool_state(scripted):
    context = ConversationContext("System", 1000, scripted([]))
    context.append("summary", "Earlier turns")
    context.append("user", "Same question")
    context.append("user", "Same question")
    context.feedback("Tool result (lookup, ok):\n", "x" * 80, tool=True)
    context.prepare()
    context.append("assistant", "Done.")
    snapshot = json.loads(json.dumps(context.to_dict()))
    restored = ConversationContext.from_dict(snapshot, scripted([]))
    assert restored.to_dict() == snapshot
    assert restored.request is restored.history[2]
    assert restored.history[3].shown and restored.history[3].short.endswith("[omitted]")
    assert not restored.history[-1].shown
