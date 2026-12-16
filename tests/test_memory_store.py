"""Local checks for the memory policy beyond the course contract."""

import json

from cs329z_hw1 import adapters
from cs329z_hw1.agent.memory import MemoryStore
from cs329z_hw1.types import AgentConfig


def test_startup_loads_facts_without_recall(scripted, tmp_path):
    store = MemoryStore(tmp_path)
    store.remember("I work in Boulder.")
    store.remember("请用中文回答。")
    lm = scripted(["好的。"])
    session = adapters.run_agent_session(lm, [], AgentConfig(memory_dir=tmp_path))
    session.send("你好")
    assert len(lm.calls) == 1
    assert lm.calls[0][-1]["content"] == "你好"
    for fact in store.load():
        assert any(fact in message["content"] for message in lm.calls[0])
    assert [event["type"] for event in session.transcript] == ["user", "assistant"]


def test_repeated_write_is_idempotent_across_sessions(tmp_path):
    directory = tmp_path / "new"
    MemoryStore(directory).remember("  我喜欢绿茶。  ")
    MemoryStore(directory).remember("我喜欢绿茶。")
    assert json.loads((directory / "memory.json").read_text(encoding="utf-8")) == ["我喜欢绿茶。"]
    assert MemoryStore(directory).recall("绿茶") == "我喜欢绿茶。"


def test_recall_ranks_by_distinct_keywords(tmp_path):
    store = MemoryStore(tmp_path)
    store.remember("My team is in Boulder.")
    store.remember("I lead the Firmware team.")
    store.remember("I prefer ISO dates.")
    assert store.recall("TEAM firmware").splitlines() == [
        "I lead the Firmware team.",
        "My team is in Boulder.",
    ]
