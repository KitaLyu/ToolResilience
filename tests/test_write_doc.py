"""Exercise document writes only in an isolated corpus."""

import json

import pytest

from cs329z_hw1 import adapters, data
from cs329z_hw1.types import AgentConfig
from cs329z_hw1.user import ScriptedUser


@pytest.fixture
def docs(tmp_path, monkeypatch):
    directory = tmp_path / "docs"
    directory.mkdir()
    (directory / "old.md").write_text("# Old\n\nPrevious note.", encoding="utf-8")
    monkeypatch.setattr(data, "DOCS_DIR", directory)
    return directory


NOTE = {"filename": "会议记录.md", "content": "# 会议记录\n\nProject Cobalt approved.\n"}


def test_write_refreshes_existing_index_and_never_overwrites(docs, scripted):
    config = AgentConfig(enable_write_doc=True)
    session = adapters.run_agent_session(scripted([]), None, config)
    execute = session.registry.execute
    assert execute("read_doc", {"doc_id": "old"}).status == "ok"
    result = execute("write_doc", NOTE)
    assert result.status == "ok"
    receipt = json.loads(result.content)
    assert receipt["doc_id"] == "会议记录"
    assert (docs / NOTE["filename"]).read_bytes() == NOTE["content"].encode("utf-8")
    assert "Cobalt" in execute("read_doc", {"doc_id": receipt["doc_id"]}).content
    assert "会议记录" in execute("search_docs", {"query": "Cobalt"}).content
    duplicate = execute("write_doc", {**NOTE, "content": "Changed"})
    assert duplicate.status == "tool_error"
    assert (docs / NOTE["filename"]).read_text(encoding="utf-8") == NOTE["content"]


@pytest.mark.parametrize("args", [
    {"filename": "../escape.md"}, {"filename": r"..\escape.md"},
    {"filename": r"C:\escape.md"}, {"filename": "file:stream.md"},
    {"filename": "NUL.md"}, {"filename": "com1.notes.md"}, {"filename": ".md"},
    {"filename": "test.txt"}, {"content": " \t\n"}, {"content": 1},
])
def test_invalid_arguments_before_approval(docs, scripted, args):
    lm = scripted([{"tool_call": {"name": "write_doc", "args": {**NOTE, **args}}}, "Stopped."])
    user = ScriptedUser()
    config = AgentConfig(enable_write_doc=True, mode="confirm", user=user)
    result = adapters.run_agent_session(lm, None, config).send("Save.")
    assert result.transcript[-2]["status"] == "invalid_args"
    assert not user.log
    assert list(docs.iterdir()) == [docs / "old.md"]


@pytest.mark.parametrize("mode,approve,status", [
    ("confirm", False, "denied"), ("confirm", True, "ok"), ("auto", False, "ok"),
])
def test_write_approval(docs, scripted, mode, approve, status):
    user = ScriptedUser(approvals=[approve])
    lm = scripted([{"tool_call": {"name": "write_doc", "args": NOTE}}, "Done."])
    config = AgentConfig(enable_write_doc=True, user=user, mode=mode)
    result = adapters.run_agent_session(lm, None, config).send("Save.")
    assert result.transcript[-2]["status"] == status
    assert (docs / NOTE["filename"]).exists() == (status == "ok")
    assert len(user.log) == (1 if mode == "confirm" else 0)


def test_default_evaluation_has_no_write_access(scripted):
    session = adapters.run_agent_session(scripted([]), None, AgentConfig())
    assert "write_doc" not in {spec["name"] for spec in session.registry.schemas()}
