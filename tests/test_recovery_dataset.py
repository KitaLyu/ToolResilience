"""Check the A4 fixtures against the actual tool interfaces, without a model."""

import json
from dataclasses import asdict

import pytest

from cs329z_hw1 import data
from cs329z_hw1.agent.cardinal_tools import DocumentTools
from cs329z_hw1.agent.chat_history import ChatHistory
from cs329z_hw1.agent.tool_registry import ToolRegistry
from cs329z_hw1.recovery.dataset import export_cases, load_cases


def test_dataset_is_complete_and_repeatable():
    cases = load_cases()
    assert cases == load_cases()
    assert [c.task.task_id for c in cases] == [
        f"{prefix}{i:02d}" for prefix in ("R", "W", "RW") for i in range(1, 11)
    ]
    assert len({c.task.chat_filename for c in cases if c.chat}) == 20


def test_export_is_separate_reproducible_and_never_overwrites(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    cases = load_cases()
    export_cases(first, cases)
    export_cases(second, load_cases())
    with pytest.raises(FileExistsError):
        export_cases(first, [])
    files = [path.relative_to(first) for path in first.rglob("*") if path.is_file()]
    assert len(files) == 22
    assert all((first / name).read_bytes() == (second / name).read_bytes() for name in files)
    tasks = json.loads((first / "tasks.json").read_text(encoding="utf-8"))
    answers = json.loads((first / "expected.json").read_text(encoding="utf-8"))
    assert tasks == [asdict(c.task) for c in cases]
    assert answers == {c.task.task_id: asdict(c.expected) for c in cases}
    history = ChatHistory(first / "chats")
    for case in cases:
        if case.chat:
            assert json.loads(history.read_chat(case.task.chat_filename)) == case.chat["turns"]


@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c.task.task_id)
def test_case_matches_tool_contracts(case, tmp_path, monkeypatch):
    task, expected = case.task, case.expected
    docs = tmp_path / "docs"
    docs.mkdir()
    monkeypatch.setattr(data, "DOCS_DIR", docs)
    history = ChatHistory(tmp_path / "chats")
    read = next(spec for spec in history.tools() if spec.name == "read_chat")
    registry = ToolRegistry([read, DocumentTools().write_spec()])
    if task.category != "write":
        assert history.save(case.chat).name == task.chat_filename
        assert task.chat_filename in task.instruction
        result = registry.execute("read_chat", {"filename": task.chat_filename})
        assert result.status == "ok"
        turns = json.loads(result.content)
        assert turns == case.chat["turns"]
        evidence = "\n".join(turn["user"] for turn in turns)
    else:
        assert task.chat_filename is None and case.chat is None

    if task.category == "read":
        assert expected.answer in evidence
        assert expected.answer not in task.instruction
        assert expected.required_files == {}
        return

    assert expected.answer is None
    assert len(expected.required_files) == 1
    (filename, content), = expected.required_files.items()
    assert filename in task.instruction
    assert content.startswith("# ")
    if task.category == "write":
        assert task.instruction.endswith(content)
    else:
        assert task.instruction.index("read_chat") < task.instruction.index("write_doc")
        for line in content.splitlines()[2:]:
            field, value = line.split(": ", 1)
            assert f"{field}: <{field}>" in task.instruction
            assert value in evidence and value not in task.instruction
    result = registry.execute("write_doc", {"filename": filename, "content": content})
    assert result.status == "ok"
    assert (docs / filename).read_bytes() == content.encode("utf-8")


@pytest.mark.parametrize("task_id,old,new", [
    ("R09", "68241937", "68249137"),
    ("R10", "2027-01-08", "2027-01-15"),
    ("RW09", "EMP-30918", "EMP-31908"),
    ("RW10", "08:00-16:00", "10:00-18:00"),
    ("RW10", "South Wing", "North Wing"),
])
def test_corrections_use_latest_value(task_id, old, new):
    case = next(c for c in load_cases() if c.task.task_id == task_id)
    assert old in case.chat["turns"][0]["user"]
    assert new in case.chat["turns"][-1]["user"]
    gold = case.expected.answer or next(iter(case.expected.required_files.values()))
    assert old not in gold and new in gold
