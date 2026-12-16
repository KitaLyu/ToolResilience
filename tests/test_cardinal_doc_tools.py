"""Document retrieval at the boundary between the index and the agent."""

from unittest.mock import Mock

from cs329z_hw1 import adapters, data
from cs329z_hw1.agent import cardinal_tools
from cs329z_hw1.tokens import count_tokens
from cs329z_hw1.types import AgentConfig


DOC = {
    "doc_id": "benefits",
    "title": "Benefits",
    "text": "# Benefits\n\n## Eligibility\n\nFirst paragraph.\n\nSecond paragraph.\n\n## Notice\nApply early.",
}


def test_headings_are_searchable_but_not_prepended_to_snippets():
    index = adapters.run_build_doc_index([DOC])
    assert len(adapters.run_search_docs(index, "benefits")) == 2
    hit, = adapters.run_search_docs(index, "eligibility")
    assert (hit["start_line"], hit["end_line"]) == (5, 7)
    assert hit["snippet"] == "First paragraph.\n\nSecond paragraph."
    assert adapters.run_search_docs(index, "notice")[0]["snippet"] == "Apply early."


def test_session_builds_one_index_on_demand(monkeypatch, scripted):
    load = Mock(return_value=[DOC])
    build = Mock(wraps=cardinal_tools.build_doc_index)
    monkeypatch.setattr(data, "load_docs", load)
    monkeypatch.setattr(cardinal_tools, "build_doc_index", build)
    lm = scripted([
        'TOOL_CALL: {"name":"search_docs","args":{"query":"eligibility"}}',
        'TOOL_CALL: {"name":"read_doc","args":{"doc_id":"benefits","start_line":5}}',
        "Finished.",
    ])
    session = adapters.run_agent_session(lm, None, AgentConfig())
    load.assert_not_called()
    result = session.send("Check eligibility.")
    assert result.status == "done"
    assert "benefits lines 5-7" in lm.calls[1][-1]["content"]
    assert "Second paragraph." in lm.calls[2][-1]["content"]
    assert session.registry.execute("read_doc", {"doc_id": "missing"}).status == "tool_error"
    load.assert_called_once_with()
    build.assert_called_once_with([DOC])


def test_long_paragraph_is_searchable_and_read_back_as_one_line():
    text = "alpha " * 100 + "finalword"
    index = adapters.run_build_doc_index([{**DOC, "text": text}])
    hit = adapters.run_search_docs(index, "finalword")[0]
    assert "finalword" in hit["snippet"]
    assert count_tokens(hit["snippet"]) <= 150
    assert adapters.run_read_doc(index, "benefits")["text"] == text
