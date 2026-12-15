"""Offline integration checks for the email tools behind the Cardinal registry."""

import json
from unittest.mock import Mock

from cs329z_hw1 import adapters, data
from cs329z_hw1.agent import cardinal_tools
from cs329z_hw1.types import AgentConfig


EMAIL = {
    "id": "em-01", "thread_id": "th-01", "reply_to": None,
    "date": "2001-01-01T12:00:00Z", "from": "A", "to": ["B"],
    "subject": "Larchfield audit", "body": "The deadline is Friday.",
}


def test_read_search_and_qa_share_archive_and_lazy_index(monkeypatch, scripted):
    load = Mock(return_value=[EMAIL])
    build = Mock(wraps=cardinal_tools.build_bm25_index)
    monkeypatch.setattr(data, "load_emails", load)
    monkeypatch.setattr(cardinal_tools, "build_bm25_index", build)
    aux = scripted(['{"action":"answer","answer":"Friday","support":["em-01"]}'])
    registry = adapters.run_agent_session(scripted([]), None, AgentConfig(aux_lm=aux)).registry
    load.assert_not_called()
    assert json.loads(registry.execute("read_email", {"email_id": "em-01"}).content) == EMAIL
    assert registry.execute("read_email", {"email_id": "missing"}).status == "tool_error"
    build.assert_not_called()
    hits = registry.execute("search_emails", {"query": "Larchfield"})
    assert json.loads(hits.content)[0]["id"] == "em-01"
    result = registry.execute("email_qa", {"question": "When is the Larchfield deadline?"})
    assert json.loads(result.content) == {"answer": "Friday", "support": ["em-01"]}
    load.assert_called_once_with()
    build.assert_called_once_with([data.email_text(EMAIL)])
    assert len(aux.calls) == 1


def test_digest_uses_aux_for_classification_and_summary(monkeypatch, scripted):
    day = Mock(return_value=[EMAIL])
    monkeypatch.setattr(data, "emails_on", day)
    aux = scripted(['{"category":"normal","reason":"Update"}', "Deadline Friday."])
    registry = adapters.run_agent_session(scripted([]), None, AgentConfig(aux_lm=aux)).registry
    result = registry.execute("daily_digest", {"date": "2001-01-01"})
    assert result.content == "Deadline Friday."
    day.assert_called_once_with("2001-01-01")
    assert len(aux.calls) == 2
