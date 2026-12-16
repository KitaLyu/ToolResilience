"""Checks specific to the two-stage context policy."""

from unittest.mock import Mock

from cs329z_hw1.agent.compaction import ConversationContext
from cs329z_hw1.tokens import count_message_tokens


def test_oldest_result_is_shortened_before_using_aux():
    aux = Mock()
    ctx = ConversationContext("system", 500, aux)
    request = "Tool result (echo, ok): this is a real user question"
    ctx.append("user", request)
    ctx.append("assistant", "call one")
    filename = "terminal-stdout-example.txt"
    ctx.feedback("result: ", filename + "x " * 590, tool=True)
    first = ctx.prepare()
    ctx.append("assistant", "call two")
    latest = ctx.feedback("result: ", "y" * 1200, tool=True)
    second = ctx.prepare()
    assert count_message_tokens(second) <= 500
    assert second[1]["content"] == request
    assert filename in second[3]["content"] and "[omitted]" in second[3]["content"]
    assert first[3]["content"].endswith("x " * 590)
    assert latest == "y" * 1200 and second[-1]["content"].endswith(latest)
    aux.assert_not_called()


def test_one_summary_preserves_two_completed_requests_and_current_request():
    aux = Mock(return_value="Keep the original constraints. " * 100)
    ctx = ConversationContext("system", 1000, aux)
    ctx.append("user", "Original constraints")
    ctx.append("assistant", "a" * 3400)
    ctx.append("user", "second")
    ctx.append("assistant", "b" * 400)
    ctx.append("user", "third")
    ctx.append("assistant", "c" * 400)
    ctx.append("user", "current")
    recent = ctx.messages()[-5:]
    messages = ctx.prepare()
    assert messages[-5:] == recent
    assert "Keep the original constraints." in messages[1]["content"]
    assert count_message_tokens(messages) <= 1000
    assert ctx.prepare() == messages
    aux.assert_called_once()
    assert "Original constraints" in aux.call_args.args[0][-1]["content"]
