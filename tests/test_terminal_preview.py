"""Check that a later turn can recover omitted lines from a terminal preview."""

import re

from cs329z_hw1.adapters import run_agent_session
from cs329z_hw1.agent.tool_protocol import format_tool_call
from cs329z_hw1.types import AgentConfig, ToolCall


def test_followup_reads_saved_output_including_blank_lines(tmp_path):
    def model(messages):
        last = messages[-1]["content"]
        if last == "Print the rows.":
            cmd = """python3 -c "for i in range(1000): print('row', i); print()" """
            return format_tool_call("", ToolCall("run_terminal", {"cmd": cmd}))
        if last == "Read line 1001.":
            previous = messages[-3]["content"]
            assert "2000 captured lines" in previous
            assert "row 500" not in previous
            filename = re.search(r"terminal-stdout-[\w-]+\.txt", previous).group()
            return format_tool_call("", ToolCall("run_terminal", {"cmd": f"sed -n '1001p' {filename}"}))
        return "Done."

    session = run_agent_session(model, None, AgentConfig(workspace=tmp_path))
    session.send("Print the rows.")
    result = session.send("Read line 1001.")
    observations = [e for e in result.transcript if e["type"] == "tool_result"]
    assert len(observations) == 2
    assert observations[1]["status"] == "ok"
    assert "row 500\n" in observations[1]["content"]
