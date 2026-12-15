"""Assemble the Cardinal tools and keep email indexes local to a session."""

from __future__ import annotations

import json
from functools import cached_property

from cs329z_hw1 import data
from cs329z_hw1.cardinal import cardinal_spec
from cs329z_hw1.pipelines.bm25 import BM25Index, build_bm25_index, search_bm25
from cs329z_hw1.pipelines.daily_digest import generate_daily_digest
from cs329z_hw1.pipelines.email_qa import answer_email_question
from cs329z_hw1.types import AgentConfig, Email, LMCallable, ToolSpec


class EmailTools:
    def __init__(self, aux_lm: LMCallable) -> None:
        self.aux_lm = aux_lm

    @cached_property
    def emails(self) -> list[Email]:
        return data.load_emails()

    @cached_property
    def by_id(self) -> dict[str, Email]:
        return {email["id"]: email for email in self.emails}

    @cached_property
    def index(self) -> BM25Index:
        return build_bm25_index([data.email_text(email) for email in self.emails])

    def _search(self, query: str, k: int) -> list[Email]:
        hits = search_bm25(self.index, query, k)
        return [self.emails[i] for i, _ in hits]

    def search_emails(self, query: str, k: int = 5) -> str:
        matches = [
            {key: email[key] for key in ("id", "date", "from", "subject")}
            for email in self._search(query, k)
        ]
        return json.dumps(matches, ensure_ascii=False)

    def read_email(self, email_id: str) -> str:
        if email_id not in self.by_id:
            raise ValueError(f"No email found with ID {email_id!r}.")
        return json.dumps(self.by_id[email_id], ensure_ascii=False)

    def email_qa(self, question: str) -> str:
        result = answer_email_question(question, self._search, self.aux_lm)
        return json.dumps(result, ensure_ascii=False)

    def daily_digest(self, date: str) -> str:
        return generate_daily_digest(data.emails_on(date), self.aux_lm)


def _pending_tool(name: str, description: str) -> ToolSpec:
    def unavailable(**kwargs) -> str:
        raise NotImplementedError(f"{name} is unavailable in this session.")

    return cardinal_spec(name, f"{description} Currently unavailable.", unavailable)


def session_tools(
    tools: list[ToolSpec] | None, config: AgentConfig, aux_lm: LMCallable
) -> list[ToolSpec]:
    """Use the default set only for None. Preserve an explicit list, including []."""
    if tools is None:
        mail = EmailTools(aux_lm)
        selected = [
            cardinal_spec(
                "search_emails",
                "Find emails by keywords. Returns IDs, dates, senders and subjects.",
                mail.search_emails,
            ),
            cardinal_spec("read_email", "Read a full email by its ID.", mail.read_email),
            cardinal_spec(
                "email_qa", "Answer a question using the archive and cite supporting email IDs.", mail.email_qa
            ),
            cardinal_spec("daily_digest", "Summarize emails for one UTC date (YYYY-MM-DD).", mail.daily_digest),
            _pending_tool("search_docs", "Search company documents."),
            _pending_tool("read_doc", "Read a company document."),
            _pending_tool("run_terminal", "Run a terminal command."),
        ]
    else:
        selected = tools.copy()

    names = {tool.name for tool in selected}
    if tools is None or config.memory_dir is not None:
        if "remember" not in names:
            selected.append(_pending_tool("remember", "Save a fact."))
        if "recall" not in names:
            selected.append(_pending_tool("recall", "Search saved facts."))
    if (tools is None or config.user is not None) and "ask_user" not in names:
        if config.user is None:
            selected.append(_pending_tool("ask_user", "Ask the user a question."))
        else:
            selected.append(cardinal_spec("ask_user", "Ask the user for missing information.", config.user.ask))
    return selected
