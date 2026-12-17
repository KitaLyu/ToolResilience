"""Assemble the Cardinal tools and keep retrieval indexes local to a session."""

from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path

from cs329z_hw1 import data
from cs329z_hw1.agent.chat_history import ChatHistory
from cs329z_hw1.agent.memory import MemoryStore
from cs329z_hw1.agent.terminal import terminal_spec
from cs329z_hw1.cardinal import cardinal_spec
from cs329z_hw1.pipelines.bm25 import BM25Index, build_bm25_index, search_bm25
from cs329z_hw1.pipelines.daily_digest import generate_daily_digest
from cs329z_hw1.pipelines.doc_search import DocIndex, build_doc_index, read_doc, search_docs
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


# A single Windows-safe basename, including the .md suffix. Exclude device names.
_DOC_FILENAME = (
    r"^(?!(?:[Cc][Oo][Nn]|[Pp][Rr][Nn]|[Aa][Uu][Xx]|[Nn][Uu][Ll]|"
    r"(?:[Cc][Oo][Mm]|[Ll][Pp][Tt])[0-9¹²³]) *(?:\.|$))"
    r'[^. <>:"/\\|?*\x00-\x1f](?:[^<>:"/\\|?*\x00-\x1f]*[^. <>:"/\\|?*\x00-\x1f])?\.md$'
)


class DocumentTools:
    def __init__(self, *, write_dir: Path | None = None) -> None:
        self.write_dir = data.DOCS_DIR if write_dir is None else write_dir

    @cached_property
    def index(self) -> DocIndex:
        return build_doc_index(data.load_docs())

    def search_docs(self, query: str, k: int = 5) -> str:
        hits = search_docs(self.index, query, k)
        return "\n\n".join(
            f"{hit['doc_id']} lines {hit['start_line']}-{hit['end_line']} | {hit['title']}\n"
            f"{hit['snippet']}"
            for hit in hits
        ) or "No matching documents."

    def read_doc(self, doc_id: str, start_line: int = 1) -> str:
        # Shorter tool windows leave room for follow-up searches and updated policies.
        window = read_doc(self.index, doc_id, start_line, limit=600)
        return (
            f"{doc_id} lines {start_line}-{window['end_line']} of {window['total_lines']}\n"
            f"{window['text']}"
        )

    def write_doc(self, filename: str, content: str) -> str:
        if not re.fullmatch(_DOC_FILENAME, filename) or not content.strip():
            raise ValueError("Expected a plain .md filename and non-empty Markdown.")
        path = self.write_dir / filename
        payload = content.encode("utf-8")
        try:
            with path.open("xb") as file:
                file.write(payload)
        except FileExistsError:
            raise FileExistsError(f"{filename} already exists. No document was overwritten.") from None
        self.__dict__.pop("index", None)
        return json.dumps({"filename": filename, "doc_id": path.stem, "bytes": len(payload)}, ensure_ascii=False)

    def write_spec(self) -> ToolSpec:
        return ToolSpec(
            name="write_doc",
            description=(
                "Create one new UTF-8 Markdown file in data/docs only when the user requests it. "
                "Use a filename ending in .md without a path. Include a # title in content. "
                "Never overwrites. Use the returned doc_id with read_doc."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "maxLength": 120, "pattern": _DOC_FILENAME},
                    "content": {"type": "string", "pattern": r"\S"},
                },
                "required": ["filename", "content"],
                "additionalProperties": False,
            },
            fn=self.write_doc,
            read_only=False,
        )


def _pending_tool(name: str, description: str) -> ToolSpec:
    def unavailable(**kwargs) -> str:
        raise NotImplementedError(f"{name} is unavailable in this session.")

    return cardinal_spec(name, f"{description} Currently unavailable.", unavailable)


def session_tools(
    tools: list[ToolSpec] | None, config: AgentConfig, aux_lm: LMCallable, memory: MemoryStore | None
) -> list[ToolSpec]:
    """Use the default set only for None. Preserve an explicit list, including []."""
    if tools is None:
        mail = EmailTools(aux_lm)
        docs = DocumentTools()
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
            cardinal_spec(
                "search_docs",
                "Search company policies, announcements and technical docs by keywords. "
                "Returns ranked excerpts with doc_id and line ranges. For current policy, "
                "check effective dates and newer announcements that may supersede older rules.",
                docs.search_docs,
            ),
            cardinal_spec(
                "read_doc",
                "Read a company document from a 1-based start_line. Use a search hit's line "
                "or continue at end_line + 1. Read only when excerpts are insufficient.",
                docs.read_doc,
            ),
            terminal_spec(config),
        ]
        if getattr(config, "enable_write_doc", False):
            selected.append(docs.write_spec())
        chat_dir = getattr(config, "chat_dir", None)
        if chat_dir is not None:
            selected.extend(ChatHistory(chat_dir).tools())
    else:
        selected = tools.copy()

    names = {tool.name for tool in selected}
    if memory is not None:
        if "remember" not in names:
            selected.append(cardinal_spec("remember", "Save a user fact for future sessions.", memory.remember))
        if "recall" not in names:
            selected.append(cardinal_spec("recall", "Search saved facts by keywords.", memory.recall))
    elif tools is None:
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
