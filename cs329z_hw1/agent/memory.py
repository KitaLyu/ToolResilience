"""Persistent user facts shared by sessions using the same directory."""

from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


class MemoryStore:
    def __init__(self, directory: Path) -> None:
        self.path = directory / "memory.json"

    def load(self) -> list[str]:
        try:
            facts = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        if not isinstance(facts, list) or not all(isinstance(f, str) for f in facts):
            raise ValueError("memory.json must contain a list of strings.")
        return facts

    def remember(self, fact: str) -> str:
        fact = fact.strip()
        if not fact:
            raise ValueError("A fact cannot be blank.")
        facts = self.load()
        if fact in facts:
            return "Already saved."
        facts.append(fact)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Close before replacing on Windows. A failed write preserves the old file.
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as temp:
            pending = Path(temp.name)
        try:
            pending.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
            pending.replace(self.path)
        finally:
            pending.unlink(missing_ok=True)
        return "Saved."

    def recall(self, query: str) -> str:
        terms = set(re.findall(r"\w+", query.casefold()))
        matches = []
        for fact in self.load():
            text = fact.casefold()
            score = sum(term in text for term in terms)
            if score:
                matches.append((score, fact))
        matches.sort(key=lambda item: item[0], reverse=True)
        return "\n".join(fact for _, fact in matches) or "No matching memories."
