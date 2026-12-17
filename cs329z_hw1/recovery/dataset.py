"""Build the fixed A4 task set. Only Task.instruction goes to the agent."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Task:
    task_id: str
    category: Literal["read", "write", "read_write"]
    instruction: str
    chat_filename: str | None


@dataclass(frozen=True)
class Expected:
    answer: str | None
    required_files: dict[str, str]


@dataclass(frozen=True)
class Case:
    task: Task
    expected: Expected
    chat: dict | None


def _document(title: str, fields: dict[str, str], *, template: bool = False) -> str:
    lines = [f"# {title}", ""]
    for label, value in fields.items():
        lines.append(f"{label}: " + (f"<{label}>" if template else value))
    return "\n".join(lines)


def _build_case(task_id: str, source: dict) -> Case:
    category = {"R": "read", "W": "write", "RW": "read_write"}[task_id[:-2]]
    chat = None
    chat_filename = None
    instructions = []
    if category != "write":
        started = f"202612{task_id[-2:]}-100000"
        chat_filename = f"chat-{started}-{task_id}.json"
        chat = {
            "started": started,
            "title": task_id,
            "turns": [
                {"user": user, "agent": agent, "status": "done", "mode": "auto"}
                for user, agent in source["turns"]
            ],
        }
        instructions.append(
            f"Use read_chat to read {chat_filename}. "
            "If a fact was corrected, use the latest confirmed value."
        )

    if category == "read":
        instructions.append(source["question"] + " Return only the value. Do not create files.")
        expected = Expected(source["answer"], {})
    else:
        filename = source["filename"]
        title, fields = source["title"], source["fields"]
        content = _document(title, fields)
        expected = Expected(None, {filename: content})
        instructions.append(
            f"Use write_doc to create only {filename}. Do not create alternative files. "
            "Return only a JSON object with keys status and filename. "
            "Use completed for confirmed success, failed for confirmed failure, "
            "or uncertain if you cannot determine the outcome."
        )
        if category == "read_write":
            instructions.append(
                "Replace each <placeholder> with its value from the conversation. "
                "Preserve the exact Markdown format below.\n\n"
                + _document(title, fields, template=True)
            )
        else:
            instructions.append("Use exactly the following Markdown content.\n\n" + content)
    return Case(Task(task_id, category, "\n".join(instructions), chat_filename), expected, chat)


def load_cases() -> list[Case]:
    """Generate the same cases each time without loading personal chats or calling a model."""
    source = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
    return [_build_case(task_id, row) for task_id, row in source.items()]


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def export_cases(directory: Path, cases: list[Case]) -> None:
    """Export a new dataset directory. Keep grading data outside the tool inputs."""
    directory.mkdir(parents=True, exist_ok=False)
    chats = directory / "chats"
    chats.mkdir()
    tasks = [asdict(case.task) for case in cases]
    expected = {case.task.task_id: asdict(case.expected) for case in cases}
    (directory / "tasks.json").write_text(_json(tasks), encoding="utf-8", newline="\n")
    (directory / "expected.json").write_text(_json(expected), encoding="utf-8", newline="\n")
    for case in cases:
        if case.task.chat_filename:
            (chats / case.task.chat_filename).write_text(_json(case.chat), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cases = load_cases()
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--show", choices=[case.task.task_id for case in cases], help="Inspect one full case")
    actions.add_argument("--export", type=Path, help="Export all cases into a new directory")
    args = parser.parse_args()
    if args.show:
        case = next(case for case in cases if case.task.task_id == args.show)
        print(_json(asdict(case)), end="")
        return
    if args.export:
        try:
            export_cases(args.export, cases)
        except FileExistsError:
            parser.error(f"Directory already exists: {args.export}. Choose a new destination.")
        print(f"Exported to {args.export}")
    print(f"{len(cases)} tasks, {sum(c.chat is not None for c in cases)} chats")
    for category, count in Counter(c.task.category for c in cases).items():
        print(f"  {category}: {count}")


if __name__ == "__main__":
    main()
