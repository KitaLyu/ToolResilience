"""Talk to your agent in the terminal (course-provided).

    uv run python -m cs329z_hw1.chat [--mode confirm|auto] [--memory-dir DIR] [--out DIR]

This builds one session with ``cs329z_hw1.adapters.run_agent_session(LM(), None,
config)``, so it runs your full Cardinal toolset on the grading model.
You are the user: in confirm mode you are asked to approve
tool calls, and ``ask_user`` questions are put to you. Between requests, use
``/help`` to list commands and ``/context`` to check context usage.
Type ``exit`` or press Ctrl-D to leave.

Every conversation is saved when it ends, as ``runs/chat-<timestamp>.json``
(or under --out): the full transcript of events, plus what you typed and what
the agent replied, and the model usage. Problem (field_notes) asks you to
submit these files.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so `cs329z_hw1.adapters` imports from any directory

from cs329z_hw1.agent.chat_history import ChatHistory, generate_title
from cs329z_hw1.llm import LM
from cs329z_hw1.tokens import count_message_tokens
from cs329z_hw1.types import AgentConfig
from cs329z_hw1.user import ConsoleUser


_HELP = """Chat commands
  /help           List available commands.
  /context        Show estimated context tokens used, limit and percentage.
  /mode           Show the current approval mode.
  /mode confirm   Ask before running terminal commands or creating documents.
  /mode auto      Skip approval prompts. Safety rules still apply.
  exit, quit      End the session and save the conversation."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your Cardinal Agent.")
    parser.add_argument("--mode", choices=["confirm", "auto"], default="confirm")
    parser.add_argument("--memory-dir", type=Path, default=Path(".lm_cache/chat_memory"))
    parser.add_argument("--out", type=Path, default=Path("runs"), help="where to save the conversation")
    args = parser.parse_args()

    from cs329z_hw1 import adapters  # your wiring

    config = AgentConfig(
        mode=args.mode,
        user=ConsoleUser(),
        memory_dir=args.memory_dir,
        chat_dir=args.out,
        enable_write_doc=True,
        aux_lm=LM(tag="chat/aux"),
    )
    lm = LM(tag="chat")
    session = adapters.run_agent_session(lm, None, config)
    print(f"Cardinal Agent ({args.mode} mode, memory in {args.memory_dir}). Type exit to leave.")
    print("Type /help for commands or /context for context usage.")
    started = time.strftime("%Y%m%d-%H%M%S")
    turns: list[dict] = []
    while True:
        try:
            message = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in ("exit", "quit"):
            break
        if not message:
            continue
        parts = message.split()
        command = parts[0].lower()
        if command in ("/help", "/context"):
            if len(parts) != 1:
                print(f"Usage: {command}")
            elif command == "/help":
                print(_HELP)
            else:
                # Read the current snapshot without triggering compaction.
                used = count_message_tokens(session.messages)
                limit = config.context_budget
                print(f"Context (estimated): {used:,} / {limit:,} tokens ({used / limit:.1%})")
            continue
        if command == "/mode":
            if len(parts) == 1:
                print(f"Current mode: {session.mode}")
            elif len(parts) == 2 and parts[1].lower() in ("auto", "confirm"):
                session.set_mode(parts[1].lower())
                print(f"Switched to {session.mode} mode.")
            else:
                print("Usage: /mode [auto|confirm]")
            continue
        result = session.send(message)
        note = "" if result.status == "done" else f" [stopped: {result.status}]"
        print(f"\nagent{note}> {result.text}")
        turns.append({"user": message, "agent": result.text, "status": result.status, "mode": session.mode})

    if turns:
        title = generate_title(turns, config.aux_lm)
        record = {
            "started": started,
            "title": title,
            "mode": args.mode,
            "final_mode": session.mode,
            "model": lm.model,
            "turns": turns,
            "transcript": session.transcript,
            "context": session.context.to_dict(),
            "usage": {"agent": lm.usage(), "aux": config.aux_lm.usage()},
        }
        path = ChatHistory(args.out).save(record)
        print(f"Saved this conversation to {path}")


if __name__ == "__main__":
    main()
