"""A4 batch entry point. The default model is a deterministic offline fixture."""

import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from cs329z_hw1.llm import PRICES, BudgetExceeded
from cs329z_hw1.recovery.budget import Limits
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.policies import Policy
from cs329z_hw1.recovery.runner import load_plan, make_plan, planned_count, rebuild_report, run_batch
from cs329z_hw1.recovery.scenarios import Fault


def _options(parser):
    parser.add_argument("--task", nargs="+", choices=[c.task.task_id for c in load_cases()])
    parser.add_argument("--category", nargs="+", choices=["read", "write", "read_write"])
    parser.add_argument("--fault", nargs="+", choices=[f.value for f in Fault])
    parser.add_argument("--target", nargs="+", choices=["read_chat", "write_doc", "control"])
    parser.add_argument("--policy", nargs="+", choices=[p.value for p in Policy])
    parser.add_argument("--per-category", type=int, help="Take the first N eligible tasks in each category")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--live", action="store_true", help="Use the paid DeepSeek API instead of scripted answers")
    parser.add_argument("--model", choices=sorted(PRICES), default="deepseek-flash", help="Live model")
    parser.add_argument("--max-usd", type=float, help="Stop starting new paid requests at this estimated batch spend")
    parser.add_argument("--model-calls", type=int, default=Limits.model_calls)
    parser.add_argument("--tool-calls", type=int, default=Limits.tool_calls)
    parser.add_argument("--tokens", type=int, default=Limits.tokens)
    parser.add_argument("--wait-seconds", type=int, default=Limits.wait_seconds)


def _progress(done, total, spend):
    print(f"{done}/{total} trials saved, estimated new USD {spend:.8f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    preview = subs.add_parser("plan", help="Preview only. No output files or API calls.")
    run = subs.add_parser("run", help="Start a new batch in a new directory.")
    resume = subs.add_parser("resume", help="Continue missing jobs using the original mode and filters.")
    report = subs.add_parser("report", help="Rescore saved evidence offline and regenerate tables.")
    _options(preview)
    _options(run)
    run.add_argument("--out", type=Path, help="New output directory, default runs/a4-<mode>-<timestamp>")
    resume.add_argument("directory", type=Path)
    resume.add_argument("--live", action="store_true", help="Required only for resuming a paid live batch")
    resume.add_argument("--max-usd", type=float, help="Replace the cumulative threshold, including prior requests")
    report.add_argument("directory", type=Path)
    for cmd in (run, resume):
        cmd.add_argument("--workers", type=int, default=1, help="Number of concurrent scenario groups")
    args = parser.parse_args()
    try:
        if args.command in ("run", "plan"):
            plan = make_plan(
                tasks=args.task, categories=args.category, faults=args.fault, targets=args.target,
                policies=args.policy, per_category=args.per_category, repeat=args.repeat,
                model=args.model if args.live else None, max_usd=args.max_usd,
                limits=Limits(args.model_calls, args.tool_calls, args.tokens, args.wait_seconds),
            )
            counts = Counter(s.split("-")[1] for s in plan["scenarios"])
            print(f"{plan['mode']} / {plan['model']} | scenarios {dict(counts)}")
            print(f"{len(plan['scenarios'])} scenarios x {len(plan['policies'])} policies x "
                  f"{plan['repeat']} repeats = {planned_count(plan)} trials")
            print(f"Per-trial limits: {plan['limits']} | batch USD threshold: {plan['max_usd']}")
            if args.command == "plan":
                return
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            directory = args.out or Path("runs") / f"a4-{plan['mode']}-{stamp}"
            print(f"New batch: {directory}", flush=True)
            summary = run_batch(directory, plan, workers=args.workers, progress=_progress)
        elif args.command == "resume":
            directory = args.directory
            plan = load_plan(directory)
            if args.live != (plan["mode"] == "live"):
                parser.error("Use --live for a live batch only. Resume cannot change the original mode.")
            print(f"Resuming {plan['mode']} / {plan['model']} in {directory}", flush=True)
            summary = run_batch(directory, workers=args.workers, max_usd=args.max_usd, progress=_progress)
        else:
            directory = args.directory
            summary = rebuild_report(directory)
        print(f"{summary['completed']}/{summary['planned']} trials. Report: {directory / 'report.md'}")
    except (BudgetExceeded, KeyboardInterrupt) as exc:
        print(f"Batch paused ({exc or 'interrupted'}). Completed trials are retained.", file=sys.stderr)
        raise SystemExit(130 if isinstance(exc, KeyboardInterrupt) else 2) from None
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
