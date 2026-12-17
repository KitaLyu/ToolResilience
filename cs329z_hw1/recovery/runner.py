"""Plan matched A4 experiments, checkpoint completed trials, and resume from disk."""

import hashlib
import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from cs329z_hw1.llm import PRICES
from cs329z_hw1.recovery.batch_model import BatchLM, Spend, atomic_text, scripted_model
from cs329z_hw1.recovery.budget import Limits
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.environment import trial_environment
from cs329z_hw1.recovery.policies import Policy
from cs329z_hw1.recovery.replay import load_replay, save_replay
from cs329z_hw1.recovery.report import export_report, trial_row
from cs329z_hw1.recovery.scenarios import scenarios_for


def _source_id() -> str:
    """Prevent mixing different task, agent or recovery implementations on resume."""
    root = Path(__file__).resolve().parents[1]
    paths = [root / "recovery" / "cases.json", root / "llm.py", root / "tokens.py", root / "types.py"]
    paths += list((root / "agent").glob("*.py"))
    paths += [p for p in (root / "recovery").glob("*.py")
              if p.name not in ("report.py", "__main__.py", "runner.py")]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def make_plan(*, tasks=None, categories=None, faults=None, targets=None, policies=None,
              per_category=None, repeat=1, limits=Limits(), model=None, max_usd=None) -> dict:
    if repeat < 1 or (per_category is not None and per_category < 1):
        raise ValueError("repeat and per_category must be positive.")
    if max_usd is not None and (not math.isfinite(max_usd) or max_usd < 0):
        raise ValueError("max_usd must be finite and non-negative.")
    if model is not None and model not in PRICES:
        raise ValueError("Unknown live model.")
    selected = []
    counts = Counter()
    for case in load_cases():
        task = case.task
        if tasks and task.task_id not in tasks:
            continue
        if categories and task.category not in categories:
            continue
        if per_category and counts[task.category] >= per_category:
            continue
        choices = [s.scenario_id for s in scenarios_for(task)
                   if (not faults or s.fault in faults)
                   and (not targets or (s.target_tool or "control") in targets)]
        if choices:
            counts[task.category] += 1
            selected.extend(choices)
    if not selected:
        raise ValueError("No scenarios match these filters.")
    return {
        "version": 1, "source_id": _source_id(),
        "mode": "live" if model else "scripted", "model": model or "scripted",
        "prices": list(PRICES[model]) if model else None, "max_usd": max_usd,
        "scenarios": selected, "repeat": repeat, "limits": asdict(limits),
        "policies": list(dict.fromkeys(Policy(p).value for p in (policies or list(Policy)))),
    }


def planned_count(plan: dict) -> int:
    return len(plan["scenarios"]) * plan["repeat"] * len(plan["policies"])


def load_plan(directory: Path) -> dict:
    plan = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if plan["version"] != 1 or plan["mode"] not in ("scripted", "live"):
        raise ValueError("Unsupported A4 batch manifest.")
    if not plan["scenarios"] or not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in plan["scenarios"]):
        raise ValueError("Invalid scenario IDs in manifest.")
    if not plan["policies"] or any(p not in list(Policy) for p in plan["policies"]):
        raise ValueError("Invalid policies in manifest.")
    if any(len(plan[k]) != len(set(plan[k])) for k in ("scenarios", "policies")) or plan["repeat"] < 1:
        raise ValueError("Invalid or duplicate jobs in manifest.")
    return plan


@contextmanager
def _exclusive(directory: Path):
    """An OS lock is released even if the process is killed."""
    import os
    with (directory / ".batch.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another process is using this batch directory.") from exc
        yield


def _path(directory, repeat, scenario_id, policy):
    return directory / "replays" / f"r{repeat:03d}-{scenario_id}-{policy}.json"


def _collect(directory: Path, plan: dict) -> list[dict]:
    rows = []
    for repeat in range(1, plan["repeat"] + 1):
        for scenario_id in plan["scenarios"]:
            for policy in plan["policies"]:
                path = _path(directory, repeat, scenario_id, policy)
                if not path.exists():
                    continue
                replay = load_replay(path)
                trial = replay.result
                if (trial.scenario.scenario_id != scenario_id or trial.policy != policy
                        or asdict(trial.budget.limits) != plan["limits"]
                        or any(c.model != plan["model"] for c in trial.model_calls)):
                    raise ValueError(f"Replay does not match manifest: {path.name}")
                rows.append(trial_row(replay, repeat, plan["prices"]))
    return rows


def rebuild_report(directory: Path) -> dict:
    """Read only completed trials. This command cannot launch model requests."""
    plan = load_plan(directory)
    with _exclusive(directory):
        rows = _collect(directory, plan)
        spent = max(Spend(directory / "requests", None).total, math.fsum(r["new_usd"] for r in rows))
        return export_report(directory, plan, rows, spent)


def run_batch(directory: Path, plan: dict | None = None, *, workers: int = 1,
              max_usd: float | None = None, progress=None) -> dict:
    """Pass a plan for a new directory, or omit it to resume a saved manifest."""
    if workers < 1:
        raise ValueError("workers must be positive.")
    if plan is None:
        plan = load_plan(directory)
    else:
        directory.mkdir(parents=True, exist_ok=False)
        atomic_text(directory / "manifest.json", json.dumps(plan, indent=2) + "\n")
    if plan["source_id"] != _source_id():
        raise ValueError("Experiment code or inputs changed. Use report for old data or start a new batch.")
    with _exclusive(directory):
        if max_usd is not None:
            if not math.isfinite(max_usd) or max_usd < 0:
                raise ValueError("Invalid spending threshold.")
            plan = {**plan, "max_usd": max_usd}
            atomic_text(directory / "manifest.json", json.dumps(plan, indent=2) + "\n")
        rows = _collect(directory, plan)
        requests = directory / "requests"
        spend = Spend(requests, plan["max_usd"])
        if spend.total + 1e-10 < math.fsum(r["new_usd"] for r in rows):
            raise ValueError("Missing paid request records. Restore requests/ before resuming.")
        cases = {c.task.task_id: c for c in load_cases()}
        scenarios = {s.scenario_id: s for c in cases.values() for s in scenarios_for(c.task)}
        limits = Limits(**plan["limits"])
        stop = Event()
        finished = len(rows)
        total = planned_count(plan)

        def run_group(repeat, scenario_id):
            # Different groups can run concurrently. Only one worker owns each request cache.
            scenario = scenarios[scenario_id]
            case = cases[scenario.task_id]
            group = f"r{repeat:03d}-{scenario_id}"
            count = 0
            for policy in plan["policies"]:
                path = _path(directory, repeat, scenario_id, policy)
                if stop.is_set() or path.exists():
                    continue
                if plan["mode"] == "live":
                    lm = BatchLM(plan["model"], requests / group, spend, f"a4/{directory.name}/{group}/{policy}")
                else:
                    lm = scripted_model(case)
                with trial_environment(case, lm, scenario=scenario, policy=policy, limits=limits) as trial:
                    result = trial.run()
                path.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as temp:
                    staged = Path(temp) / path.name
                    save_replay(staged, case, result)
                    staged.replace(path)
                count += 1
            return count

        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            jobs = [pool.submit(run_group, repeat, sid)
                    for repeat in range(1, plan["repeat"] + 1) for sid in plan["scenarios"]
                    if any(not _path(directory, repeat, sid, p).exists() for p in plan["policies"])]
            for job in as_completed(jobs):
                finished += job.result()
                if progress:
                    progress(finished, total, spend.total)
        finally:
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
            # Revalidate persisted evidence, including jobs completed while stopping.
            rows = _collect(directory, plan)
            summary = export_report(directory, plan, rows, spend.total)
        return summary
