"""Batch tests. Even the live-path tests replace the provider with a local fake."""

import csv
import json
import sys

import pytest

from cs329z_hw1.agent.tool_protocol import format_tool_call
from cs329z_hw1.llm import BudgetExceeded
from cs329z_hw1.recovery import batch_model, runner
from cs329z_hw1.recovery.__main__ import main
from cs329z_hw1.recovery.report import aggregate
from cs329z_hw1.recovery.runner import make_plan, planned_count, rebuild_report, run_batch
from cs329z_hw1.types import ToolCall


def test_plan_filters_and_repeats():
    assert planned_count(make_plan()) == 750
    assert planned_count(make_plan(per_category=1)) == 75
    plan = make_plan(tasks=["RW09"], targets=["write_doc"], faults=["F1", "F6"],
                     policies=["bounded_repair"], repeat=3)
    assert plan["scenarios"] == ["RW09-F1-write_doc", "RW09-F6-write_doc"]
    assert planned_count(plan) == 6
    with pytest.raises(ValueError):
        make_plan(categories=["read"], faults=["F6"])
    with pytest.raises(ValueError):
        make_plan(repeat=0)


def test_cli_preview_creates_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["recovery", "plan", "--live", "--task", "RW09"])
    main()
    assert "36 trials" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_scripted_exports_and_offline_rescore(tmp_path, monkeypatch):
    out = tmp_path / "sample"
    plan = make_plan(per_category=1)
    summary = run_batch(out, plan, workers=2)
    assert summary["completed"] == summary["planned"] == 75
    assert summary["pairing"]["matched"] == 25
    assert len(list((out / "replays").glob("*.json"))) == 75
    assert summary["batch_new_usd"] == 0
    assert all(row["usd_per_success"] is None for row in summary["groups"])
    assert "离线流程检查" in (out / "report.md").read_text(encoding="utf-8")
    with (out / "trials.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 75
    assert all(r["recovered"] == "" for r in rows if r["fault"] == "F0")
    for name in ("metrics.csv", "failures.csv", "summary.json"):
        assert (out / name).is_file()

    def disabled(*args, **kwargs):
        pytest.fail("Completed jobs must not run again")

    monkeypatch.setattr(runner, "trial_environment", disabled)
    assert rebuild_report(out) == summary
    assert run_batch(out) == summary
    with pytest.raises(FileExistsError):
        run_batch(out, plan)


def test_partial_group_resumes_without_touching_completed_trials(tmp_path, monkeypatch):
    out = tmp_path / "partial"
    plan = make_plan(tasks=["R01"], faults=["F1"])
    original = runner.scripted_model
    calls = 0

    def stop_second(case):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return original(case)

    monkeypatch.setattr(runner, "scripted_model", stop_second)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_batch(out, plan)
    partial = rebuild_report(out)
    assert partial["completed"] == 1 and partial["pairing"]["partial"] == 1
    saved, = (out / "replays").glob("*.json")
    first = saved.read_bytes()
    resumed = run_batch(out)
    assert resumed["completed"] == 3 and resumed["pairing"]["matched"] == 1
    assert calls == 4 and saved.read_bytes() == first


def test_corrupted_replay_is_never_replaced(tmp_path):
    out = tmp_path / "damaged"
    run_batch(out, make_plan(tasks=["W01"], faults=["F6"], policies=["bounded_repair"]))
    path, = (out / "replays").glob("*.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["score"]["strict_success"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        run_batch(out)


def test_resume_with_changed_code_fails_but_report_works(tmp_path, monkeypatch):
    out = tmp_path / "prior"
    run_batch(out, make_plan(tasks=["W01"], faults=["F0"]))
    monkeypatch.setattr(runner, "_source_id", lambda: "changed")
    with pytest.raises(ValueError, match="changed"):
        run_batch(out)
    assert rebuild_report(out)["completed"] == 3


def test_provider_checkpoint_cost_and_threshold(tmp_path, monkeypatch):
    sent = []

    class FakeLM:
        def __init__(self, model, **options):
            assert options["cache"] is False
            self.n = 0

        def usage(self):
            return {"input_tokens": 100 * self.n, "output_tokens": 10 * self.n,
                    "cost_usd": 0.001 * self.n}

        def __call__(self, messages):
            sent.append(messages)
            self.n += 1
            if len(messages) == 2:
                return format_tool_call("", ToolCall("read_chat", {"filename": "chat-20261201-100000-R01.json"}))
            return "EMP-48271"

    monkeypatch.setattr(batch_model, "LM", FakeLM)
    out = tmp_path / "mock"
    plan = make_plan(tasks=["R01"], faults=["F0"], model="deepseek-flash", max_usd=0.001)
    with pytest.raises(BudgetExceeded):
        run_batch(out, plan)
    assert len(sent) == 1 and rebuild_report(out)["completed"] == 0
    summary = run_batch(out, max_usd=0.1)
    assert len(sent) == 2
    assert summary["batch_new_usd"] == pytest.approx(0.002)
    groups = [g for g in summary["groups"] if g["dimension"] == "overall"]
    assert len(groups) == 3 and all(g["successes"] == 1 for g in groups)
    assert len({g["logical_usd"] for g in groups}) == 1
    assert sum(g["cached_calls"] for g in groups) == 5
    assert sum(g["new_usd"] for g in groups) == pytest.approx(0.001)


def test_metric_denominators_include_failed_cost_and_exclude_non_triggered(tmp_path):
    out = tmp_path / "metrics"
    run_batch(out, make_plan(tasks=["R01"], faults=["F0", "F2"], policies=["plain_retry"]))
    plan = runner.load_plan(out)
    rows = runner._collect(out, plan)
    for row in rows:
        row["logical_usd"] = 0.02
    metrics = aggregate(rows)
    assert metrics["recovery_rate"] == 0 and metrics["triggered"] == 1
    assert metrics["success_rate"] == 0.5 and metrics["usd_per_success"] == pytest.approx(0.04)
    assert aggregate([r for r in rows if r["fault"] == "F0"])["recovery_rate"] is None
    assert aggregate([r for r in rows if r["fault"] == "F2"])["usd_per_success"] is None
