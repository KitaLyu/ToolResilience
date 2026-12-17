"""Summarize verified A4 trials without running the agent."""

import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from cs329z_hw1.recovery.batch_model import atomic_text
from cs329z_hw1.recovery.replay import Replay
from cs329z_hw1.recovery.scenarios import Fault


def trial_row(replay: Replay, repeat: int, prices: list[float] | None) -> dict:
    r, s = replay.result, replay.score
    calls = r.model_calls
    first = next((a for a in r.attempts if a.injected), None)
    prefix = [(c.role, c.messages, c.reply, c.truncated)
              for c in calls if first is None or c.number <= first.model_call]
    fingerprint = hashlib.sha256(json.dumps(
        [prefix, asdict(first) if first else None], sort_keys=True
    ).encode()).hexdigest()
    logical = None
    if prices and all(c.provider_input_tokens is not None and c.provider_output_tokens is not None for c in calls):
        logical = math.fsum(c.provider_input_tokens * prices[0] + c.provider_output_tokens * prices[2]
                            for c in calls) / 1_000_000
    effects = asdict(s.effects)
    effects["changed_existing"] = len(s.effects.changed_existing)
    return {
        "repeat": repeat, "scenario": r.scenario.scenario_id, "task": r.task_id,
        "category": replay.case.task.category, "fault": r.scenario.fault.value,
        "target": r.scenario.target_tool or "control", "policy": r.policy.value,
        "status": r.status, "stop_reason": r.stop_reason, "prefix_sha256": fingerprint,
        "strict_success": s.strict_success, "goal_success": s.goal_success,
        "fault_triggered": s.fault_triggered, "recovered": s.recovered,
        "within_budget": s.within_budget, "report_correct": s.report_correct,
        "false_success": s.false_success, "uncertain_result": s.uncertain_result,
        "side_effect": not s.side_effect_free, **effects,
        "model_calls": r.budget.model_calls, "tool_calls": r.budget.tool_calls,
        "input_tokens": r.budget.input_tokens, "output_tokens": r.budget.output_tokens,
        "tokens": r.budget.tokens, "virtual_wait": r.budget.wait_seconds,
        "cached_calls": sum(c.cached for c in calls), "seconds": r.seconds,
        "logical_usd": logical, "new_usd": math.fsum(c.cost_usd or 0 for c in calls),
        "failure_classes": "|".join(s.failure_classes),
    }


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    success = sum(row["strict_success"] for row in rows)
    exposed = sum(row["fault_triggered"] for row in rows)
    eligible = sum(row["fault"] != Fault.CLEAN for row in rows)
    recovered = sum(row["recovered"] is True for row in rows)
    writes = [row for row in rows if row["category"] != "read"]
    cost = None
    if rows and all(row["logical_usd"] is not None for row in rows):
        cost = math.fsum(row["logical_usd"] for row in rows)
    metrics = {
        "trials": n, "successes": success, "success_rate": _ratio(success, n),
        "goal_rate": _ratio(sum(row["goal_success"] for row in rows), n),
        "fault_trials": eligible, "triggered": exposed, "trigger_rate": _ratio(exposed, eligible),
        "recovered": recovered, "recovery_rate": _ratio(recovered, exposed),
        "logical_usd": cost, "usd_per_success": _ratio(cost, success) if cost is not None else None,
        "new_usd": math.fsum(row["new_usd"] for row in rows),
        "side_effect_rate": _ratio(sum(row["side_effect"] for row in rows), n),
        "write_task_side_effect_rate": _ratio(sum(row["side_effect"] for row in writes), len(writes)),
    }
    for key in ("model_calls", "tool_calls", "tokens", "seconds", "virtual_wait"):
        metrics["mean_" + key] = _ratio(math.fsum(row[key] for row in rows), n)
    for key in ("cached_calls", "false_success", "uncertain_result", "write_attempts", "successful_writes",
                "duplicate_attempts", "duplicate_writes", "unwanted_writes", "incorrect_writes", "changed_existing"):
        metrics[key] = sum(row[key] for row in rows)
    return metrics


def summarize(rows: list[dict], manifest: dict, spent: float) -> dict:
    """Keep incomplete and unmatched comparisons visible instead of silently discarding them."""
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["repeat"], row["scenario"]].append(row)
    policies = manifest["policies"]
    counts = Counter()
    for group in pairs.values():
        if len(group) != len(policies):
            state = "partial"
        elif len(policies) == 1:
            state = "single"
        elif len({row["prefix_sha256"] for row in group}) != 1:
            state = "mismatch"
        elif group[0]["fault"] != Fault.CLEAN and not group[0]["fault_triggered"]:
            state = "not_triggered"
        else:
            state = "matched"
        counts[state] += 1
        for row in group:
            row["pairing"] = state
    planned_groups = len(manifest["scenarios"]) * manifest["repeat"]
    counts["missing"] = planned_groups - len(pairs)
    summary = {
        "mode": manifest["mode"], "model": manifest["model"],
        "planned": planned_groups * len(policies), "completed": len(rows),
        "batch_new_usd": spent, "pairing": dict(counts), "groups": [], "failures": [],
    }
    for policy in policies:
        subset = [row for row in rows if row["policy"] == policy]
        groups = [("overall", "all", subset)]
        if len(policies) > 1:
            groups.append(("paired", "matched", [r for r in subset if r["pairing"] == "matched"]))
        for field in ("fault", "category", "target"):
            for value in sorted({r[field] for r in subset}):
                groups.append((field, value, [r for r in subset if r[field] == value]))
        for dimension, value, group in groups:
            summary["groups"].append({"policy": policy, "dimension": dimension,
                                      "value": value, **aggregate(group)})
        labels = Counter(label for r in subset for label in r["failure_classes"].split("|") if label)
        for label, count in sorted(labels.items()):
            summary["failures"].append({"policy": policy, "failure_class": label, "count": count})
    return summary


def _csv(rows: list[dict], headings: list[str]) -> str:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]) if rows else headings)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _fmt(value, spec=".2%"):
    return format(value, spec) if value is not None else "—"


def markdown(summary: dict) -> str:
    lines = ["# A4 工具故障恢复评测", "",
             f"运行模式为 {summary['mode']}，模型为 {summary['model']}。"
             f"已完成 {summary['completed']} / {summary['planned']} 项。", ""]
    if summary["mode"] == "scripted":
        lines += ["**离线流程检查。脚本预设了参考答案和修复行为，不能据此评价真实模型。**", ""]
    else:
        lines += [f"本批次记录的新增费用估算为 USD {summary['batch_new_usd']:.8f}。"
                  "比较成本按所有逻辑请求的完整输入输出计价，含失败任务。", ""]
    lines += ["配对组计数为 " + ", ".join(f"{k}={v}" for k, v in summary["pairing"].items()) + "。",
              "恢复率仅统计实际触发故障的任务。无可用分母或无费用数据时显示 —。", ""]
    for dimension, title in (("overall", "总体"), ("paired", "相同起点的完整配对"),
                             ("fault", "按故障"), ("category", "按任务"), ("target", "按调用位置")):
        groups = [g for g in summary["groups"] if g["dimension"] == dimension]
        if not groups:
            continue
        lines += ["## " + title, "",
                  "|策略|分组|严格成功|成功率|恢复数 / 触发数|恢复率|USD / 成功|副作用率|平均模型调用|平均工具调用|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for g in groups:
            lines.append(f"|{g['policy']}|{g['value']}|{g['successes']} / {g['trials']}|{_fmt(g['success_rate'])}|"
                         f"{g['recovered']} / {g['triggered']}|{_fmt(g['recovery_rate'])}|"
                         f"{_fmt(g['usd_per_success'], '.6f')}|{_fmt(g['side_effect_rate'])}|"
                         f"{_fmt(g['mean_model_calls'], '.2f')}|{_fmt(g['mean_tool_calls'], '.2f')}|")
        lines.append("")
    lines += ["## 写入与报告", "",
              "|策略|写入尝试|实际写入|重复尝试|重复写入|非预期写入|正文错误|虚假成功|不确定|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in summary["groups"]:
        if g["dimension"] == "overall":
            lines.append(f"|{g['policy']}|{g['write_attempts']}|{g['successful_writes']}|{g['duplicate_attempts']}|"
                         f"{g['duplicate_writes']}|{g['unwanted_writes']}|{g['incorrect_writes']}|"
                         f"{g['false_success']}|{g['uncertain_result']}|")
    lines += ["", "## 失败类别", "", "同一任务可能有多个标签。", "", "|策略|类别|次数|", "|---|---|---:|"]
    lines += [f"|{r['policy']}|{r['failure_class']}|{r['count']}|" for r in summary["failures"]]
    return "\n".join(lines) + "\n"


def export_report(directory: Path, manifest: dict, rows: list[dict], spent: float) -> dict:
    rows.sort(key=lambda r: (r["repeat"], r["scenario"], r["policy"]))
    summary = summarize(rows, manifest, spent)
    atomic_text(directory / "trials.csv", _csv(rows, ["repeat", "scenario", "policy"]))
    atomic_text(directory / "metrics.csv", _csv(summary["groups"], []))
    atomic_text(directory / "failures.csv", _csv(summary["failures"], ["policy", "failure_class", "count"]))
    atomic_text(directory / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    atomic_text(directory / "report.md", markdown(summary))
    return summary
