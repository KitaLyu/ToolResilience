"""Expand base tasks into the fixed A4 fault matrix."""

import argparse
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from cs329z_hw1.recovery.dataset import Task, load_cases


class Fault(StrEnum):
    CLEAN = "F0"
    TIMEOUT = "F1"
    RATE_LIMIT = "F2"
    MISSING_ARGUMENT = "F3"
    WRONG_TYPE = "F4"
    INVALID_VALUE = "F5"
    POST_COMMIT_TIMEOUT = "F6"


@dataclass(frozen=True)
class Scenario:
    task_id: str
    fault: Fault = Fault.CLEAN
    target_tool: Literal["read_chat", "write_doc"] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fault", Fault(self.fault))
        if self.fault == Fault.CLEAN:
            if self.target_tool is not None:
                raise ValueError("F0 has no target tool.")
        elif self.target_tool not in ("read_chat", "write_doc"):
            raise ValueError("A fault must target read_chat or write_doc.")
        if self.fault == Fault.POST_COMMIT_TIMEOUT and self.target_tool != "write_doc":
            raise ValueError("F6 requires write_doc.")

    @property
    def scenario_id(self) -> str:
        suffix = f"-{self.target_tool}" if self.target_tool else ""
        return f"{self.task_id}-{self.fault}{suffix}"


def scenarios_for(task: Task) -> list[Scenario]:
    scenarios = [Scenario(task.task_id)]
    for fault in Fault:
        if fault == Fault.CLEAN:
            continue
        if task.category != "write" and fault != Fault.POST_COMMIT_TIMEOUT:
            scenarios.append(Scenario(task.task_id, fault, "read_chat"))
        if task.category != "read":
            scenarios.append(Scenario(task.task_id, fault, "write_doc"))
    return scenarios


def load_scenarios() -> list[Scenario]:
    return [scenario for case in load_cases() for scenario in scenarios_for(case.task)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cases = load_cases()
    parser.add_argument("--task", choices=[case.task.task_id for case in cases])
    args = parser.parse_args()
    if args.task:
        task = next(case.task for case in cases if case.task.task_id == args.task)
        for scenario in scenarios_for(task):
            print(scenario.scenario_id)
        return
    scenarios = load_scenarios()
    print(f"{len(cases)} tasks, {len(scenarios)} scenarios per policy")
    counts = Counter(s.fault for s in scenarios)
    for fault in Fault:
        print(f"{fault} {fault.name}: {counts[fault]}")


if __name__ == "__main__":
    main()
