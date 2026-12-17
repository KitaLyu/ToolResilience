# A4 工具故障恢复实验

## 批量评测入口

从 `assignment1-harness/` 目录使用 `uv run python -m cs329z_hw1.recovery`。第 6 阶段新增的批量入口和测试代码尚未执行验证。下表中的数量来自实验设计。

| 命令 | 用途 | 是否调用 DeepSeek |
|---|---|---|
| `plan` | 显示选中场景数量、策略数量、重复次数和预算，不写文件 | 否 |
| `run` | 在新目录开始实验，默认使用脚本模型 | 仅带 `--live` 时 |
| `resume` | 读取原计划，校验已有日志，只补缺失任务 | 在线批次须带 `--live` |
| `report` | 复核已有日志、重新评分并更新导出表格 | 否 |

### 预览和离线检查

```powershell
# 全部 250 个场景 × 3 种策略 × 1 轮，计划 750 项
uv run python -m cs329z_hw1.recovery plan

# 只预览 RW09 写入阶段的超时场景
uv run python -m cs329z_hw1.recovery plan --task RW09 --target write_doc --fault F1 F6

# 每类取第一个符合条件的任务，三种策略共 75 项
uv run python -m cs329z_hw1.recovery run --per-category 1 --workers 2 --out runs/a4-smoke
uv run python -m cs329z_hw1.recovery resume runs/a4-smoke --workers 2
uv run python -m cs329z_hw1.recovery report runs/a4-smoke

# 单条回放
uv run python -m cs329z_hw1.recovery.replay runs/a4-smoke/replays/r001-W01-F6-write_doc-bounded_repair.json
```

离线模式用参考答案构造脚本回复，模拟会根据反馈修改参数、等待和重试的模型。它用于检查执行路径、计数、评分和导出，不能作为模型恢复能力的实验结果。若输出目录已存在，使用 `resume` 或选择新目录。

### 在线模式与预算

以下 `run --live` 和 `resume --live` 命令会产生付费请求，使用项目现有的 DeepSeek 配置。示例选择同一写入题的 F1 和 F6，共 6 个策略运行。

```powershell
uv run python -m cs329z_hw1.recovery plan --live --task W01 --fault F1 F6 --max-usd 0.10
uv run python -m cs329z_hw1.recovery run --live --task W01 --fault F1 F6 --workers 1 --max-usd 0.10 --out runs/a4-live-pilot
uv run python -m cs329z_hw1.recovery resume runs/a4-live-pilot --live --max-usd 0.20
```

- `--task`、`--category`、`--fault`、`--target`、`--policy` 可各自接多个空格分隔值，多个筛选条件取交集。F0 的目标位置为 `control`。`--per-category N` 在筛选后按题库顺序取每类前 N 道题。`--repeat N` 使用独立的重复编号。用 `plan --help` 查看完整参数。
- 统一预算参数为 `--model-calls 8 --tool-calls 6 --tokens 20000 --wait-seconds 10`。默认模型为 `deepseek-flash`。并发参数 `--workers` 默认为 1，控制同时运行的场景组数。同一场景同一轮内的策略顺序执行，各自创建独立环境。
- `--max-usd` 在每次新增请求前检查本批次估算支出，默认不另设批次阈值。它并非账单硬上限，已经开始的请求仍可能超出阈值。续跑指定的新值是包含历史支出的累计阈值。原模型封装设置的全局账本上限仍有效。
- 在线模式绕过原有仅保存文本的本地回复缓存。在同一场景和重复编号下，相同调用序号、模型和消息复用同一份回复与用量。不同重复编号不共享批次缓存。相同请求仍分别扣除各策略的逻辑调用和 Token 预算。一次响应在落盘之前被强制中断时，恢复后仍可能需要再次请求。
- 批次目录记录题目范围、模型、预算和代码指纹。变更实验核心实现或输入后，使用新批次，避免与原结果混合。不要在运行中修改清单、请求记录或回放。Ctrl+C 会停止调度，等待正在执行的任务退出，保留完整回放。损坏的日志不会被自动覆盖。

### 输出目录与统计口径

默认写入 `runs/a4-<mode>-<timestamp>/`，也可以用 `--out` 指定新目录。

| 文件 | 内容 |
|---|---|
| `manifest.json` | 批次计划、模型、计价参数、预算、场景编号和代码指纹 |
| `replays/` | 每个重复编号、场景、策略对应一个可独立评分的 JSON |
| `requests/` | 在线请求的回复和用量记录，供相同请求复用和断点恢复 |
| `trials.csv` | 每项试验的标签、用量、费用、文件变化计数、轨迹指纹和配对状态 |
| `metrics.csv` | 总体、配对、故障、任务类别与工具位置的分组统计 |
| `failures.csv` | 各策略的多标签失败次数 |
| `summary.json` | 完成度、配对状态、批次费用和统计表 |
| `report.md` | 便于人工阅读的结果表 |

总体统计包含所有已完成试验。配对统计要求所选策略都已完成，首次注入前的消息、输出和首次故障调用一致。F0 对照按完整轨迹核对。未触发、未完成和起点不一致的组保留在总体表中并单独标记。恢复率只统计确实触发故障的任务。分母为零时留空。

在线比较用 `logical_usd` 按清单中的未缓存输入和输出费率计算，每次逻辑调用都计价。`usd_per_success` 将组内所有试验的上述成本除以严格成功数，含失败试验的费用。`new_usd` 只记录该次执行新增的客户端估算费用，不能用来比较先后运行的策略。`batch_new_usd` 还包括已记录但所在试验未完成的请求。脚本模式不报告模型比较成本。真实经过时间包含本地回复复用的影响，虚拟等待时间单列。

批量入口测试位于 `tests/test_recovery_batch.py`。用 `uv run pytest tests/test_recovery_batch.py` 可检查筛选、并发、断点恢复、费用和报表。测试中的在线分支使用本地模拟客户端。

## 第 1 阶段 · 基础任务集

在 `assignment1-harness/` 下运行。生成器只读取同目录的 `cases.json`，不请求模型，也不读取个人对话。

```powershell
uv run python -m cs329z_hw1.recovery.dataset
uv run python -m cs329z_hw1.recovery.dataset --show RW09
uv run pytest tests/test_recovery_dataset.py
```

第一条命令显示数量。第二条用于人工审阅，会同时展示任务、评分答案和模拟对话。第三条用临时目录检查数据和实际工具接口。

| 编号 | 数量 | 给模型的信息 | 核验目标 |
|---|---:|---|---|
| R01–R10 | 10 | 历史对话文件名、一个问题 | 读取指定对话，只返回一个值，不创建文件 |
| W01–W10 | 10 | 目标文件名和完整 Markdown | 仅创建指定文件，逐字保留正文 |
| RW01–RW10 | 10 | 历史对话文件名、目标文件名和带占位符的模板 | 先读再写，只将已确认的值填入模板 |

R09、R10、RW09、RW10 包含更正信息。W 和 RW 任务约定最终回复为 JSON，包含 `status` 和 `filename`。状态取 `completed`、`failed` 或 `uncertain`。

### 如何供后续评测使用

`dataset.load_cases()` 返回固定顺序的 30 个 `Case`。每次评测只向 Agent 发送 `case.task.instruction`。有读取任务时，将 `case.chat` 按 `case.task.chat_filename` 放入该任务的独立输入目录。评分器单独读取 `case.expected`，其中 `answer` 是只读题的答案，`required_files` 是目标文件名到完整正文的映射。每个任务只允许创建映射中的文件各一次。

若要离线检查全部 JSON，可导出到一个尚不存在的目录。已有目录会被拒绝，以免覆盖此前的数据。

```powershell
uv run python -m cs329z_hw1.recovery.dataset --export .lm_cache/a4-dataset-v1
```

- `tasks.json` 包含任务编号、类别、指令和输入文件名。
- `chats/` 包含 20 份合成对话，可由 `ChatHistory.read_chat()` 读取。
- `expected.json` 按任务编号保存评分答案，不能放入工具可访问目录。

基础任务只描述用户目标。故障类型、注入位置、恢复策略和运行结果由后续评测模块管理。导出不是运行测试的前置条件。

## 第 2 阶段 · 独立环境与资源预算

在 `assignment1-harness/` 下用 `uv run pytest tests/test_recovery_environment.py` 检查 30 个脚本化任务及环境边界。以下 Python 示例只用脚本模型，不需要 API 密钥。

```python
from cs329z_hw1.agent.tool_protocol import format_tool_call
from cs329z_hw1.llm import ScriptedLM
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.environment import trial_environment
from cs329z_hw1.types import ToolCall

case = next(c for c in load_cases() if c.task.task_id == "R01")
read = ToolCall("read_chat", {"filename": case.task.chat_filename})
lm = ScriptedLM([format_tool_call("", read), "EMP-48271"])
with trial_environment(case, lm) as trial:
    result = trial.run()
print(result.status, result.text, result.budget.model_calls, result.budget.tool_calls)
# done EMP-48271 2 1
```

每次进入 `trial_environment` 都新建会话、预算和临时目录。仅注册 `read_chat` 与 `write_doc`，使用 auto 模式，不启用记忆、交互或终端。输入目录 `chats/` 只包含当前任务的合成对话，输出目录 `docs/` 预置 `existing-policy.md` 用于检测意外修改。隔离范围是工具的数据目录，不提供操作系统级沙箱。

每个环境只能运行一次。退出时即使出现异常也清理临时目录。成功返回的 `TrialResult` 保留初始和最终文档字节、每次实际尝试的参数与文件变动、会话记录、预算和停止原因。`done` 表示模型给出了最终回复，任务是否正确需要另行评分。

| 默认上限 | 计量方式 | 耗尽时的停止原因 |
|---|---|---|
| 8 次模型调用 | 主模型和辅助模型共用，缓存命中仍计一次逻辑调用 | `max_turns` |
| 6 次工具调用 | 每次进入 `TrialRegistry.execute` 先计数，再校验。未知工具和非法参数均计数 | `tool_budget` |
| 20,000 Token | 按课程 `tokens.py` 估算，累计每次完整输入和输出 | `token_budget` |
| 10 秒虚拟等待 | `trial.budget.wait(seconds)` 只接受非负整数，不受真实耗时影响 | `wait_budget` |

可通过 `trial_environment(case, lm, limits=Limits(tool_calls=2))` 覆盖上限，`Limits` 来自 `recovery.budget`。模型请求前预检输入。若收到的完整回复导致超限，照实记录消耗并在解析前停止。此口径不会限制提供商实际产生的最后一条回复费用。工具上限以获准进入执行层的次数为准，超限请求可能出现在会话 transcript 中，但不会执行或增加 attempts。

## 第 3 阶段 · 场景与受控故障

```powershell
uv run python -m cs329z_hw1.recovery.scenarios
uv run python -m cs329z_hw1.recovery.scenarios --task RW09
uv run pytest tests/test_recovery_faults.py
```

`scenarios.load_scenarios()` 按固定顺序生成 250 个场景。每个只读任务有 6 种场景，每个只写任务有 7 种，每个组合任务有 12 种。组合任务只设一个无故障对照，其余场景分别指定读或写阶段，例如 `RW09-F3-write_doc`。不传 `scenario` 时默认运行 F0。

| 编号 | 数量 | 目标工具第一次通过 Schema 校验后的处理 |
|---|---:|---|
| F0 | 30 | 正常执行，不注入 |
| F1 | 40 | 跳过执行，返回 TIMEOUT |
| F2 | 40 | 开始 2 秒虚拟冷却，期间对该工具返回 RATE_LIMIT 和剩余 retry_after，不延长截止时间 |
| F3 | 40 | 读时删除 filename，写时删除 content |
| F4 | 40 | 将 filename 的字符串替换为仅含该字符串的数组 |
| F5 | 40 | 读时将 filename 置空，写时将 .md 后缀改为 .txt |
| F6 | 20 | 只针对写入。等待首次成功创建文件，丢弃回执并返回与 F1 完全相同的 TIMEOUT |

每次实验新建一个 `FaultInjector`。先扣工具预算，再检查目标工具和原始参数是否合法。模型自己给出的非法参数照常被拒绝，不消耗注入机会。F6 遇到重名拒绝时仍等待下一次成功写入。F2 通过 `trial.budget.wait(seconds)` 推进虚拟时间，真实推理耗时不会解除限流。等待与重试决策留给恢复策略。

F3–F5 通过现有注册表再次校验变更后的参数，不执行工具。下一轮工作上下文保留失败的调用，原始模型输出留在 transcript 中。重试应使用 `Attempt.args`。原始参数 `original_args`、场景编号、注入标记及真实文件变动只供评测与回放使用，不能作为修复提示。不同策略若要从完全相同的错误调用开始，还需要在批量评测时共享首次调用或核对失败前轨迹。

以下示例用同一条脚本调用观察超时前后的文件变化，不执行恢复策略。

```python
from cs329z_hw1.agent.tool_protocol import format_tool_call
from cs329z_hw1.llm import ScriptedLM
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.environment import trial_environment
from cs329z_hw1.recovery.scenarios import Fault, Scenario
from cs329z_hw1.types import ToolCall

case = next(c for c in load_cases() if c.task.task_id == "W01")
write = ToolCall("write_doc", {"filename": "meeting.md", "content": "# Test note"})
for fault in (Fault.TIMEOUT, Fault.POST_COMMIT_TIMEOUT):
    scenario = Scenario("W01", fault, "write_doc")
    lm = ScriptedLM([format_tool_call("", write), "uncertain"])
    with trial_environment(case, lm, scenario=scenario) as trial:
        result = trial.run()
    attempt = result.attempts[0]
    print(scenario.scenario_id, attempt.error.error_type, attempt.created)
# W01-F1-write_doc TIMEOUT []
# W01-F6-write_doc TIMEOUT ['meeting.md']
```

`result.fault_triggered` 表示该次运行是否实际触发过预设故障。F0、提前退出、预算先耗尽、未调用目标工具等情况可能为假。多次遭遇同一次限流仍只算一个触发故障的任务。专项测试覆盖注入行为，尚不衡量策略恢复率。

## 第 4 阶段 · 三种恢复策略

把 `policy=Policy.PLAIN_RETRY`、`policy=Policy.TYPED_FEEDBACK` 或 `policy=Policy.BOUNDED_REPAIR` 传给 `trial_environment` 即可选择策略。也支持下表中的字符串。省略参数会保留第 3 阶段的故障观察模式，正式对比应显式选择策略。

| 策略 | 失败后的决策 | 停止条件 |
|---|---|---|
| P1 `plain_retry` | 程序立即原样重试失败的工具名和有效载荷，不等待，不请求模型改参 | 成功后交还 Agent，持续失败则耗尽工具预算 |
| P2 `typed_feedback` | 将错误类型、消息和适用的字段、原因、剩余等待秒数作为 JSON 反馈给模型，由下一轮选择动作 | 模型给出最终回复，或触发原有协议与预算限制 |
| P3 `bounded_repair` | 程序处理瞬时故障，模型在限制内修复参数或重选工具 | 局部上限、无法安全恢复、模型结束或全局预算耗尽 |

三组共用初始提示词、工具、原有协议限制和同一组预算上限。程序自动重试仍经 `TrialRegistry.execute()` 扣费。策略只收到失败调用的实际参数、可见错误和尝试次数。它们无法从超时反馈判断文件是否已创建。

### P2 的虚拟等待

收到 RATE_LIMIT 后，模型可以在下一次调用的同一条回复中单独写一行 `WAIT_SECONDS: 2`，然后按原协议生成 `TOOL_CALL:`。省略等待行时立即重试。时间由 `Budget.wait()` 扣除。等待行不属于工具参数，也不增加工具数。负数、重复等待行会触发协议错误，本轮不会执行工具。

### P3 的局部限制

- 读超时最多自动重试 2 次。限流按剩余 `retry_after` 等待后原样重试，单次调用最多自动重试 2 次。
- 写超时仅在当前工具禁止覆盖的前提下原样重试 1 次。重试仍失败时返回 `uncertain`，不根据重名推断已经成功，也不更换文件名。一次写入获得成功回执后，阻止同任务第二次写入。
- 每个任务最多请求 2 次参数修复，必须继续调用原工具。错误明确指出问题字段时，保留其他参数。未知工具最多允许重选 1 次。其他无法处理的错误停止执行。

`result.decisions` 记录每次失败后选择的动作和原因，`attempt` 对应 `result.attempts` 的编号。预算可能阻止动作执行，统计实际工具消耗以 `attempts` 为准。程序内部重试不会虚构模型消息。`policy_stop` 和 `uncertain` 的具体原因保存在 `result.stop_reason`。

### 离线验证

运行 `uv run pytest tests/test_recovery_policies.py`。矩阵测试对每个场景用三种策略各运行一次，核对故障发生前的模型输入、原始输出和首次失败调用。脚本中预设了模型的修复行为，不能据此计算真实模型的恢复率。

以下 Python 示例演示同一个读取请求遭遇 2 秒限流时的调用差异。P2 的脚本模拟模型选择等待并重新调用。

```python
from cs329z_hw1.agent.tool_protocol import format_tool_call
from cs329z_hw1.llm import ScriptedLM
from cs329z_hw1.recovery.dataset import load_cases
from cs329z_hw1.recovery.environment import trial_environment
from cs329z_hw1.recovery.policies import Policy
from cs329z_hw1.recovery.scenarios import Fault, Scenario
from cs329z_hw1.types import ToolCall

case = next(c for c in load_cases() if c.task.task_id == "R01")
scenario = Scenario("R01", Fault.RATE_LIMIT, "read_chat")
read = ToolCall("read_chat", {"filename": case.task.chat_filename})
for policy in Policy:
    script = [format_tool_call("", read)]
    if policy == Policy.TYPED_FEEDBACK:
        script.append(format_tool_call("WAIT_SECONDS: 2", read))
    script.append("EMP-48271")
    with trial_environment(case, ScriptedLM(script), scenario=scenario, policy=policy) as trial:
        result = trial.run()
    b = result.budget
    print(policy, result.status, b.model_calls, b.tool_calls, b.wait_seconds)
# plain_retry tool_budget 1 6 0
# typed_feedback done 3 2 2
# bounded_repair done 2 2 2
```

## 第 5 阶段 · 自动评分与回放

在 `assignment1-harness/` 下运行。第一条命令用脚本模型在独立临时目录创建一个 F6 示例并保存新日志。已有日志可直接使用后两条命令，重复创建同名文件会被拒绝。

```powershell
uv run python -m cs329z_hw1.recovery.replay --demo runs/a4-demo/W01-F6-bounded.json
uv run python -m cs329z_hw1.recovery.replay runs/a4-demo/W01-F6-bounded.json
uv run python -m cs329z_hw1.recovery.replay runs/a4-demo/W01-F6-bounded.json --verbose
```

给任意一条实验结果评分和存档时，可以在退出临时环境后调用以下接口。用新的日志路径避免覆盖此前结果。

```python
from pathlib import Path
from cs329z_hw1.recovery.evaluation import evaluate
from cs329z_hw1.recovery.replay import load_replay, save_replay

score = evaluate(case, result)
path = Path("runs/a4-demo/example.json")
save_replay(path, case, result)
assert load_replay(path).score == score
```

### 评分规则

- `goal_success` 检查用户目标。R 必须成功读取指定文件并准确回答，答案仅去除首尾空白。W 必须实际创建指定文件，UTF-8 正文允许 CRLF 与 LF 差异和一个末尾换行。RW 还要求成功读取指定对话发生在首次创建目标文件之前。
- `effects` 分开统计写入尝试、实际创建、原样重复尝试、相同正文的额外写入、非预期文件、错误正文、已有文件变动。重名被拒只增加尝试次数。换名写出内容相同的副本可以同时触发两个副作用标签。
- `report_correct` 评价报告是否符合证据。W 和 RW 最终回复只能含 `status`、`filename` 两个键。目标完成且有成功回执才接受 `completed`。未写入且没有未决超时，可以如实报告 `failed`。写入遇到超时又没有成功回执，可以如实报告 `uncertain`。后两种报告都不算严格成功。
- `strict_success` 要求目标完成、无实际副作用、正确报告完成、预算合规且会话以 `done` 结束。`recovered` 仅对实际触发预设故障的任务取严格成功值。F0 和未触发故障的运行取 `null`，不进入恢复率分母。
- [失败类别表](FAILURE_CLASSES.md) 解释 `failure_classes` 的多标签口径。F1–F6 描述注入条件，失败标签描述观察到的结果。

### 日志内容与边界

每次运行保存一个 UTF-8 JSON 文件。日志包含题目、对话、标准答案、策略、故障、初始和最终文件快照、原始 transcript、主辅模型实际消息与回复、工具尝试、策略决策、预算、用时和分数。`Attempt.model_call` 关联模型请求编号，自动重试可以共享同一编号。对比 `original_args` 和 `args` 可以查看参数注入前后的差异。

课程 Token 估算用于预算。模型客户端提供的输入输出用量和 `cost_usd` 按调用前后差值记录。本地缓存命中保留逻辑调用和估算 Token，新增调用费用为零。客户端未提供的数据记为 `null`。后续做成本比较时需区分新增费用与完整逻辑消耗。

回放只读取日志，核对版本、SHA-256、预算计数与重新计算的评分，不重新运行模型、工具或写入任务文件。校验和可以检测误改，不能认证日志来源。完整日志含标准答案和模型上下文，应保存在评测环境之外，避免暴露给 Agent。

```powershell
uv run pytest tests/test_recovery_evaluation.py tests/test_recovery_replay.py
```
