# A4 工具故障恢复实验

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
