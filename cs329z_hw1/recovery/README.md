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
