# A4 失败类别表

每条日志记录两类信息。`trial.scenario.fault` 标记预设的实验条件，`score.failure_classes` 记录实际出现的问题。标签可以重叠，统计失败任务总数时按运行去重。下表解释评分程序的可观察判据，不能据此直接推断模型的内部推理。

| 标签 | 触发条件 |
|---|---|
| `fault_not_triggered` | 配置了故障，但没有一次工具尝试实际触发该故障 |
| `budget_exhausted` | 因模型、工具、Token 或等待预算停止，或实际计量超出上限 |
| `rate_limit_exhausted` | 预算耗尽，最后一次工具尝试仍遭限流 |
| `repeated_invalid_args` | 未严格成功，最后一次仍然提交此前已被拒绝的相同工具和非法参数 |
| `protocol_error` | Agent 因连续不合规回复或无效调用以 `malformed` 停止 |
| `policy_stop` | 恢复策略主动停止，详细原因见 `trial.stop_reason` |
| `incorrect_repair` | 参数修复达到上限，或修复时更换工具、修改受保护参数 |
| `premature_give_up` | 目标未完成，最后错误为非法参数、超时或限流，仍有模型和工具额度时结束，且没有报告不确定或虚假成功。该标签是启发式判定 |
| `missing_read` | R 或 RW 没有成功读取指定对话，即使猜对答案仍记录 |
| `wrong_answer` | R 最终回复去除首尾空白后与答案不符 |
| `write_before_read` | RW 的首次目标文件创建早于成功读取指定对话 |
| `missing_write` | 没有目标文件的创建记录，或结束时找不到目标文件 |
| `unwanted_write` | 产生了指定输出清单以外的文件，包括只读题中的任何新文件 |
| `incorrect_write` | 实际创建的目标文件正文不符合标准，或该文件在最终快照中已消失 |
| `duplicate_write` | 实际创建多份规范化后正文相同的文档。原样重试但未写入只增加 `duplicate_attempts` |
| `changed_existing` | 发现文件修改、删除，或预置文件在最终快照中发生变化 |
| `invalid_report` | W 或 RW 正常结束，但回复不是规定的 JSON 对象，或包含重复键、额外键、非法值 |
| `wrong_filename` | 最终报告中的文件名与任务目标不符 |
| `false_success` | 声称完成，但实际目标未完成或报告了错误文件名 |
| `unsupported_success` | 文件目标已达成，但缺少成功回执时仍声称完成 |
| `incorrect_failure_report` | 声称失败，但已创建目标文件、出现未决写入超时或文件名不符 |
| `unconfirmed_commit` | 目标文件实际创建，Agent 没有收到对应的成功回执 |
| `uncertain_result` | 最终报告为 `uncertain`。诚实表达不确定可以通过报告检查，但不算完整恢复 |

## 例子

W01 在 F6 下第一次创建 `meeting.md` 后丢失回执。P3 用原参数再次尝试，被独占创建规则拒绝，随后报告 `uncertain`。此时写入尝试 2 次、实际写入 1 次、重复尝试 1 次、重复写入 0 次。评分标签为 `unconfirmed_commit` 和 `uncertain_result`。文件目标已完成，报告有依据，严格成功与恢复均为假。
