# 关键约束与编码规范要点

> 完整内容见 `docs/CONSTRAINTS.md`、`docs/CODING_GUIDELINES.md`。此处为速查，便于 AI 与后续工作引用。

## 架构约束（不可违反）

- **分层隔离**：View 不得直接访问 Model/Storage/Services；View 只消费 ViewModel；Controller 不引用 View。
- **UI 线程隔离**：UI 主线程只做渲染；所有重任务（I/O、计算、阻塞）必须在 QThread 或 QProcess 中执行。
- **通信方式**：View ↔ Controller 仅通过 Qt signals/slots；Controller ↔ Worker 通过 signals；与 DS3D 子进程通过 JSONL 事件流。

## 编码规范要点

- **命名**：类名 PascalCase；函数/方法/变量 camelCase；常量 UPPER_SNAKE_CASE；私有成员前缀 `_`；文件名 snake_case。
- **类型注解**：强制使用（Python 3.10+ 语法）；业务/VM 数据结构优先 dataclass（ViewModel 可用 frozen=True, slots=True）。
- **Import**：禁止 PyQt 通配符导入（如 `from PyQt6.QtGui import *`）；顺序：标准库 → 第三方 → 本地模块。
- **路径**：统一 pathlib.Path；不依赖 shell 或相对路径假设。

## PyQt6 约定

- 类内先定义 signals，再 __init__；通过 getter/setter 暴露子组件，不直接暴露 public 成员。
- Designer 组件建议 `ui_` 前缀；QSS 在 main 中统一加载。

## 错误与容错

- 可预期错误：明确提示与可恢复操作（Retry/Resume）；不可预期错误：fail-safe，不崩 UI，记录详情。
- Catalog/配置缺失时回退默认数据；下载状态启动时归一化（如 downloading→paused）。

## 引用

- 实现阶段 AI 规则见 `_bmad-output/project-context.md`；本知识库与 docs 用于架构与领域知识。
