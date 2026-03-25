# 3DDesigner 项目知识库索引

> 本知识库供 **bmad-help 等 BMAD 工作流** 与 **后续开发/AI 协作** 引用。BMAD 通过各模块 config 的 `project_knowledge` 读取本目录；开发与 AI 可通过 `@_bmad/knowledge` 或 `@docs` 引用。

## 如何引用（后续工作必读）

- **在 Cursor / IDE 中**  
  - 对话里输入 **`@_bmad/knowledge`** 或 **`@docs`**，让 AI 基于本知识库与文档作答。  
  - 需要「精简速查」时优先 `@_bmad/knowledge`；需要「完整设计/论文细节」时用 `@docs/GraduationDesign_SoftwareDesign.md`。

- **在 BMAD 工作流中**  
  - `_bmad/core/config.yaml` 与（若存在）`_bmad/bmm/config.yaml` 的 **`project_knowledge`** 指向本目录或 `docs`；bmad-help、Document Project、Generate Project Context 等会在此读取架构与项目概述，**无需手动传路径**。

- **在代码/PR 说明中**  
  - 可写：「实现遵循 `_bmad/knowledge` 与 `docs/` 中的架构与约束」。

## 文档列表

| 文档 | 说明 |
|------|------|
| [index.md](index.md) | 本索引与引用方式 |
| [architecture.md](architecture.md) | 总体架构：分层、事件驱动、MVP 边界 |
| [tech-stack.md](tech-stack.md) | 技术栈与选型（PyQt6、QThread、QProcess、HF、DS3D） |
| [modules.md](modules.md) | 目录结构与模块职责速查 |
| [data-flow-and-apis.md](data-flow-and-apis.md) | 数据流、关键 API、JSONL 协议、扩展点 |
| [constraints-and-coding.md](constraints-and-coding.md) | 关键约束与编码规范要点（对应 docs 中的 CONSTRAINTS / CODING_GUIDELINES） |

## 权威长文档（docs/）

- **完整软件设计**：`docs/GraduationDesign_SoftwareDesign.md`（毕业设计「软件设计与实现」章节、Model Hub、DS3D、DMTet/Refine 可编辑等）
- **项目上下文（AI 用）**：`docs/CLAUDE_CONTEXT.md`
- **约束与编码**：`docs/CONSTRAINTS.md`、`docs/CODING_GUIDELINES.md`

## 与 project-context 的关系

- **`_bmad-output/project-context.md`**：面向「实现阶段」的 AI 规则（技术栈版本、语言/框架规则、禁止项等），由 `bmad-generate-project-context` 生成/更新。
- **本知识库**：面向「理解项目、做决策、写文档、做 BMAD 规划」的架构与领域知识；与 project-context 互补，后续工作可同时引用两者。

## 更新约定

- 架构或模块发生较大变更时，请同步更新本目录下对应文档，并与 `docs/` 保持一致或注明差异。
