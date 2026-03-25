---
project_name: '3DDesigner'
user_name: 'ChinaJoy'
date: '2026-03-13'
sections_completed: ['technology_stack', 'language_specific', 'framework_specific', 'testing', 'code_quality', 'workflow', 'dont_miss']
existing_patterns_found: 10
status: 'complete'
rule_count: 28
optimized_for_llm: true
---

# Project Context for AI Agents

_This file contains critical rules and patterns that AI agents must follow when implementing code in this project. Focus on unobvious details that agents might otherwise miss._

---

## Technology Stack & Versions

- **UI**: PyQt6（无固定版本约束，与 Python 3.x 兼容即可）；QSS 样式：`application/RawAssets/QssStyle/*.qss`
- **Python**: 类型注解 + dataclass；路径统一使用 `pathlib.Path`
- **并发**: QThread（I/O/下载）、QProcess（DS3D 子进程）；重任务禁止在 GUI 主线程执行
- **模型与下载**: `huggingface_hub`（断点续传）；环境变量由 `shared/app_config.py` 的 `applyHuggingFaceEnv` 统一设置
- **DS3D 算法**（`application/Scripts/algorithm/DS3D/`）:
  - Lightning 2.0.0、OmegaConf 2.3.0、diffusers<0.20、transformers 4.30.1、rembg 2.0.43
  - 依赖见 `application/Scripts/algorithm/DS3D/requirements.txt`；新增依赖请在该文件声明
- **配置与路径**: 应用配置 `shared/app_config.py`；用户数据/状态目录默认 `%LOCALAPPDATA%/3DGenStudio`；项目根与资源路径以 `Path(__file__).resolve().parents[n]` 或传入的 `project_root` 为准

## Critical Implementation Rules

### Language-Specific Rules (Python)

- 使用类型注解；业务/展示数据结构优先使用 `dataclass`（ViewModel 使用 `frozen=True, slots=True`）
- 禁止 `from PyQt6.QtGui import *` 等通配符导入；按需导入具体类，如 `from PyQt6.QtCore import QObject, pyqtSignal`
- 路径一律用 `pathlib.Path` 拼接与校验（`resolve()`, `exists()`）；不依赖 shell 或相对路径假设
- 副作用（环境变量、IO、HF 缓存）集中在单一入口（如 worker、config store），便于测试与复现

### Framework-Specific Rules (PyQt6 / MVP)

- **分层**: View 仅消费 ViewModel（VM），不 import Model/Storage/Services；Controller 不引用 View；仅 Controller 持有 Model/Storage 并驱动 Services
- **线程**: 下载、算法等耗时操作必须在 QThread 或 QProcess 中执行；通过 signals 回传进度/结果到 Controller，由 Controller 更新 VM 并通知 View
- **命名**: 方法、信号、槽使用 camelCase；UI 成员使用单下划线保护，通过 getter/setter 暴露；Designer 组件建议 `ui_` 前缀
- **通信**: 使用 Qt signals/slots；Controller 将 Model 状态转换为 VM 后通过 signal 发给 View，View 只绑定 VM 的 signal

### Testing Rules

- 纯 Python 层（Model、Storage、paths、ViewModel 转换）可单元测试；不依赖 Qt 的层避免在测试中创建 QApplication
- 子进程/runner 可用“伪 worker”注入或模拟 JSONL 输出做集成测试
- 测试组织与命名遵循项目既有约定；优先 pytest

### Code Quality & Style Rules

- 遵循 `.cursor/rules/pyqt.mdc` 与 `general.mdc`：模块化、DRY、类型注解、禁止跨层 import
- 目录结构：`model_hub` 下 `controllers/`、`models/`、`storage/`、`services/`、`views/`；DS3D 对外通过 `run.py` 的 `DS3DAlgorithm` 外观类与 `worker_main.py` 子进程入口
- 错误处理：可预期错误给出明确提示与可恢复操作；不可预期错误 fail-safe，不崩 UI，记录详情

### Development Workflow Rules

- 长耗时任务必须在后台（QThread/QProcess）；状态持久化可节流写入（如约 0.8s 一次）避免 IO 颠簸
- 配置与版本可固化；模型依赖优先本地目录，算法运行阶段建议 `local_files_only` 以控制供应链风险
- 新增算法/下载类型时保持与现有 Controller→Service→Signal 契约一致；新 UI 模块不直接依赖 Model/Storage

### Critical Don't-Miss Rules

- **禁止**: View 直接读写 Model、Storage、网络或文件；在 GUI 线程内执行下载、训练或重计算；通配符 PyQt 导入；暴露 Qt 组件的 public 成员而非 getter/setter
- **必须**: 新 Widget/Controller 与现有 MVP 边界一致；DS3D 调用通过 `DS3DAlgorithm` 或子进程 runner，不绕过 worker 直接拉算法代码到主进程
- **边缘**: Catalog/配置缺失时回退默认数据且 UI 不崩溃；下载状态启动时若为 `downloading` 则归一化为 `paused`；预处理与主算法解耦，可单独运行并缓存
- **安全**: 外部数据（如 HF）注意校验与 revision 固定；不在代码中硬编码密钥或敏感路径

---

## Usage Guidelines

**For AI Agents:**

- Read this file before implementing any code
- Follow ALL rules exactly as documented
- When in doubt, prefer the more restrictive option
- Update this file if new patterns emerge

**For Humans:**

- Keep this file lean and focused on agent needs
- Update when technology stack changes
- Review quarterly for outdated rules
- Remove rules that become obvious over time

**项目知识库（架构与领域）**：实现规则见本文件；架构、模块、数据流与约束见 `_bmad/knowledge/` 与 `docs/`，后续工作可用 `@_bmad/knowledge` 或 `@docs` 引用。

Last Updated: 2026-03-13
