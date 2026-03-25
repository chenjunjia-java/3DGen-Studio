---
epic_id: 3
story_id: 3.3
story_key: 3-3-vsd-path-validation
title: 运行时校验 vsd_phi_model_name_or_path 本地路径
status: review
owner: ChinaJoy
created_at: 2026-03-17
---

# Story 3.3: 运行时校验 vsd_phi_model_name_or_path 本地路径

Status: review

<!-- Note: Validation is optional. Run validate-create-story for quality check before dev-story. -->

## Story

作为**算法运行端/Runner 维护者**，  
我需要在启动时对 `vsd_phi_model_name_or_path`（若已配置）做与 Zero123 一致的本地路径存在性校验，  
以便在启用 VSD 时，若路径不存在可以在训练启动前给出明确错误并阻止作业失败。

## Acceptance Criteria

1. **路径校验触发条件**
   - Given `guidance_type == "vsd"` 且配置中 `vsd_phi_model_name_or_path` 非空  
   - When system/runner 执行依赖校验逻辑（如 `validate_local_only_dependencies` 或等效函数）  
   - Then `vsd_phi_model_name_or_path` 被纳入本地路径校验列表，且与 Zero123 相关路径使用同一条校验管线（相同错误格式与日志入口）。

2. **本地路径存在性校验**
   - Given `vsd_phi_model_name_or_path` 解析为本地路径（绝对路径或基于 `modelRoot` 的相对路径）  
   - When 校验执行  
   - Then 当路径存在时，校验通过且不改变现有 Zero123/SDS 流程；当路径不存在时：
     - 返回/抛出可被上层捕获的错误对象或结构化结果（例如包含字段：`key="vsd_phi_model_name_or_path"`, `reason="path_not_found"`, `path=<解析后的路径>`）
     - 在日志或 UI 可用信息中包含清晰提示（含具体路径与建议的 Model Hub 下载动作）。

3. **与现有 Zero123 校验逻辑对齐**
   - Given 项目中已有 Zero123 相关路径校验逻辑（如 run 脚本中的 getter 列表或 runner 中的 resolve 逻辑）  
   - When 为 VSD 增加 `vsd_phi_model_name_or_path` 校验  
   - Then 新增逻辑遵循与 Zero123 相同的调用链与扩展点（例如复用相同的依赖描述结构、同一解析函数），避免出现「VSD 校验绕过统一入口」的特例代码。

4. **对非 VSD 模式零影响**
   - Given `guidance_type != "vsd"` 或 `vsd_phi_model_name_or_path` 为空/未配置  
   - When 训练/推理作业启动  
   - Then 不触发任何与 VSD 相关的额外校验；现有 SDS/Zero123 流程与错误行为完全保持不变。

5. **单元测试或集成测试覆盖**
   - Given 有针对依赖解析/校验模块的测试框架（pytest 等）  
   - When 为 `vsd_phi_model_name_or_path` 增加校验逻辑  
   - Then 至少包含以下场景的自动化测试：
     - 路径存在 → 校验通过且不产生额外告警
     - 路径不存在 → 返回/抛出预期错误，错误信息中包含配置 key 与解析后的路径
     - guidance_type 非 VSD → 不触发校验

## Tasks / Subtasks

- [x] 梳理并定位现有 Zero123/SD 本地路径校验实现（如 `validate_local_only_dependencies`、依赖描述结构、解析函数）
  - [x] 提炼/确认可复用的依赖描述与校验管线入口（避免为 VSD 写平行管线）
- [x] 将 `vsd_phi_model_name_or_path` 挂接到统一依赖描述与校验流程中
  - [x] 支持绝对路径与基于 `modelRoot` 的相对路径解析（与 Zero123 一致）
  - [x] 在路径不存在时返回结构化错误（key、原因、路径），并确保上层能将其转化为清晰的人类可读提示
- [x] 确认对非 VSD 模式零影响
  - [x] 针对 `guidance_type != "vsd"` 或未配置 `vsd_phi_model_name_or_path` 的场景，验证不会触发额外校验调用
- [x] 编写或更新测试
  - [x] 为路径存在/不存在、VSD/非 VSD 组合添加自动化测试用例
  - [x] 如有 CLI/runner 端到端路径，可添加最小端到端测试校验错误信息与退出码
- [x] 更新相关文档/注释
  - [x] 在 FR/epic 或开发文档中简要说明 VSD 路径校验行为及与 Model Hub 下载的关系（选填）

## Dev Notes

- **实现位置候选**
  - 优先在现有 Zero123/SD 本地依赖校验模块或统一依赖描述表中扩展一项 `vsd_phi_model_name_or_path`，保持与 Zero123 一致的解析与错误处理路径。
  - 如当前校验逻辑集中在 `run.py` 或某个 runner/validator 模块（如 `validate_local_only_dependencies`），应在此处追加 VSD 相关条目，而非在算法内部零散校验路径。
- **路径解析约束**
  - 路径解析应与项目已有模型路径解析逻辑对齐，例如：基于 `modelRoot` 的相对路径解析、支持 Windows 路径分隔符、避免依赖当前工作目录。
  - 避免在校验逻辑中引入额外外部依赖，仅使用 `pathlib.Path` 与标准库。
- **错误处理与 UX**
  - 错误信息需要对用户友好，明确说明「VSD φ 模型路径不存在」、指向具体路径，并建议通过 Model Hub 下载相应模型。
  - 在保持算法层清洁的前提下，为 UI 或 CLI 预留可识别的错误 code/字段，便于上层展示。

### 项目结构与架构对齐

- 遵循 `project-context.md` 中关于路径与依赖的统一约定：
  - 使用 `pathlib.Path` 处理路径，不使用字符串拼接或 shell 命令。
  - 依赖解析与校验集中在 runner/worker 或独立服务层，算法核心代码保持纯算法逻辑。
- 若需要新增辅助函数或模块，优先放在现有的依赖解析/校验模块旁，保持目录结构一致，避免在无关模块中引入 VSD 专用逻辑。

### References

- VSD Epic & Story 3.3 要求：`_bmad-output/planning-artifacts/epics.md` 中 **Epic 3 / Story 3.3** 段落（System 集成、配置与路径校验）。
- 项目通用约定与技术栈：`_bmad-output/project-context.md`。

## Dev Agent Record

### Agent Model Used

- Claude Opus 4.6 (via bmad-dev-story skill)

### Debug Log References

- **文件路径**: `application/Scripts/algorithm/DS3D/run.py`
- **核心函数**: `DS3DAlgorithm.validate_local_only_dependencies()` (lines 58-98)
- **关键逻辑**:
  - `_looksLikeRepoId(raw)` (lines 59-66): 判断是否为 HF repo id；含 `\\`（Windows）或 `/`（Unix 绝对路径）则返回 False，不走 repo 跳过逻辑
  - `_validate_path(value, name)` (lines 66-74): 核心校验函数，调用 `Path.expanduser().exists()`
  - VSD 扩展 (lines 82-91): `guidance_type == "vsd"` 时将 `vsd_phi_model_name_or_path` 追加到校验列表
- **错误格式**: `本地模型路径不存在：{name}={p.resolve()}` — 包含配置 key 与 resolve 后路径

### Completion Notes List

- ✅ **VSD 校验已集成**: `run.py` 中 `validate_local_only_dependencies` 已在 lines 82-91 追加 VSD phi 路径校验，复用与 Zero123 完全相同的 `_validate_path` 辅助函数和错误格式
- ✅ **Bug Fix**: 发现 `_looksLikeRepoId` 原有实现会将 Unix 绝对路径（如 `/foo/bar`）误判为 HF repo id（2 parts = org/name 格式）。修复：在判断中加入 `if raw.startswith("/"): return False`
- ✅ **13 个自动化测试**: 新增 `tests/test_vsd_path_validation.py`，覆盖所有 AC 场景：路径存在/不存在/空/null/HF repo id/大小写/相对路径/非 VSD 模式零影响
- ✅ **非 VSD 零影响**: `guidance_type != "vsd"` 或 `vsd_phi_model_name_or_path` 为空/None 时，校验流程完全不变
- ✅ **Runner 集成测试**: 新增 `tests/test_runner_path_validation.py`，7 个测试用例覆盖 runner 层的 `resolveGuidanceModelOverrides` VSD phi 路径校验（无需完整 DS3D 环境），包括路径存在/不存在/相对路径解析/非 VSD 模式零影响/CLI 退出码验证

### File List

- `application/Scripts/algorithm/DS3D/run.py` — 修复 `_looksLikeRepoId`（追加 Unix 绝对路径排除）；VSD 校验逻辑已存在（lines 82-91 未改动）
- `application/Scripts/algorithm/DS3D/tests/test_vsd_path_validation.py` — 新增测试文件，13 个测试用例覆盖全部 AC
- `application/Scripts/algorithm/DS3D/tests/test_runner_path_validation.py` — 新增 runner 集成测试，7 个测试用例覆盖 CLI/runner 路径校验

### Change Log

- **2026-03-18**: Story 3.3 实现完成。修复 `_looksLikeRepoId` 将 Unix 绝对路径误判为 repo id 的 bug；新增 13 个单元测试覆盖 VSD 路径校验全部 AC 场景。
- **2026-03-20**: 补充 runner 集成测试（7 个用例），验证 CLI/worker_main 路径校验行为与退出码逻辑，完成全部子任务。

