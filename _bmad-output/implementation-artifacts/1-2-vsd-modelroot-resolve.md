---
story_id: "1.2"
story_key: "1-2-vsd-modelroot-resolve"
epic_num: 1
story_num: 2
story_title: "运行时从 modelRoot 解析 VSD/φ 路径并注入配置"
status: review
owner: "ChinaJoy"
created_at: "2026-03-17"
---

# Story 1.2：运行时从 modelRoot 解析 VSD/φ 路径并注入配置

## Story（用户故事）

作为**算法运行端**，  
我需要在启动 DS3D 时根据 `modelRoot` 与算法依赖解析出 VSD 所用路径（与 Zero123/SD15 一致），  
以便 guidance 使用本地路径加载 VSD 所需模型，不触发在线下载，且与现有 SDS 流程保持兼容。

## Acceptance Criteria（验收标准）

1. **本地路径解析与覆盖**
   - Given 用户已通过 Model Hub 将 VSD 所需模型下载到 `modelRoot` 下约定子目录（如 `zero123` 或 `vsd_phi`），且这些目录在 `application/RawAssets/config/model_catalog.json` 中有对应条目；
   - When runner / `run.py` 构建训练配置时；
   - Then 会基于 `modelRoot` 与模型依赖 id 解析出以下本地路径（绝对路径或相对 `modelRoot` 可解析路径），并写入配置：
     - `guidance_3d.pretrained_model_name_or_path`
     - （若配置启用）`guidance_3d.vsd_phi_model_name_or_path`；
   - And 所有解析逻辑与现有 SDS/Zero123 的本地路径解析方式保持一致（包括别名、子目录布局、revision 固定等）。

2. **与现有 SDS 流程兼容**
   - Given 现有仅 SDS / Zero123 的配置与流程（未启用 VSD）；
   - When 运行旧有任务（`guidance_type != "vsd"` 或未配置 `vsd_*` 字段）；
   - Then 本 Story 做的改动不会改变现有 `pretrained_model_name_or_path` 的解析结果，也不会更改当前 SDS 的行为；
   - And 代码路径中通过清晰的条件（如 `guidance_type == "vsd"` 或存在 VSD 相关依赖 id）来启用 VSD 解析逻辑。

3. **错误处理与校验**
   - Given 用户在 UI 或配置中选择了 `guidance_type: "vsd"`，并为 VSD 相关依赖配置了 id；
   - When 解析出的本地路径不存在或对应目录缺失；
   - Then 在与 `zero123` / `sd15` 一致的校验流程中，将该依赖纳入「本地路径存在性校验」：
     - 在 `run.py` 或 `ds3d_api.runner` 中的本地依赖校验逻辑里加入 VSD 相关项；
     - 缺失时返回明确的错误信息（包含依赖 id、期望路径前缀、`modelRoot` 等），并阻止任务继续训练；
   - And 不触发任何在线下载行为。

4. **与 Model Hub 集成**
   - Given `model_catalog.json` 中已为 VSD 添加条目（由 Story 1.1 完成）；
   - When 用户在 Model Hub 中勾选/下载 VSD 模型；
   - Then 本 Story 使用与 Zero123 相同的依赖解析机制，将 VSD 相关 id 映射到 `modelRoot` 下的具体目录；
   - And 运行时不需要额外的手写路径配置（默认情况下），仅在高级用例下允许通过 `vsd_phi_model_name_or_path` 等字段覆盖。

## Tasks / Subtasks（实现拆分）

- [x] **Task 1：梳理并复用现有模型路径解析逻辑**
  - [x] 在 `application/Scripts/algorithm/DS3D/run.py` 与 `application/Scripts/algorithm/DS3D/ds3d_api/runner.py` 中梳理当前用于 SD/Zero123 的本地路径解析与依赖校验逻辑（包括 `resolveDependencyDir`、本地-only 校验等函数或工具）。
  - [x] 找出现有对 `modelRoot`、模型依赖 id、`model_catalog.json` 的使用位置，形成清晰的数据流（`JobRequest` → runner → threestudio config）。
  - [x] 设计 VSD 依赖解析的扩展点：以「增加新依赖类型」为目标，而不是「写一套平行的新逻辑」。

- [x] **Task 2：为 VSD 添加依赖解析（模型路径解析与注入）**
  - [x] 在依赖解析集中位置（如 `runner` 中负责组装 `AlgorithmConfig` 或 threestudio config 的模块）增加 VSD 相关依赖类型/分支：
    - 解析用于 teacher 的 base 模型（通常与 Zero123 共用）；
    - 解析用于 φ 的模型目录（可以是单独 id，也可以与 base 共享）；
  - [x] 将解析结果注入 config：
    - `guidance_3d.pretrained_model_name_or_path`：用于 teacher；
    - `guidance_3d.vsd_phi_model_name_or_path`：用于 φ（当有单独 id 或覆盖字段时）。
  - [x] 确保上述注入逻辑复用既有 helper（如「根据依赖 id 与 `modelRoot` 拼路径」的工具），不在本 Story 内新建一套硬编码路径。

- [x] **Task 3：将 VSD 依赖纳入本地-only 校验**
  - [x] 在当前负责本地依赖校验的路径（如 `run.py` 中的验证函数或 `runner` 中的校验列表）加入 VSD 相关依赖：
    - 使用与 `zero123` / `sd15` 一致的接口和错误格式；
    - 明确指出缺失依赖的 id 与期望目录；
  - [x] 确保开启 `guidance_type: "vsd"` 时，这些校验必定执行；未启用 VSD 时，不会额外增加校验开销。

- [x] **Task 4：与 Model Hub/配置对齐**
  - [x] 与 Story 1.1 定义好的 VSD 模型 catalog 条目对齐字段名称（id、目录结构、revision 等）；
  - [x] 在需要的地方（如 runner 构造 `JobRequest` 或 config）引用这些 id，而不是硬编码路径字符串；
  - [x] 若存在高级覆盖字段（如 `vsd_phi_model_name_or_path`），明确优先级：显式路径覆盖 catalog 推导路径，但仍要求在本地、且走统一校验。

## Dev Notes（开发说明与约束）

### 1. 与 Epic 1 其他 Story 的关系

- Story 1.1「在 model_catalog 中登记 VSD 所需模型」负责在 `model_catalog.json` 中新增 VSD 相关条目（id、hfRepoId、hfRevision 等），本 Story 1.2 在其之上工作，**只消费已存在的 catalog 信息**，不再改动 catalog 结构。
- 本 Story 不直接负责 UI/Model Hub 交互逻辑，但需要与 Model Hub 输出的「已下载目录结构」约定保持一致（目录名、别名规则等）。
- 后续 Epic 2 / Epic 3 的 VSD 前向、loss 选择等 Story 会依赖本 Story 提供的本地路径，保证算法部分只关心「拿到的路径是本地且合法」，不关心如何解析。

### 2. 代码结构与放置位置

- **推荐修改位置：**
  - `application/Scripts/algorithm/DS3D/ds3d_api/runner.py`：组装 DS3D 任务配置、解析模型依赖与 `modelRoot` 的集中入口；
  - `application/Scripts/algorithm/DS3D/run.py`：进程级入口与本地依赖校验逻辑；
  - 必要时，可在 `application/Scripts/algorithm/DS3D/` 下新增一个小型 `dependencies.py` 或类似模块，专门封装「根据依赖 id + modelRoot 解析本地路径」的通用函数（复用 SDS/Zero123 与 VSD）。

- **禁止做法：**
  - 不在零散调用点硬编码 VSD 目录名或相对路径（例如直接拼接 `"vsd_phi"` 字符串）；
  - 不在本 Story 内写死 HF repo id、revision 等信息——这些应由 Story 1.1 的 catalog 条目定义；
  - 不在算法核心（threestudio 模块）中引入对 `modelRoot` 或文件系统的直接依赖，路径应在 runner 层解析完毕后以 config 字段形式注入。

### 3. 与项目通用规则 / 架构约束的对齐

- 遵循 `project-context.md` 中关于「配置与路径」的规则：
  - 路径统一使用 `pathlib.Path` 进行拼接与校验（`resolve()`, `exists()` 等），不依赖 `os.chdir` 或相对路径假设；
  - 与 HuggingFace 相关环境变量/缓存位置仍由 `shared/app_config.py` 的 `applyHuggingFaceEnv` 控制，本 Story 不新增环境变量副作用；
  - 所有「外部资源」（HF 仓库、模型权重）在运行时一律以本地路径形式出现，禁止在 VSD 场景中隐式触发在线下载。
- 算法层仍然保持与 UI 的解耦：本 Story 只在 DS3D 算法子目录内工作，不引入 PyQt 依赖，也不直接访问 Model Hub UI 组件。

### 4. 错误处理与可观测性

- 缺失 VSD 依赖或路径非法时：
  - 使用与 Zero123/SD15 相同的错误类型与上报路径（JSONL 事件或抛出异常，由上层捕获）；
  - 错误消息中务必包含：
    - 依赖 id（如 `vsd_phi_zero123_lora`）；
    - 期望的 `modelRoot`；
    - 解析出的目标路径（如果是不存在的路径，也要显式打印），便于用户排查。
- 不在错误路径上尝试「自动降级到在线下载」；如果 VSD 依赖不存在，应尽早失败并让用户通过 Model Hub 下载。

### 5. 与后续 Story 的接口协同

- 本 Story 输出的 config 字段（尤其是 `guidance_3d.pretrained_model_name_or_path` 与 `guidance_3d.vsd_phi_model_name_or_path`）应当：
  - 与 Epic 2 中 VSD 前向与 LoRA 训练 Story（2.1/2.2/2.3）期望的字段名称完全一致；
  - 若后续 Story 需要额外字段（如 `vsd_use_lora`、`vsd_phi_local_dir` 等），优先在 config 层约定，再下传到 threestudio；
  - 避免在多个 Story 中各自用不同字段名指代同一含义。

## Project Structure Notes（项目结构与文件约定）

- DS3D 算法相关代码集中在：
  - `application/Scripts/algorithm/DS3D/`：包含 `run.py`、`ds3d_api/runner.py`、`worker_main.py` 等入口及封装；
  - `application/Scripts/algorithm/DS3D/threestudio/...`：下游 threestudio 模型与 guidance 实现。
- 配置与模型 catalog：
  - `application/RawAssets/config/model_catalog.json`：统一登记各算法/模型依赖（含 VSD）；
  - Model Hub UI 与存储服务负责根据 catalog 把模型下载到 `modelRoot` 下的约定目录，本 Story 不更改该下载流程，只消费结果。
- 所有新代码应遵循项目的通用规范（见 `.cursor/rules/general.mdc` 与 `.cursor/rules/pyqt.mdc`），包括：
  - 模块化、单一职责；
  - 尽量可测试的纯函数/小类，避免将逻辑塞入顶层脚本。

## References（来源与交叉引用）

- 业务与需求来源：
  - `_bmad-output/planning-artifacts/epics.md` → **Epic 1: VSD 模型预下载与目录解析** → **Story 1.2**。
  - `_bmad-output/planning-artifacts/vsd-adoption-feasibility.md`：VSD 引入的整体可行性与 FR 映射，特别是 FR6/FR7。
- 架构与调用链参考：
  - `_bmad-output/planning-artifacts/algorithm-refactor-epics.md`：DS3D 调用链、runner/worker 结构、进程/事件/预览设计。
  - `_bmad-output/project-context.md`：项目通用规则（路径、依赖管理、QProcess/QThread 使用、HuggingFace 环境等）。
- 源码参考（阅读，不在本 Story 内重构）：
  - `application/Scripts/algorithm/DS3D/ds3d_api/runner.py`
  - `application/Scripts/algorithm/DS3D/run.py`
  - `application/Scripts/model_hub/services/ds3d_job_runner.py`
  - threestudio VSD 相关实现（见 `epics.md` 中列出的外部路径），用于理解依赖字段与训练流程，但不在本 Story 中直接修改。

## Dev Agent Record（留给后续 dev-story / code-review）

### Agent Model Used

GPT-5.1（Cursor / BMAD create-story）

### Debug Log References

- 本 Story 不包含运行日志，仅定义需求与开发约束。实现时请在 runner 层必要位置打印（或通过事件上报）关键解析结果，便于后续排查：
  - 解析到的 VSD 相关依赖 id 列表；
  - 对每个依赖推导出的本地路径；
  - 失败时的详细错误上下文（不包含敏感信息）。
- 2026-03-17：复核 `ds3d_api/runner.py` 的依赖解析流程，确认 `resolveGuidanceModelOverrides()` 已覆盖：
  - `ds3d_vsd_base` / `ds3d_vsd_phi` 的依赖 id 解析；
  - `guidance_3d.pretrained_model_name_or_path` 与 `guidance_3d.vsd_phi_model_name_or_path` 的注入；
  - 缺失本地路径时抛出包含 `dependency_id`、`modelRoot`、`expected_path` 的错误。
- 2026-03-17：复核 `run.py` 的 `validate_local_only_dependencies()`，确认 `guidance_type == "vsd"` 时会纳入 `vsd_phi_model_name_or_path` 校验分支。

### Completion Notes List

- Story 上下文已综合：
  - VSD 引入 Epic 文档（功能与 FR6/FR7）；
  - 算法底层重构 Epic 文档（runner/事件/预览架构）；
  - 项目级 `project-context` 规则（路径、依赖、HF 与安全约束）。
- 本 Story 重点约束「如何在 DS3D runner 层解析与注入 VSD 相关本地路径」，确保后续 VSD 实现可以在「完全本地、无隐式下载」的前提下稳定运行。
- 本次开发完成后，Story 1.2 的 AC 对应能力已在现有代码实现并对齐：
  - `modelRoot + dependency_id` 解析本地路径并写入 `guidance_3d` 配置；
  - VSD 场景下 teacher / phi 路径注入与本地存在性阻断；
  - 非 VSD 场景保持原 SDS/Zero123 路径行为不变。
- 按用户指令，本次未执行单元测试与回归测试，仅完成开发与文档状态更新。

### File List（预计会修改/新增的文件）

- 预计修改：
  - `application/Scripts/algorithm/DS3D/ds3d_api/runner.py`
  - `application/Scripts/algorithm/DS3D/run.py`
- 预计新增或扩展（可选）：
  - `application/Scripts/algorithm/DS3D/dependencies.py`（或同类模块，用于集中管理依赖解析逻辑）

### File List（实际变更文件）

- `_bmad-output/implementation-artifacts/1-2-vsd-modelroot-resolve.md`

## Change Log

- 2026-03-17：完成 Story 1.2 开发收尾，勾选全部 Tasks/Subtasks，补充实现核对记录与完成说明。

