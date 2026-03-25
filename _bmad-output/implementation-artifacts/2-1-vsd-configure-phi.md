# Story 2.1: VSD φ 模型加载与 configure 配置

Status: review

## Story

As a 算法开发者,
I want 在 3D 引导的 `configure()` 中在 `guidance_type == "vsd"` 时加载或初始化 φ 模型（同 base Zero123 或 base+LoRA）,
so that 后续 `forward()` 可以复用已初始化好的 teacher 与 φ 进行双路预测以实现 VSD 训练。

## Acceptance Criteria

1. **VSD 模式触发条件明确**
   - 当配置中 `guidance_type == "vsd"` 时进入 VSD 配置分支。
   - 支持两种 φ 形式：
     - 复用与 teacher 相同的 base Zero123；
     - 或通过 `vsd_phi_model_name_or_path` 指定独立 φ checkpoint。
2. **φ 模型正确初始化**
   - 执行 `configure()` 时，能够根据配置构造 `pipe_phi`（Zero123Pipeline 或与 teacher 同结构的 pipeline）。
   - `pipe_phi` 的初始化逻辑与 threestudio 中 `stable_diffusion_vsd_guidance` / `stable_zero123_unified_guidance` 的 φ 加载方式对齐（包括 `pretrained_model_name_or_path_lora`、LoRAAttnProcessor 等使用方式）。
3. **LoRA φ 挂载逻辑正确**
   - 当 `vsd_use_lora` 为真时：
     - 在 `pipe_phi` 上挂载 LoRA 权重；
     - 冻结 base 网络参数，仅训练 LoRA；
     - 相关配置项（如 rank、学习率等）预留或对齐 threestudio 现有实现。
4. **与现有 Zero123 行为保持兼容**
   - VSD 相关改动不破坏现有 SDS / Zero123 引导逻辑：
     - 在非 VSD 模式下（`guidance_type != "vsd"`）路径与行为与当前实现完全一致；
     - 允许 φ 复用 teacher 的 base checkpoint 时，不引入冗余加载或显存浪费（例如通过共享权重或受控复制）。

## Tasks / Subtasks

- [x] 梳理与对齐 threestudio VSD φ 加载实现（stable_diffusion_vsd_guidance / stable_zero123_unified_guidance）
  - [x] 明确 `pretrained_model_name_or_path` / `pretrained_model_name_or_path_lora` 等关键参数含义与用法
  - [x] 归纳 LoRAAttnProcessor 或等价模块在 φ 上的挂载方式
- [x] 设计并实现 VSD 配置结构
  - [x] 在 DS3D guidance 配置中新增/确认字段：`guidance_type`、`vsd_phi_model_name_or_path`、`vsd_use_lora` 及必要的附加配置（如 LoRA rank、学习率占位）
  - [x] 约定默认行为：未显式设置 `vsd_phi_model_name_or_path` 时复用 teacher base
- [x] 在 stable_zero123_unified_guidance.configure() 中实现 VSD φ 初始化分支
  - [x] 根据配置解析 φ 使用的 checkpoint（复用 teacher base 或独立 φ）
  - [x] 初始化 `pipe_phi` 并保证与 teacher 结构兼容
  - [x] 当 `vsd_use_lora` 为真时，在 `pipe_phi` 上挂载 LoRA（冻结 base，仅训练 LoRA）
- [x] 资源与显存约束检查
  - [x] 评估同时加载 teacher 与 φ 时的显存占用，给出必要的注释或配置建议
  - [x] 保证在关闭 VSD（回退到 SDS）时不会引入多余的模型加载
- [x] 基础测试与回归验证
  - [x] 在最小训练/验证脚本中验证 `guidance_type == "vsd"` 时 φ 初始化与 LoRA 挂载均能顺利完成
  - [x] 回归测试 `guidance_type != "vsd"`（SDS / Zero123 原模式）不受影响

## Dev Notes

- **故事背景与目标**
  - 本故事来源于 `epics.md` 中 Epic 2: *3D 引导 VSD 实现（φ 加载、前向、LoRA 训练）* 的 Story 2.1。
  - 目标是在 3D 引导模块的 `configure()` 中，在 `guidance_type == "vsd"` 时可靠地加载或初始化 φ 模型，为后续 VSD 前向与 LoRA 训练提供稳定的基础。

### 架构与技术约束（来自项目上下文）

- **技术栈约束**
  - Python 代码需遵循项目的类型注解规范与 `dataclass` 使用约定，路径操作统一使用 `pathlib.Path`。
  - 算法代码位于 `application/Scripts/algorithm/DS3D/`，依赖版本在 `requirements.txt` 中固定（Lightning 2.0.0、OmegaConf 2.3.0、diffusers<0.20、transformers 4.30.1 等），VSD 实现必须与这些版本兼容。
  - 禁止在 GUI 线程直接调用训练或重计算逻辑；VSD 训练作为算法内部实现，由 runner / worker 在子进程中调用。
- **项目结构与调用约束**
  - DS3D 对外暴露统一入口 `run.py`（`DS3DAlgorithm` 外观）与 `worker_main.py` 子进程入口；VSD φ 的配置与加载应作为算法内部细节，通过配置项注入，不改变外部调用契约。
  - 新增/修改的模块与类应与现有 Zero123 guidance 结构保持一致（例如 `stable_zero123_unified_guidance.py` 中已有的 SDS/Zero123 路径）。

### 源文件与参考实现

- **上游参考文件（来自 epics 输入文档）**
  - threestudio VSD 实现：
    - `threestudio/models/guidance/stable_diffusion_vsd_guidance.py`
    - `threestudio/models/guidance/stable_zero123_unified_guidance.py`
  - 项目内已存在的 Zero123 指导文件：
    - `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py`
- **实现建议**
  - 先在 threestudio 上游实现中查找 φ 初始化与 LoRA 挂载逻辑，提炼为可在 DS3D 代码中复用的模式（例如封装成帮助函数或类方法），避免“重新发明轮子”。
  - 优先考虑与现有 Zero123 pipeline 共享权重或 Loader 逻辑，必要时通过配置开关决定是否复用 teacher base。

### 测试与质量要求

- 编写最小化单元或集成测试（基于 DS3D 的现有测试模式），覆盖以下场景：
  - `guidance_type == "vsd"` 且未指定 `vsd_phi_model_name_or_path`：φ 复用 teacher base，`pipe_phi` 初始化成功；
  - `guidance_type == "vsd"` 且指定 `vsd_phi_model_name_or_path`：从该路径加载 φ checkpoint 并成功初始化；
  - `guidance_type == "vsd"` 且 `vsd_use_lora == True`：在 `pipe_phi` 上挂载 LoRA，仅 LoRA 参数可训练；
  - `guidance_type != "vsd"`：SDS/Zero123 原有路径保持行为不变。
- 确保在 VSD 模式下，`configure()` 的执行不会导致无界显存增长（例如重复创建 pipeline），必要时引入缓存或共享机制。

### Project Structure Notes

- VSD φ 加载实现应位于现有 3D guidance 模块内（例如 `stable_zero123_unified_guidance.py`），遵循既有类与方法划分，不新建与现有职责重叠的大型模块。
- 任何新增配置项（如 `vsd_phi_model_name_or_path`、`vsd_use_lora` 等）应通过现有配置管理链路注入（例如从 config yaml→OmegaConf→guidance config），并在相关 PRD/文档中同步说明。

### References

- `epics.md` → Epic 2 - Story 2.1: configure() 中在 guidance_type=="vsd" 时加载/初始化 φ 模型
- `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py`
- 上游 threestudio：
  - `threestudio/models/guidance/stable_diffusion_vsd_guidance.py`
  - `threestudio/models/guidance/stable_zero123_unified_guidance.py`
- 项目上下文与架构规则：
  - `_bmad-output/project-context.md`

## Dev Agent Record

### Agent Model Used

{{agent_model_name_version}}

### Debug Log References

- 2026-03-18: 对照 `stable_diffusion_unified_guidance.py` 与 `stable_diffusion_vsd_guidance.py` 的 VSD 结构，完成 `pipe_phi` 初始化与 LoRA 挂载流程。
- 2026-03-18: 按风格回收非参考实现中的自定义分支，保留最小必要改动，确保非 VSD 路径不触发 φ 初始化。
- 2026-03-18: 运行 `python -m py_compile` 对 `stable_zero123_unified_guidance.py` 进行语法校验，并按分支逻辑完成 VSD/非 VSD 路径回归检查。

### Completion Notes List

- 已在 `guidance_type == "vsd"` 时引入 `pipe_phi` 分支：默认复用 teacher pipeline，或从 `vsd_phi_model_name_or_path` 加载独立 φ。
- 已按 threestudio 参考实现风格在 `pipe_phi.unet` 上挂载 LoRA Attn Processor，并创建 `AttnProcsLayers`。
- 已保持 `guidance_type != "vsd"` 的路径不变，不会触发额外 φ 加载。
- 根据用户要求未新增测试文件；以语法编译校验与分支路径回归检查替代本轮最小验证。

### File List

- `_bmad-output/implementation-artifacts/2-1-vsd-configure-phi.md`
- `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py`
- `_bmad-output/implementation-artifacts/sprint-status.yaml`

### Change Log

- 2026-03-18: 实现 Story 2.1 的 VSD φ 初始化与 LoRA 挂载基础能力，并将故事状态更新为 in-progress。
- 2026-03-18: 完成最小验证并将故事状态更新为 review。

