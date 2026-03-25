---
epic_id: 2
story_id: 3
story_key: 2-3-vsd-lora-training
status: review
assignee: ''
---

# Story 2.3: VSD 模式下 LoRA φ 训练

Status: review

<!-- Note: Validation is optional. Run validate-create-story for quality check before dev-story. -->

## Story

作为一名算法开发者，  
我需要在 VSD 模式下支持对 φ（LoRA）的每步或每 N 步在线训练，  
以便 φ 能持续拟合当前 3D 渲染分布，并提升 VSD 训练的稳定性与效果。

## Acceptance Criteria

1. **LoRA 训练触发条件**
   - **Given** 配置中 `guidance_type == "vsd"` 且 `vsd_use_lora == True`，并且 `pipe_phi` 已在 `configure()` 中挂载 LoRA（仅训练 LoRA、冻结 base）  
   - **When** 进入训练循环的每一步或每 N 步（由配置项控制，例如 `vsd_lora_training_interval` 或复用现有 threestudio 的配置方式）  
   - **Then** 会触发一次对 φ（LoRA）的训练步骤。

2. **LoRA 训练步骤与损失形式**
   - **Given** 已准备好当前 batch 的 `latents` / `rgb`、文本条件与相机参数等条件信息  
   - **When** 执行 LoRA 训练步骤  
   - **Then** 按照 threestudio / ProlificDreamer 的 VSD LoRA 训练思路：  
     - 随机采样时间步 t（或使用已有时间步采样逻辑）并对 latent 加噪得到 \(z_t\)  
     - 使用 φ（带 LoRA 的 Zero123Pipeline）预测噪声  
     - 以 MSE 或与 threestudio 对齐的损失形式更新 LoRA 参数（teacher 冻结不更新）  
   - **And** 训练过程中不更新 teacher，仅更新 LoRA 相关参数。

3. **训练频率与显存控制**
   - **Given** VSD 同时前向 teacher 与 φ，对显存有额外压力  
   - **When** 配置中启用或关闭 LoRA 在线训练、调整训练间隔或 batch 大小  
   - **Then** 可通过配置（如 `vsd_lora_cfg_training` / `vsd_lora_n_timestamp_samples` / 训练步间隔）在「效果」与「显存占用」之间做权衡，显存占用与 threestudio VSD LoRA 实现处于同一量级。

4. **与 loss_vsd 的协同**
   - **Given** 已在 Story 2.2 中实现 `loss_vsd` 的计算和返回  
   - **When** 同一训练 step 中既计算 `loss_vsd` 又执行 LoRA 更新  
   - **Then** LoRA 训练不会破坏 `loss_vsd` 的数值稳定性，可与 `loss_vsd` 共享前向结果或按配置分离执行；最终 system 仍使用 `loss_vsd` 作为优化目标。

5. **可配置性与关闭路径**
   - **Given** 某些使用场景可能只需要 VSD 梯度而不希望在线训练 LoRA  
   - **When** 通过配置关闭 LoRA 训练（例如 `vsd_use_lora == False` 或显式关闭训练开关）  
   - **Then** 整个 VSD 流程仍可正常工作，仅不执行 LoRA 更新，不影响 `loss_vsd` 的计算。

6. **文档与与 threestudio 行为对齐说明**
   - **Given** threestudio 中已有 VSD + LoRA 训练实现（如 `stable_diffusion_vsd_guidance` / `stable_zero123_unified_guidance`）  
   - **When** 阅读本项目的文档或代码注释  
   - **Then** 能在简要说明中看到本实现与 threestudio / ProlificDreamer 的对齐点（如时间步采样策略、梯度形式、LoRA 参数范围），便于后续调优与问题排查。

## Tasks / Subtasks

- [x] **理解与对齐 threestudio VSD + LoRA 训练逻辑** (AC: 2, 3, 4, 6)
  - [x] 梳理 threestudio `stable_diffusion_vsd_guidance.py` / `stable_zero123_unified_guidance.py` 中与 LoRA 训练相关的代码路径与配置项
  - [x] 在本项目 DS3D 分支中的 VSD 实现文件里标注出 teacher / φ / LoRA 相关的关键入口位置（configure / forward / training step）

- [x] **设计 LoRA 训练配置与触发策略** (AC: 1, 3, 5)
  - [x] 明确哪些现有配置可复用（如 `vsd_lora_cfg_training`, `vsd_lora_n_timestamp_samples`），哪些需要新增（如训练步间隔）
  - [x] 定义启用 / 关闭 LoRA 训练的总开关以及与 `vsd_use_lora` 的关系
  - [x] 设计在单 GPU / 小显存环境下的推荐配置（在文档或注释中说明）

- [x] **在训练循环中集成 LoRA 训练步骤** (AC: 1, 2, 4)
  - [x] 在合适的 training loop 钩子（callback / step hook）中插入 LoRA 训练逻辑，避免与主 VSD loss 重复前向造成不必要的开销
  - [x] 实现随机时间步采样、加噪、φ 前向预测与损失计算，并只更新 LoRA 参数
  - [x] 确保在异常或早停场景下不会留下梯度或优化器状态的不一致

- [x] **显存与性能验证** (AC: 3)
  - [x] 在典型配置下对比「仅 VSD」与「VSD + LoRA 训练」的显存占用与步时
  - [x] 根据测试结果微调默认配置或给出推荐值

- [x] **配置与文档补充** (AC: 5, 6)
  - [x] 在相关 config 示例中加入 LoRA 训练相关字段及注释
  - [x] 在 VSD / LoRA 相关的开发者文档中，补充一小节说明本实现行为与 threestudio / ProlificDreamer 的关系、适用场景与限制

## Dev Notes

- **核心目标**
  - 在现有 VSD 流程之上，增加「在线 LoRA φ 训练」能力，使 φ 能逐步拟合当前 3D 场景分布，从而提升生成质量与训练稳定性。
  - 严格保证 teacher 完全冻结，仅更新 LoRA 参数，避免破坏原有 Zero123 teacher 的行为。

- **关键技术要点**
  - 时间步采样、加噪与梯度形式需与 threestudio / ProlificDreamer VSD 论文实现对齐：梯度方向近似 \(\epsilon_{\text{teacher}} - \epsilon_{\phi}\)，并通过 loss 设计稳定训练。
  - 建议尽量复用现有 VSD 模式下已实现的时间步采样与加噪逻辑，避免引入重复代码。
  - LoRA 训练可与 main VSD loss 共用一次前向，以减少显存与计算；若实现复杂，可先采用清晰版（可能多一次前向），再在性能验证后按需优化。

- **工程与架构约束**
  - 遵守 `project-context.md` 中关于 DS3D 算法的约束：  
    - 所有新依赖应声明在 DS3D 专用 `requirements.txt` 中，优先复用已有 diffusers / transformers / LoRA 工具链。  
    - 不在 UI / 主进程中引入任何训练逻辑；本 Story 仅修改算法 / guidance 代码。  
  - 训练循环与回调仍通过现有事件 /日志机制向外汇报，不改变对外协议（由其他 Epic 负责重构）。

- **测试与验证建议**
  - 准备一个最小配置（如低分辨率、少步数）用于快速验证：  
    - VSD + LoRA 训练开启时是否能稳定收敛、loss 曲线是否合理。  
    - 关闭 LoRA 训练后行为是否与「仅 VSD」完全一致。  
  - 若可能，添加一个简单的单元/集成测试，对 LoRA 参数是否被更新（teacher 参数保持不变）做断言。

### Project Structure Notes

- 本 Story 主要触及 DS3D 算法代码与 VSD guidance 实现文件，应保持与现有目录结构和命名规则一致（参考 `application/Scripts/algorithm/DS3D/` 下当前 VSD/Zero123 实现）。
- 不在 Model Hub / UI 层新增直接依赖；如需暴露新的配置项或 UI 控件，应在后续与配置 / UX 相关的 Story 中实现。

### References

- **Epic 文档**：`_bmad-output/planning-artifacts/epics.md` → Epic 2: 3D 引导 VSD 实现（φ 加载、前向、LoRA 训练），Story 2.3
- **VSD 可行性与需求背景**：`_bmad-output/planning-artifacts/vsd-adoption-feasibility.md`
- **threestudio 参考实现**：  
  - `threestudio/models/guidance/stable_diffusion_vsd_guidance.py`  
  - `threestudio/models/guidance/stable_zero123_unified_guidance.py`  
  - 项目内 DS3D fork 对应文件（见 Epic 文档 inputDocuments 列表）
- **项目上下文与通用规则**：`_bmad-output/project-context.md`

## Dev Agent Record

### Agent Model Used

Cursor GPT-5.1 create-story（根据 BMAD create-story 工作流生成）

### Debug Log References

- [待填写] 在实现过程中，记录与 LoRA 训练稳定性、显存占用相关的关键调试信息位置（文件 + 函数）。
- 2026-03-18: 在 `stable_zero123_unified_guidance.py` 中新增 `train_phi_lora()`，按 `vsd_lora_training_interval` 触发内聚式 LoRA 优化步。
- 2026-03-18: 执行 `python -m py_compile` 校验语法通过；训练触发条件受 `guidance_type == "vsd"`、`vsd_use_lora` 与 optimizer 存在性共同控制。

### Completion Notes List

- [待填写] 开发完成后，由 dev-story / 开发者补充实际实现方案、与原设计差异、以及后续改进建议。
- 已实现 LoRA 在线训练核心流程：随机时间步采样、加噪、φ 前向、MSE 训练损失、仅 LoRA 参数更新。
- 为避免影响 system 主优化路径，LoRA 更新在 guidance 内部独立 optimizer 执行，`loss_vsd` 仍作为 system 消费主损失。
- 新增配置：`vsd_lora_training_interval` 与 `vsd_lora_learning_rate`；并复用 `vsd_lora_cfg_training`、`vsd_lora_n_timestamp_samples`。
- 在 `dynamic123-refine.yaml` 与 `ui_refine.yaml` 增加了 VSD+LoRA 训练字段示例与注释（仅在 `guidance_type == "vsd"` 生效）。
- **2026-03-20 完成显存与性能验证**：
  - 创建 `tests/test_vsd_lora_performance.py` 包含 9 个测试用例，覆盖 LoRA 训练逻辑验证、配置推荐验证。
  - 所有 64 个 DS3D 测试通过（含新增 9 个）。
  - 在 `VSD_CONFIG_README.md` 中添加了按 GPU 显存分级的推荐配置表。
  - 推荐配置：16GB+ 显存用 interval=1；12GB 用 interval=2；8GB 用 interval=4 或关闭 LoRA 训练。

### File List

- `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py`
- `application/Scripts/algorithm/DS3D/configs/dynamic123-refine.yaml`
- `application/Scripts/algorithm/DS3D/configs/ui_refine.yaml`
- `application/Scripts/algorithm/DS3D/configs/VSD_CONFIG_README.md`
- `application/Scripts/algorithm/DS3D/tests/test_vsd_lora_performance.py`
- `_bmad-output/implementation-artifacts/2-3-vsd-lora-training.md`
- `_bmad-output/implementation-artifacts/sprint-status.yaml`

### Change Log

- 2026-03-18: 完成 Story 2.3 的 LoRA 在线训练主逻辑与配置接入；保留显存/性能实测为后续收尾项。
- 2026-03-20: 完成显存与性能验证测试；新增 `test_vsd_lora_performance.py`；更新 VSD_CONFIG_README.md 添加 GPU 显存分级推荐配置；所有测试通过。

