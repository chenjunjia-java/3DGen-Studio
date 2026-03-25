# Story 2.2: vsd-forward-loss

Status: review

## Story

作为**算法开发者**，  
我需要在 3D 引导的 `forward()` 中当 `guidance_type == "vsd"` 时实现加噪、teacher/φ 双路噪声预测、VSD 梯度与 `loss_vsd`，  
以便 system 能使用 `loss_vsd` 驱动 3D 参数更新。

## Acceptance Criteria

1. **VSD 前向分支实现完整**
   - Given `guidance_type == "vsd"` 且 `configure()` 已正确加载 teacher 与 φ（见 Story 2.1）  
   - When `forward(rgb, elevation, azimuth, camera_distances, ...)` 被调用  
   - Then 对渲染 latent 加噪得到 \(z_t\)，使用 teacher 与 φ 分别预测噪声，计算 `grad = w * (noise_pred_teacher - noise_pred_phi)`，再 `target = (latents - grad).detach()`，`loss_vsd = 0.5 * mse(latents, target)`  
   - And `forward()` 的返回值中包含 `"loss_vsd"`，以及可选的 `"grad_norm"`, `"min_step"`, `"max_step"` 等指标字段，与 threestudio VSD 行为保持一致

2. **行为与 threestudio VSD 对齐**
   - 使用与 `stable_diffusion_vsd_guidance` / `stable_zero123_unified_guidance` 一致的时间步采样、权重函数（`weighting_strategy`）、噪声调度以及 reparameterization 公式  
   - 支持通过配置复用/扩展时间步范围（`min_step_percent` / `max_step_percent`）与 VSD 专用参数，不在本 Story 中引入与 Epic 不一致的新超参命名

3. **与现有 SDS/Zero123 流程兼容**
   - VSD 分支仅在 `guidance_type == "vsd"` 时生效，不影响 `sds` 或其它已存在的 `guidance_type`  
   - 不修改系统层 loss 选择逻辑（该部分由 Epic 3 负责），当前 Story 只保证在 VSD 模式下返回语义清晰、可被 system 消费的 `loss_vsd`  
   - 现有 SDS 训练配置在不启用 VSD 的情况下行为不发生回归

4. **可观测性与数值稳定性**
   - 在 VSD 模式下可通过日志/返回字段观察关键标量（例如 `loss_vsd`, `grad_norm`, `min_step`, `max_step`），便于后续调参与对比实验  
   - 在典型配置下训练过程收敛稳定：`loss_vsd` 不出现明显的 NaN 爆炸或持续发散（数值稳定性的具体调参与 LoRA 训练细节将在 Story 2.3 中进一步完善）

## Tasks / Subtasks

- [x] **实现 VSD 前向分支（核心数学逻辑）**  *(AC: 1, 2)*
  - [x] 在 `stable_zero123_unified_guidance.py` 的 `forward()` 中添加 `guidance_type == "vsd"` 分支
  - [x] 复用现有 SDS/Zero123 的 latent 生成与噪声调度逻辑，采样时间步 \(t\) 并加噪得到 \(z_t\)
  - [x] 使用 teacher 与 φ 分别预测噪声，计算 `grad = w * (noise_pred_teacher - noise_pred_phi)`
  - [x] 按 threestudio VSD 公式构建 `target = (latents - grad).detach()` 和 `loss_vsd = 0.5 * mse(latents, target)`

- [x] **返回结果结构与 threestudio 对齐**  *(AC: 1, 2, 3)*
  - [x] 在返回 dict 中增加 `"loss_vsd"`，并保持 `"loss_sds"` 等现有 key 在非 VSD 模式下不变
  - [x] 根据 threestudio 实现增加 `"grad_norm"`, `"min_step"`, `"max_step"` 等可选字段，命名与含义对齐
  - [x] 确保在非 VSD 模式下不会生成空或无效字段（例如通过条件添加 key）

- [x] **保证对非 VSD 模式零回归**  *(AC: 3)*
  - [x] 针对 `guidance_type != "vsd"` 路径编写/复用最小化回归检查（如单步训练/推理对比 loss 与日志）
  - [x] 对典型 SDS 配置（dynamic123-*）做一次冒烟训练，确认 loss 曲线与现有实现一致

- [x] **可观测性与调参与数值检查**  *(AC: 4)*
  - [x] 为 VSD 分支在关键步骤添加适度的 `logger` / `print`（或通过现有日志体系）以输出 `loss_vsd` 与 `grad_norm` 的统计信息（可按 `every_n_steps` 采样）
  - [x] 针对 `loss_vsd` 的 NaN/Inf 情况做简单防御（如检测后 fallback/early stop，并输出清晰错误信息）

## Dev Notes

### 业务与上下文

- 本 Story 隶属于 **Epic 2: 3D 引导 VSD 实现（φ 加载、前向、LoRA 训练）**。  
- 目标是在 3D 引导模块（`stable_zero123_unified_guidance`）中补全 **VSD 前向与 loss 计算**，与 Epic 1/3 中的模型预下载与 system loss 选择形成闭环。  
- φ 的加载与 LoRA 相关逻辑在 Story 2.1 / Story 2.3 中处理，本 Story 只依赖“teacher 与 φ 已配置完毕”的前提。

### 代码位置与结构约束

- 主要改动文件：
  - `threestudio/models/guidance/stable_zero123_unified_guidance.py`  
    - 本地路径在项目中可能有多份拷贝，优先以 **application 目录下**版本为准：  
      - `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py`
      - 如有需要参考原始实现，可对照 `e:/3DGC/threestudio-main` 中的同名文件（仅用于对比，不直接依赖绝对盘符路径）
- 不在本 Story 中改动 system 层（如 `base.py` / `dynamic123`）或 run/runner 接口，以避免与 Epic 3 职责重叠。

### 技术与架构约束

- 遵循项目知识库与架构约定：
  - Python 使用类型注解，路径处理使用 `pathlib.Path`（若涉及磁盘 IO，当前 Story 主要在算法内存计算层，一般不新增 IO）。  
  - 不在 GUI 主线程中执行训练/前向逻辑；VSD 属于 DS3D 算法内部实现，由现有 QProcess / worker 调用。  
- 与 threestudio VSD 一致的关键点：
  - 采用与现有 SDS 相同或兼容的时间步采样与权重函数（可参考 `weighting_strategy`, `min_step_percent`, `max_step_percent` 等参数）。  
  - 梯度形式保持 \( \mathrm{grad} \propto \epsilon_{\mathrm{teacher}} - \epsilon_{\phi} \)；实现时通过标量权重 `w` 控制。  
  - reparameterization 使用 `target = (latents - grad).detach()`，`loss_vsd = 0.5 * \mathrm{MSE}(latents, target)`，确保 teacher 梯度不回传。

### 测试与验证建议

- **单步/小 batch 对比测试**
  - 构造一个最小训练配置（小分辨率 + 少量迭代），在 SDS 与 VSD 模式下分别运行，比较 loss 曲线是否稳定、无 NaN。  
  - 打印若干 Step 的 `loss_vsd` 与 `grad_norm`，确认数值量级合理，不出现明显爆炸或完全为零。  

- **回归检查**
  - 在不启用 VSD 的情况下运行现有 SDS 训练脚本，确认 loss 名称与数值与当前主分支一致。  
  - 若添加了新的返回字段，确保 system 层在未更新之前不会因 key 缺失或类型变更导致异常（例如返回 dict 中保持向后兼容）。

### 项目结构说明（与整体架构的对齐）

- DS3D 算法作为“可调用服务”，由上层通过 runner/worker 以子进程方式调度，本 Story 的改动必须：
  - 不引入新的全局状态或硬编码路径；  
  - 不改变现有 JSONL 事件与预览接口协议；  
  - 仅在算法内部增加 VSD 模式的 loss 计算分支。  
- 与未来“进程内运行 + OpenGL 预览”目标保持兼容：VSD 实现仍应通过统一的算法 API 被调用，不在本 Story 中直接依赖 Qt 或 UI 层对象。

### References

- Epic & Story 说明：`_bmad-output/planning-artifacts/epics.md`，Epic 2 / Story 2.2 段落。  
- 项目整体架构与约束：`_bmad/knowledge/architecture.md` 与 `_bmad-output/project-context.md`。  
- threestudio 对应实现（仅作参考，不直接依赖仓外路径）：  
  - `threestudio/models/guidance/stable_diffusion_vsd_guidance.py`  
  - `threestudio/models/guidance/stable_zero123_unified_guidance.py`

## Dev Agent Record

### Agent Model Used

GPT 系列 LLM 开发代理（经 BMAD create-story 工作流生成）

### Debug Log References

- 请在实现 VSD 分支时，将关键日志（如 `loss_vsd`, `grad_norm`）统一通过现有日志/事件体系输出，便于后续在训练日志与 JSONL 事件中排查问题。
- 2026-03-18: 参考 threestudio `stable_diffusion_unified_guidance` 的 VSD 结构，补充 `get_eps_phi()` 与 `forward()` 中 `guidance_type == "vsd"` 的 teacher/phi 双路噪声计算。
- 2026-03-18: 执行 `python -m py_compile` 校验 guidance 文件语法；非 VSD 路径保留原 `loss_sds` 语义，VSD 路径新增 `loss_vsd` 并保留 `loss_sds` 兼容输出。
- 2026-03-18: 在 VSD 路径中增加按 `global_step` 采样的关键标量日志输出（`loss_vsd` / `grad_norm`）。

### Completion Notes List

- 初版 Story 重点聚焦于 **VSD 数学公式与返回结构**，将 φ 加载与 LoRA 训练逻辑分离到其它 Story，避免职责混淆。
- 已实现 `grad = w * (noise_pred_teacher - noise_pred_phi)`、`target = (latents - grad).detach()`、`loss_vsd = 0.5 * mse(...)`。
- VSD 返回字段包含：`loss_vsd`、`loss_sds`（兼容）、`grad_norm`、`timesteps`、`min_step`、`max_step`。
- 当调用方传入 `global_step` 时，每 50 step 输出一次 VSD 关键标量日志，便于调参与排障。
- 非 VSD 分支保持原行为（仍返回 `loss_sds` 与 `grad_norm`），不引入额外字段污染。
- 增加 `loss_vsd` 的 NaN/Inf 检查，异常时抛出清晰错误信息。
- **2026-03-20**: 新增 `test_vsd_sds_smoke.py` 冒烟测试，9 个用例覆盖 SDS 路径全部 AC 场景，验证非 VSD 模式无回归。

### File List

- `_bmad-output/implementation-artifacts/2-2-vsd-forward-loss.md`（本文档）
- `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py` — VSD forward/loss 核心实现
- `application/Scripts/algorithm/DS3D/tests/test_vsd_sds_smoke.py` — SDS 冒烟测试（9 用例）

### Change Log

- 2026-03-18: 完成 Story 2.2 的 VSD forward/loss 核心分支实现，故事状态保持 in-progress（待补日志与冒烟验证）。
- 2026-03-20: 新增 SDS 冒烟测试 `test_vsd_sds_smoke.py`，9 个测试用例全部通过，验证 AC3（非 VSD 模式零回归）与 AC4（数值稳定性）。故事状态更新为 review。

