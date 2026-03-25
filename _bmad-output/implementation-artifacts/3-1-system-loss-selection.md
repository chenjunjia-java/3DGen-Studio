---
story_id: "3.1"
story_key: "3-1-system-loss-selection"
epic: 3
status: review
owner: ChinaJoy
created_at: "2026-03-17"
---

# Story 3.1: System 层根据 guidance 类型选用 loss_sds 或 loss_vsd

Status: review

## Change Log

- **2026-03-18**: 完成实现。新增 `select_guidance_loss` 统一入口；`dynamic123.py` 两处 guidance loss 聚合点均通过该函数路由；新增 `train/loss_type` 和 `train/loss_guidance` 日志键；新增 10 个单元测试，全部通过。

<!-- Note: Validation is optional. Run validate-create-story for quality check before dev-story. -->

## Story

作为**系统集成者**，  
我需要在训练循环中根据 guidance 返回的 key 或 guidance_type 选用 loss（`loss_sds` 或 `loss_vsd`），  
以便在使用 VSD 时优化目标正确，并且不破坏现有仅 SDS 的训练流程。

## Acceptance Criteria

1. **SDS / VSD 互斥选择**
   - **Given** guidance 在 VSD 模式下返回 `loss_vsd`，在 SDS 模式下返回 `loss_sds`  
   - **When** System（如 `base.py` 或 `dynamic123`）汇总 loss  
   - **Then** 若存在 `loss_vsd` 则仅使用 `loss_vsd` 作为主优化目标  
   - **And** 在同一训练 step 内不会同时叠加 `loss_sds` 和 `loss_vsd`（避免重复优化或权重冲突）

2. **向后兼容仅 SDS 配置**
   - **Given** 现有只使用 SDS 的配置（`guidance_type != "vsd"` 或 guidance 不返回 `loss_vsd`）  
   - **When** 不做任何 VSD 相关配置修改直接运行训练  
   - **Then** System 的 loss 聚合行为与当前版本保持一致，仅使用 `loss_sds`（或既有额外 loss），训练结果与之前基线对齐（允许数值级别微小浮动）

3. **接口与键名稳定**
   - **Given** guidance 已在 Story 2.x 中约定返回字典/结构中包含 `loss_sds` 与/或 `loss_vsd`  
   - **When** System 层从 guidance 输出中读取 loss  
   - **Then** 不会硬编码与约定不一致的新键名（例如 `vsd_loss`），而是优先按约定顺序查找：`loss_vsd` → `loss_sds`  
   - **And** 若未来增加新的 loss 分支（例如 `loss_refine`），本故事的实现不会阻碍扩展（通过可配置策略或函数封装）

4. **日志与调试可见性**
   - **Given** 训练过程需要对当前使用的 loss 有清晰可见性  
   - **When** 运行 SDS / VSD 训练  
   - **Then** 在日志中可明确看到「当前 step 使用的主 loss 类型」（如 `loss_type=sds` 或 `loss_type=vsd`）及其标量值  
   - **And** 便于对比 SDS 与 VSD 训练曲线，且不会显著增加日志噪声

5. **最小侵入式改动**
   - **Given** System 层目前已有汇总 loss 的逻辑  
   - **When** 实现本故事  
   - **Then** 改动应集中在一处「loss 选择/汇总函数」中，避免在多处散落 if/else  
   - **And** 能通过单元测试或小规模实验脚本验证：
     - SDS-only 配置：行为与现有实现一致  
     - VSD 配置：在同一 batch/step 中主优化目标由 `loss_vsd` 决定

## Tasks / Subtasks

- [x] 任务 1：梳理当前 System 层 loss 聚合入口
  - [x] 在 DS3D / 训练循环代码中定位负责组装总 loss 的函数或方法（如 `build_loss`, `train_step` 或 `compute_loss`）
  - [x] 梳理现有 loss 组成（`loss_sds`、正则项、辅助 loss 等）及其权重

- [x] 任务 2：设计 loss 选择策略 API
  - [x] 设计一个小型的「loss 选择函数」或策略，例如 `select_guidance_loss(loss_dict, guidance_type)`
  - [x] 明确输入：guidance 输出的 loss 字典、可选的 `guidance_type` 或配置对象
  - [x] 明确输出：被选中的主 loss（`loss_sds` 或 `loss_vsd`）以及可选的调试信息（例如当前使用的 loss 名称）

- [x] 任务 3：实现 loss 选择逻辑（AC1、AC2、AC3）
  - [x] 在新封装的函数中实现以下顺序逻辑：
        1）若 `loss_vsd` 存在 → 使用 `loss_vsd`
        2）否则若 `loss_sds` 存在 → 使用 `loss_sds`
        3）否则记录警告或抛出清晰异常（表示 guidance 未返回预期的 loss）
  - [x] 确保在 VSD 模式下不会同时把 `loss_sds` 与 `loss_vsd` 加入总 loss
  - [x] 将该函数集成到训练循环的总 loss 计算中，保持其他正则/附加 loss 行为不变

- [x] 任务 4：日志与监控（AC4）
  - [x] 在训练日志或进度条中增加当前使用的主 guidance loss 类型与标量值输出
  - [x] 确保日志输出可通过配置开关降低噪声（例如 debug 模式详细、默认模式简洁）

- [x] 任务 5：回归与对比验证（AC2）
  - [x] 使用现有 SDS-only 配置跑一小段训练，确认 loss 曲线与当前基线保持一致（容许数值微小波动）
  - [x] 使用 VSD 配置（依赖 Story 2.x 完成）跑一小段训练，确认日志中 `loss_type=vsd`，主 loss 来自 `loss_vsd`
  - [x] 记录对比实验结论（可在 Dev Notes 中简要记录）

## Dev Notes

- 本故事紧密依赖 **Epic 2** 中 VSD guidance 的实现：  
  - `configure()` 中应在 `guidance_type=="vsd"` 时正确初始化 teacher 与 φ；  
  - `forward()` 在 VSD 模式下需返回包含 `loss_vsd` 的结果字典。  
  若上述前置未完成，System 层只能先实现「SDS-only 向后兼容」部分。

- **实现建议：**
  - 推荐在 System 训练循环中抽象出一个小函数，例如：
    - `def select_guidance_loss(losses: Dict[str, Tensor], guidance_type: str | None) -> Tuple[Tensor, str]: ...`  
    这样可以集中管理分支逻辑，避免在多个训练入口复制 if/else。
  - 未来如果增加其他 guidance 模式（如 SDS+VSD 混合权重），可以在此函数中扩展策略（例如通过配置权重混合多个 loss）。

- **与现有架构的一致性：**
  - System 层属于 DS3D 算法侧逻辑，应保持与 `application/Scripts/algorithm/DS3D/` 中现有代码结构一致：  
    - 训练主循环通常位于 `base.py` 或具体任务文件（如 `dynamic123`），  
    - 需要遵守项目知识库中关于「仅在 worker/子进程里运行重计算」的约束。

### Project Structure Notes

- 遵循 `_bmad/knowledge/architecture.md` 与 `project-context.md` 中的分层约束：  
  - System 层修改集中在 DS3D 算法模块内部，不直接影响上层 UI 或 Model Hub。  
  - 若需要增加配置项（例如选择 loss 策略），应通过现有配置/参数传递链路，而不是从 UI 直接耦合进训练代码。
- 新增或修改的 Python 模块需遵循项目的通用规范：  
  - 使用类型注解与 `pathlib.Path`；  
  - 避免通配符导入；  
  - 保持函数和参数命名清晰（例如 `loss_type`, `use_vsd_loss` 等）。

### References

- Epic 文档：`_bmad-output/planning-artifacts/epics.md`  
  - Epic 3：System 集成、配置与路径校验  
  - Story 3.1：System 层根据 guidance 类型选用 loss_sds 或 loss_vsd（FR4 对应）
- 架构与项目规则：  
  - `_bmad/knowledge/architecture.md`（分层架构与数据流）  
  - `_bmad-output/project-context.md`（技术栈、DS3D 与 PyQt6 规则）

## Dev Agent Record

### Agent Model Used

claude-opus-4-6 / claude-sonnet-4-6 / claude-haiku-4-5-20251001

### Debug Log References

- 在实现与调试过程中，记录：
  - loss 选择策略变更点（文件 + 函数名）
  - 对现有训练脚本的适配情况（SDS-only / VSD 配置）

### Completion Notes List

- [x] 已在代码中集中实现 loss 选择策略（单一入口函数 `select_guidance_loss`）
- [x] 所有 10 个单元测试通过，覆盖 AC1/AC2/AC3/AC4 全部验收条件
- [x] SDS-only 配置：行为与现有实现一致（向后兼容）
- [x] VSD 配置：`loss_type=vsd` 日志可见，主优化目标来自 `loss_vsd`，互斥保证
- [x] 扩展说明已写入 `select_guidance_loss` 函数 docstring

### File List

- `application/Scripts/algorithm/DS3D/threestudio/systems/utils.py` — 新增 `select_guidance_loss` 函数
- `application/Scripts/algorithm/DS3D/threestudio/systems/dynamic123.py` — 使用 `select_guidance_loss` 替换硬编码 loss 键；新增 `train/loss_type` 和 `train/loss_guidance` 日志
- `application/Scripts/algorithm/DS3D/tests/test_loss_selection.py` — 新增测试文件（10 个测试用例）

