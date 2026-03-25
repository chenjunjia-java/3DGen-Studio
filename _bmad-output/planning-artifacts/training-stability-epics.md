---
stepsCompleted: ["step-01-validate-prerequisites", "step-02-design-epics", "step-02-elicitation-refinement", "step-03-create-stories", "step-04-final-validation"]
status: complete
inputDocuments:
  - "diffusion-training-stability-analysis.md"
  - "专利 7a5c5ab1cf947678_local.md (动态混合扩散模型)"
  - "stable_diffusion_reference_guidance.py"
  - "stable_zero123_unified_guidance.py"
  - "dynamic123-refine.yaml"
elicitationApplied:
  - "Critique and Refine: 修正依赖关系，新增遗漏Stories"
---

# 3DDesigner - 训练稳定性改进 Epic Breakdown

## Overview

本文档提供了针对扩散模型3D重建训练稳定性改进的完整epic和story分解，基于专利方法（动态混合扩散模型）和现有稳定性分析文档，将技术改进需求分解为可实施的stories。

## Requirements Inventory

### Functional Requirements

**FR1:** 3D guidance模块需要支持动态guidance scale机制（与2D guidance一致）
- 视角相关的三角函数缩放：λ(θ) = λ_min + α · sin^β(θ/2)
- β < 1 使增长曲线更平缓，避免背部guidance scale过高

**FR2:** 实现3D guidance的时间步退火机制
- 训练后期逐渐降低guidance scale
- 配置参数：timestep_anneal_start, timestep_anneal_end, guidance_scale_min_ratio

**FR3:** 3D guidance需要支持CLIP相似度动态调节
- 公式：λ_CLIP = α · ln(1 + β · ReLU(ΔS_CLIP))
- 使用滑动窗口计算相似度变化率

**FR4:** 优化默认时间步范围配置
- 3D guidance: max_step_percent 限制在 0.6-0.65
- 2D guidance: max_step_percent 保持 0.5-0.6

**FR5:** 启用梯度裁剪机制
- 默认配置：grad_clip 范围 [0, 2.0, 8.0, 1000]
- 支持固定值或渐进式配置

**FR6:** 提供稳定的时间步权重策略选项
- 支持 uniform / fantasia3d / dreamfusion
- 默认推荐使用 fantasia3d 作为折中方案

**FR7:** 配置文件更新
- 更新 dynamic123-refine.yaml 使用新的稳定性参数
- 保持向后兼容性

### NonFunctional Requirements

**NFR1: 训练稳定性**
- 避免纹理逐渐变紫偏离原有纹理
- 避免背部变黑（guidance scale过高导致）
- 减少训练过程中的闪烁和抖动

**NFR2: 生成质量**
- 保持纹理丰富度和细节
- 正面视图保持参考图一致性
- 背面视图纹理自然过渡

**NFR3: 数值稳定性**
- 避免NaN/Inf值
- 支持fp16训练时的loss scaling

**NFR4: 可配置性**
- 所有新参数都应可配置
- 提供合理的默认值

### Additional Requirements (Architecture/技术)

**AR1:** 复用现有2D guidance的实现模式
- stable_diffusion_reference_guidance.py 已有完整实现
- 需要将相同模式扩展到 stable_zero123_unified_guidance.py

**AR2:** 专利方法实现
- 视角驱动的三角函数缩放策略（替代线性）
- CLIP相似度动态调节
- 时间步退火

**AR3:** 配置结构
- 新增配置项需在Config dataclass中定义
- 支持从YAML文件读取

### UX Design Requirements

无UI相关需求（纯后端算法改进）

### FR Coverage Map

| FR | Epic 1 | Epic 2 | Epic 3 |
|----|--------|--------|--------|
| FR1 (3D动态scale) | Story 1.1 | - | - |
| FR2 (时间步退火) | Story 1.2 | - | - |
| FR3 (CLIP动态调节) | Story 1.3 | - | - |
| FR4 (时间步范围) | - | Story 2.1 | - |
| FR5 (梯度裁剪) | - | Story 2.2 | - |
| FR6 (权重策略) | - | Story 2.3 | - |
| FR7 (配置更新) | - | - | Story 3.1 |
| NEW: 2D/3D协调 | Story 1.4 | - | - |
| NEW: VSD适配 | Story 1.5 | - | - |
| NEW: 调试监控 | - | - | Story 3.3 |

## Epic List

### Epic 1: 3D Guidance 动态引导尺度机制
将2D guidance的专利方法（三角函数缩放、CLIP动态调节、时间步退火）扩展到3D guidance模块，解决背部变黑和纹理偏离问题。
**FRs covered:** FR1, FR2, FR3 + 新增协调/适配需求

### Epic 2: 训练稳定性参数优化
提供稳定的默认参数配置，减少手动调参需求。
**FRs covered:** FR4, FR5, FR6

### Epic 3: 配置与监控
更新配置文件使用优化后的稳定性参数，并提供调试监控能力。
**FRs covered:** FR7 + 新增监控需求

---

## Epic 1: 3D Guidance 动态引导尺度机制

**目标：** 将2D guidance的专利方法（三角函数缩放、CLIP动态调节、时间步退火）扩展到3D guidance模块，解决背部变黑和纹理偏离问题。

### Story 1.1: 实现视角相关的三角函数缩放

As a 算法开发者,
I want 在3D guidance中使用三角函数缩放替代线性缩放,
So that 背面视图的guidance scale增长更平缓，避免变黑问题.

**Acceptance Criteria:**

**Given** 3D guidance模块 `stable_zero123_unified_guidance.py`
**When** 调用 `get_eps_pretrain` 方法计算噪声预测
**Then** guidance_scale 应根据视角使用公式 λ(θ) = λ_min + α · sin^β(θ/2) 动态计算
**And** β 默认值设为 0.6（使增长曲线前期快、后期平缓）
**And** 正面视图（θ=0）时 guidance_scale = λ_min（保持参考图一致性）
**And** 背面视图（θ=π）时 guidance_scale = λ_max
**And** 无前置依赖，可独立开发

---

### Story 1.2: 实现时间步退火机制

As a 算法开发者,
I want 在训练后期逐渐降低guidance scale,
So that 防止过拟合和纹理失真.

**Acceptance Criteria:**

**Given** 3D guidance模块配置
**When** 训练步数超过 `timestep_anneal_start`（默认5000步）
**Then** guidance scale 开始线性衰减
**And** 达到 `timestep_anneal_end`（默认15000步）时，guidance scale 降至 `guidance_scale_min_ratio`（默认0.5倍）
**And** 需要在Config中新增参数：timestep_anneal_start, timestep_anneal_end, guidance_scale_min_ratio
**And** 无前置依赖，可独立开发

---

### Story 1.3: 实现CLIP相似度动态调节

As a 算法开发者,
I want 根据CLIP相似度变化率动态调整guidance scale,
So that 当生成质量提升快时增强引导，提升放缓时平滑引导力度.

**Acceptance Criteria:**

**Given** 训练过程中的CLIP相似度历史记录
**When** 计算滑动窗口内的相似度变化率 ΔS_CLIP
**Then** 使用公式 λ_CLIP = α · ln(1 + β · ReLU(ΔS_CLIP)) 计算增量
**And** 使用ReLU防止负变化率
**And** 对数函数实现软饱和，防止初期scale过大
**And** 需要在Config中新增参数：clip_dynamic_alpha（默认5.0）, clip_dynamic_beta（默认10.0）, clip_sliding_window（默认10）
**And** 无前置依赖，可独立开发

---

### Story 1.4: 2D/3D Guidance协调机制

As a 算法开发者,
I want 确保2D和3D guidance的动态scale参数保持一致,
So that 混合先验优化时两种guidance的行为协调一致.

**Acceptance Criteria:**

**Given** 2D guidance (`stable_diffusion_reference_guidance.py`) 和 3D guidance (`stable_zero123_unified_guidance.py`)
**When** 配置动态scale参数
**Then** 两者的 `dynamic_scale_beta` 默认值应一致（0.6）
**And** 两者的时间步退火参数范围应协调
**And** 在system层面统一管理CLIP相似度计算（避免重复计算）
**And** 需要在system配置中新增共享参数

**依赖：** Story 1.1

---

### Story 1.5: VSD模式适配

As a 算法开发者,
I want 在VSD模式下正确处理动态guidance scale,
So that 使用VSD损失时不会因动态scale导致训练不稳定.

**Acceptance Criteria:**

**Given** 3D guidance配置为 `guidance_type: "vsd"`
**When** 计算VSD损失
**Then** teacher模型应使用动态scale
**And** phi模型（LoRA在线训练）应使用固定scale（避免训练不稳定）
**And** 需要在Config中新增参数：`vsd_phi_use_dynamic_scale`（默认false）
**And** 添加日志说明VSD模式下的scale使用情况

**依赖：** Story 1.1, 1.2, 1.3

---

## Epic 2: 训练稳定性参数优化

**目标：** 优化默认训练参数，提高扩散模型3D重建的训练稳定性，避免纹理失真和颜色偏离。

### Story 2.1: 优化时间步范围配置

As a 算法开发者,
I want 限制3D guidance的时间步采样范围,
So that 避免高噪声区（高t）导致的梯度方差过大和训练不稳定.

**Acceptance Criteria:**

**Given** 配置文件 `dynamic123-refine.yaml`
**When** 设置3D guidance参数
**Then** max_step_percent 应默认限制在 0.6-0.65（而非当前的0.8）
**And** min_step_percent 保持 0.2-0.3
**And** 2D guidance保持 max_step_percent: 0.5-0.6

---

### Story 2.2: 启用梯度裁剪

As a 算法开发者,
I want 在3D guidance中启用梯度裁剪,
So that 抑制高t或高CFG带来的梯度尖峰，提高训练稳定性.

**Acceptance Criteria:**

**Given** 3D guidance模块
**When** 配置 `grad_clip` 参数
**Then** 应支持渐进式配置 `[0, 2.0, 8.0, 1000]`（随step从2.0变到8.0）
**And** 也应支持固定值（如 5.0）
**And** 默认值设为渐进式配置以适应不同训练阶段
**And** 更新 `update_step` 方法正确应用裁剪值

---

### Story 2.3: 优化时间步权重策略

As a 算法开发者,
I want 提供稳定的时间步权重策略选项,
So that 用户可以根据稳定性需求选择合适的权重策略.

**Acceptance Criteria:**

**Given** 配置文件中的 `weighting_strategy` 参数
**When** 选择权重策略
**Then** 应支持 "uniform"（w=1，最稳定）、"fantasia3d"（w=√α_t·(1-α_t)，折中）、"dreamfusion"（w=1-α_t，强调结构）
**And** 默认推荐使用 "fantasia3d" 作为折中方案
**And** 在配置文件中添加注释说明各策略的适用场景

---

## Epic 3: 配置与监控

**目标：** 更新配置文件使用新的稳定性参数，提供调试监控能力，并更新相关文档。

### Story 3.1: 更新 dynamic123-refine.yaml 配置

As a 系统配置者,
I want 更新配置文件使用优化后的稳定性参数,
So that 新的训练任务默认使用更稳定的参数组合.

**Acceptance Criteria:**

**Given** 配置文件 `configs/dynamic123-refine.yaml`
**When** 更新3D guidance配置
**Then** 应包含以下新参数：
```yaml
guidance_3d:
  # 动态scale参数（专利方法）
  dynamic_scale_beta: 0.6
  clip_dynamic_alpha: 5.0
  clip_dynamic_beta: 10.0
  clip_sliding_window: 10
  # 时间步退火参数
  timestep_anneal_start: 5000
  timestep_anneal_end: 15000
  guidance_scale_min_ratio: 0.5
  # VSD模式适配
  vsd_phi_use_dynamic_scale: false
  # 稳定性参数
  max_step_percent: 0.65
  min_step_percent: 0.2
  grad_clip: [0, 2.0, 8.0, 1000]
  weighting_strategy: "fantasia3d"
```
**And** 保持向后兼容性，旧配置仍可工作
**And** 添加注释说明各参数的作用

---

### Story 3.2: 更新稳定性分析文档

As a 项目维护者,
I want 更新训练稳定性分析文档,
So that 记录新增的专利方法实现和使用说明.

**Acceptance Criteria:**

**Given** 文档 `diffusion-training-stability-analysis.md`
**When** 更新文档
**Then** 应新增章节说明专利方法的实现
**And** 包含三角函数缩放的公式和参数说明
**And** 包含CLIP动态调节的使用方法
**And** 包含时间步退火的配置说明
**And** 包含VSD模式适配说明

---

### Story 3.3: 调试监控工具

As a 算法开发者,
I want 在训练过程中监控guidance scale的变化,
So that 调试动态scale机制时能够可视化其行为.

**Acceptance Criteria:**

**Given** 训练过程中启用了动态scale
**When** 每50步记录日志
**Then** 应输出当前guidance scale值（包括angle_scale、clip_scale、annealed_scale）
**And** 应输出当前CLIP相似度和变化率
**And** 应输出当前时间步范围（min_step, max_step）
**And** 可选：支持导出CSV用于绘图分析

**依赖：** Epic 1

---
