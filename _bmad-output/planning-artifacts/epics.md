---
stepsCompleted: ["step-01-validate-prerequisites"]
inputDocuments:
  - _bmad-output/planning-artifacts/vsd-adoption-feasibility.md
  - e:/3DGC/threestudio-main/threestudio/models/guidance/stable_diffusion_vsd_guidance.py
  - e:/3DGC/threestudio-main/threestudio/models/guidance/stable_zero123_unified_guidance.py
  - application/RawAssets/config/model_catalog.json
  - application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py
---

# 3DDesigner - VSD 引入 Epic 与 Story 分解

## Overview

本文档基于《项目引入 VSD 可行性评估》与 threestudio 的 VSD 实现，将「在项目中引入 VSD（Variational Score Distillation）」分解为可实现的 Epic 与 User Story。VSD 需支持预下载，与现有 Stable Diffusion / Zero123 的预下载方式一致。

## Requirements Inventory

### Functional Requirements

FR1: 当 `guidance_type == "vsd"` 时，在 3D 引导模块的 `configure()` 中加载或初始化 φ 模型（与 base Zero123 同结构或通过 LoRA 挂在 UNet 上）。

FR2: 在 3D 引导的 `forward()` 中实现 `guidance_type == "vsd"` 分支：对渲染 latent 加噪得 z_t，用 teacher（冻结 Zero123）与 φ 分别预测噪声，计算 VSD 梯度 ∝ ε_teacher − ε_φ，按时间步加权并反传，返回 `loss_vsd` 供 system 使用。

FR3: 若使用 LoRA 形式的 φ，在训练过程中支持每步或每 N 步更新 φ（LoRA）参数，与 ProlificDreamer/threestudio 对齐。

FR4: 若 VSD 返回的 loss key 与 SDS 不同（如 `loss_vsd`），在 system 层（如 base.py 或 dynamic123）根据 guidance 类型选用对应 loss。

FR5: 在 configs（如 dynamic123-*.yaml）与 UI 相关配置中提供 VSD 示例配置：`guidance_type: "vsd"` 及 `vsd_phi_model_name_or_path`、`vsd_use_lora` 等必填/可选项。

FR6: VSD 所需模型（φ 的 base 或独立 φ 模型）支持预下载，与现有 Stable Diffusion、Zero123 预下载方式一致：在 model_catalog.json 中登记、通过 Model Hub 下载、运行时从本地路径（modelRoot）解析加载，不在线拉取。

FR7: 运行时当 `guidance_type == "vsd"` 时，若使用独立 φ 路径（`vsd_phi_model_name_or_path`），该校验/解析与现有 zero123/sd15 本地路径逻辑一致（如 run.py 的 validate_local_only_dependencies 或 runner 的 resolveDependencyDir）。

### NonFunctional Requirements

NFR1: 显存与速度：VSD 需同时前向 teacher 与 φ，显存约为纯 SDS 的 1.5–2 倍；φ 以 LoRA 形式时可缓解，实现时需考虑可配置的 LoRA 选项。

NFR2: 训练稳定性：VSD 对 φ 的初始化与学习率敏感，需复用或可配置时间步范围（min_step_percent/max_step_percent）、梯度裁剪（grad_clip）、时间步权重（weighting_strategy），并可扩展 VSD 专用参数（如 φ 学习率、LoRA rank）。

### Additional Requirements

- φ 模型与预训练 Zero123 同结构或通过 LoRA 挂在 UNet 上；梯度形式与 ProlificDreamer 一致：∝ ε_teacher − ε_φ；与现有 diffusers + Zero123Pipeline 兼容。
- 可选：2D 参考引导（stable_diffusion_reference_guidance）增加 VSD 选项为独立工作量，可不纳入首轮 Epic。

### UX Design Requirements

（本特性为算法/后端为主，无单独 UX 设计文档要求；若 UI 需暴露「引导类型：SDS / VSD」或「VSD 模型已下载」状态，由 FR5/FR6 覆盖。）

### FR Coverage Map

FR1: Epic 2 - 3D 引导 VSD φ 加载与配置  
FR2: Epic 2 - 3D 引导 VSD 前向与梯度  
FR3: Epic 2 - LoRA φ 训练步骤  
FR4: Epic 3 - System 层 loss 选择  
FR5: Epic 3 - 配置与示例  
FR6: Epic 1 - VSD 模型预下载与目录解析  
FR7: Epic 3 - 运行时路径校验与解析  

---

## Epic List

### Epic 1: VSD 模型预下载与目录解析
使用户能在 Model Hub 中预先下载 VSD 所需模型（φ 的 base 或独立 φ），与现有 SD/Zero123 预下载方式一致，运行时仅从本地加载。  
**FRs covered:** FR6

### Epic 2: 3D 引导 VSD 实现（φ 加载、前向、LoRA 训练）
在 stable_zero123_unified_guidance 中补全 VSD：configure() 加载/初始化 φ，forward() 实现 VSD 梯度与 loss_vsd，支持 LoRA φ 的每步/每 N 步更新。  
**FRs covered:** FR1, FR2, FR3

### Epic 3: System 集成、配置与路径校验
System 层根据 guidance 类型选用 loss（loss_sds / loss_vsd）；提供 VSD 示例配置；运行时对 vsd_phi_model_name_or_path 做本地路径校验与解析。  
**FRs covered:** FR4, FR5, FR7

---

## Epic 1: VSD 模型预下载与目录解析

使用户能在 Model Hub 中预先下载 VSD 所需模型（φ 的 base 或独立 φ），与现有 SD/Zero123 预下载方式一致，运行时仅从本地加载。

### Story 1.1: 在 model_catalog 中登记 VSD 所需模型

作为**项目配置维护者**，  
我需要在 **model_catalog.json** 中为 VSD 增加模型条目，  
以便用户可通过 Model Hub 预下载 VSD 所需权重，与 ds3d_zero123、ds3d_sd15 等方式一致。

**Acceptance Criteria:**

- **Given** 已有 model_catalog.json 及 ds3d_zero123 等条目  
- **When** 添加 VSD 相关模型（如与 Zero123 共用 base 则可为同一 repo 的别名或独立条目；若 φ 为独立 checkpoint 则新增一条）  
- **Then** 条目包含 id、displayName、downloadType（huggingface）、hfRepoId、hfRevision、hfAllowPatterns（与 Zero123/φ 所需文件一致）  
- **And** DS3D 算法依赖列表中可引用该 id，用于「未下载则不可用」的校验或展示  

### Story 1.2: 运行时从 modelRoot 解析 VSD/φ 路径并注入配置

作为**算法运行端**，  
我需要在启动 DS3D 时根据 modelRoot 与算法依赖解析出 VSD 所用路径（与 zero123/sd15 一致），  
以便 guidance 使用本地路径加载，不触发在线下载。

**Acceptance Criteria:**

- **Given** 用户已通过 Model Hub 将 VSD 所需模型下载到 modelRoot 下约定子目录（如 zero123 或 vsd_phi）  
- **When** runner/run 构建配置并覆盖 `guidance_3d.pretrained_model_name_or_path` 与（若使用）`guidance_3d.vsd_phi_model_name_or_path`  
- **Then** 覆盖值为本地绝对路径或相对于 modelRoot 的可解析路径  
- **And** 与现有 resolveDependencyDir / 覆盖逻辑一致，不破坏现有 SDS 流程  

---

## Epic 2: 3D 引导 VSD 实现（φ 加载、前向、LoRA 训练）

在 stable_zero123_unified_guidance 中补全 VSD：configure() 加载/初始化 φ，forward() 实现 VSD 梯度与 loss_vsd，支持 LoRA φ 的每步/每 N 步更新。

### Story 2.1: configure() 中在 guidance_type==\"vsd\" 时加载/初始化 φ 模型

作为**算法开发者**，  
我需要在 3D 引导的 configure() 中当 guidance_type 为 \"vsd\" 时加载或初始化 φ 模型（同 base Zero123 或 base+LoRA），  
以便后续 forward 中可调用 teacher 与 φ 双路预测。

**Acceptance Criteria:**

- **Given** 配置中 guidance_type=\"vsd\" 且（可选）vsd_phi_model_name_or_path 或使用与 teacher 相同 base  
- **When** configure() 执行  
- **Then** pipe_phi 被正确初始化（Zero123Pipeline 或同结构），若 vsd_use_lora 则挂载 LoRA 并冻结 base、仅训练 LoRA  
- **And** 与 threestudio stable_diffusion_vsd_guidance / stable_zero123_unified 的 φ 加载方式对齐（可参考 pretrained_model_name_or_path_lora、LoRAAttnProcessor 等）  

### Story 2.2: forward() 中实现 VSD 分支并返回 loss_vsd

作为**算法开发者**，  
我需要在 forward() 中当 guidance_type==\"vsd\" 时实现加噪、teacher/φ 双路噪声预测、VSD 梯度与 reparameterization loss，  
以便 system 能使用 loss_vsd 驱动 3D 参数更新。

**Acceptance Criteria:**

- **Given** guidance_type==\"vsd\" 且 configure() 已加载 teacher 与 φ  
- **When** forward(rgb, elevation, azimuth, camera_distances, ...) 被调用  
- **Then** 对渲染 latent 加噪得 z_t，用 teacher 与 φ 分别预测噪声，计算 grad = w * (noise_pred_teacher - noise_pred_phi)，再 target = (latents - grad).detach()，loss_vsd = 0.5 * mse(latents, target)  
- **And** 返回值包含 \"loss_vsd\" 及可选的 \"grad_norm\"、\"min_step\"、\"max_step\" 等，与 threestudio VSD 行为一致  

### Story 2.3: 支持 LoRA φ 的每步/每 N 步训练

作为**算法开发者**，  
我需要在 VSD 模式下支持对 φ（LoRA）的在线训练：每步或每 N 步用当前 latent/text/camera 条件训练 LoRA，  
以便 φ 拟合「当前 3D 渲染分布」，与 ProlificDreamer 对齐。

**Acceptance Criteria:**

- **Given** vsd_use_lora=True 且 pipe_phi 已挂载 LoRA  
- **When** 每个 training step 或每 N 步  
- **Then** 调用 train_lora 类似逻辑（随机 t、加噪、用 φ 预测、MSE loss 更新 LoRA 参数），不更新 teacher  
- **And** 可与 loss_vsd 同一步执行或按配置分离，显存与现有 threestudio VSD 实现相当  

---

## Epic 3: System 集成、配置与路径校验

System 层根据 guidance 类型选用 loss（loss_sds / loss_vsd）；提供 VSD 示例配置；运行时对 vsd_phi_model_name_or_path 做本地路径校验与解析。

### Story 3.1: System 层根据 guidance 类型选用 loss_sds 或 loss_vsd

作为**系统集成者**，  
我需要在训练循环中根据 guidance 返回的 key 或 guidance_type 选用 loss（loss_sds 或 loss_vsd），  
以便使用 VSD 时优化目标正确。

**Acceptance Criteria:**

- **Given** guidance 在 VSD 模式下返回 loss_vsd，在 SDS 模式下返回 loss_sds  
- **When** system（如 base.py 或 dynamic123）汇总 loss  
- **Then** 若存在 loss_vsd 则使用 loss_vsd，否则使用 loss_sds，不重复叠加  
- **And** 不破坏现有仅-SDS 的配置与训练  

### Story 3.2: 提供 VSD 示例配置与文档说明

作为**配置维护者**，  
我需要在 configs（如 dynamic123-*.yaml）和/或 ui 相关 yaml 中提供 VSD 示例配置及简要说明，  
以便用户能一键切换或参考启用 VSD。

**Acceptance Criteria:**

- **Given** 已有 dynamic123 的 SDS 配置  
- **When** 提供 VSD 示例（或覆盖项）  
- **Then** 包含 guidance_type: \"vsd\"、vsd_phi_model_name_or_path（或留空使用与 teacher 同 base）、vsd_use_lora、vsd_guidance_scale_phi、vsd_lora_cfg_training、vsd_lora_n_timestamp_samples、vsd_camera_condition_type 等  
- **And** 在文档或注释中说明各参数含义及与预下载模型 id 的对应关系  

### Story 3.3: 运行时校验 vsd_phi_model_name_or_path 本地路径

作为**算法运行端**，  
我需要在启动时对 vsd_phi_model_name_or_path（若已配置）做与 zero123 一致的本地路径存在性校验，  
以便避免运行时因路径错误或未下载而失败。

**Acceptance Criteria:**

- **Given** guidance_type==\"vsd\" 且 vsd_phi_model_name_or_path 非空  
- **When** validate_local_only_dependencies 或等效校验执行  
- **Then** 该校验项被纳入校验列表，路径不存在时给出明确错误信息  
- **And** 与现有 zero123_guidance 的校验方式一致（如 run.py 中的 getter 列表或 runner 的 resolve 逻辑）  
