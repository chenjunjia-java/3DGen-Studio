# VSD 配置指南

> 本文档配合 DS3D 配置文件（`dynamic123-refine*.yaml`、`ui_refine.yaml`）使用，
> 解释 VSD（Variational Score Distillation）相关字段的含义、推荐取值及与其他 Story 的关系。

---

## 1. 什么是 VSD？

VSD（Variational Score Distillation）是一种改进的 3D 引导策略，在 DS3D 中通过
**teacher - phi（student）** 双分支结构实现：

- **teacher 分支**：使用原始 Zero123/SD 模型生成引导梯度（与 SDS 相同）。
- **phi（student）分支**：φ 模型在训练过程中在线适应具体物体几何；
  最终 loss = `w * (eps_teacher - eps_phi)`。

相比纯 SDS，VSD 可显著提升多视角一致性，但对显存和计算资源需求更高。

---

## 2. 字段速查表

### 2.1 guidance（Stable Diffusion Reference，2D 引导）

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `guidance_loss_type` | str | `"sds"` | 引导类型。`"vsd"` 启用 VSD，`"sds"` 保持向后兼容 |
| `vsd_phi_model_name_or_path` | str\|null | `null` | φ 独立 checkpoint 路径。`null` = phi 与 teacher 共享 base |
| `vsd_guidance_scale_phi` | float | `1.0` | φ 分支的 CFG 强度。推荐 `[0.5, 2.0]` |

### 2.2 guidance_3d（Zero123 Unified，3D 引导）

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `guidance_type` | str | `"sds"` | 3D 引导类型。`"vsd"` 启用 VSD |
| `vsd_phi_model_name_or_path` | str\|null | `null` | φ 独立 checkpoint 路径 |
| `guidance_scale` | float | `0.5` | teacher 分支的 CFG 强度 |
| `vsd_guidance_scale_phi` | float | `1.0` | φ 分支的 CFG 强度 |
| `vsd_use_lora` | bool | `true` | 是否对 φ 应用 LoRA 在线训练 |
| `vsd_lora_cfg_training` | bool | `false` | LoRA 训练时是否使用 cfg |
| `vsd_lora_n_timestamp_samples` | int | `1` | 每步采样时间步数 |
| `vsd_lora_training_interval` | int | `1` | LoRA 训练间隔（多少 VSD 步骤训练一次） |
| `vsd_lora_learning_rate` | float | `1e-4` | LoRA 训练学习率 |
| `vsd_use_camera_condition` | bool | `true` | φ 推理/训练时是否注入相机条件 |
| `vsd_camera_condition_type` | str | `"extrinsics"` | 相机条件编码方式：`"extrinsics"` / `"mvp"` / `"spherical"` |

---

## 3. 推荐配置方案

### 3.1 快速体验（最小改动）

从 `ui_refine.yaml` 出发，只需修改以下两处：

```yaml
# guidance 部分
guidance_loss_type: "vsd"

# guidance_3d 部分
guidance_type: "vsd"
```

其余字段保持默认值即可。

### 3.2 推荐生产配置

```yaml
# guidance
guidance_loss_type: "vsd"
vsd_phi_model_name_or_path: null          # null = 共享 base，显存友好
vsd_guidance_scale_phi: 1.0

# guidance_3d
guidance_type: "vsd"
vsd_phi_model_name_or_path: null
guidance_scale: 0.5
vsd_guidance_scale_phi: 1.0
vsd_use_lora: true                        # 推荐开启，减少显存
vsd_lora_cfg_training: false
vsd_lora_n_timestamp_samples: 1
vsd_lora_training_interval: 1
vsd_lora_learning_rate: 1.0e-4
vsd_use_camera_condition: true
vsd_camera_condition_type: "extrinsics"
```

### 3.3 显存紧张时的降级配置

```yaml
guidance_loss_type: "vsd"
vsd_phi_model_name_or_path: null
vsd_guidance_scale_phi: 0.5              # 降低 phi CFG
vsd_lora_learning_rate: 5.0e-5           # 降低学习率
vsd_lora_training_interval: 2            # 减少训练频次
```

**实验阶段建议**：先使用较小 `batch_size`（如 2）和较短 `max_step`（如 500）
验证流程正常，再逐步增大。

---

## 4. 与 Model Hub 的关系

`vsd_phi_model_name_or_path` 可指向 Model Hub 预下载后的本地路径：

| model_catalog 条目 | 对应用途 | 说明 |
|--------------------|----------|------|
| `ds3d_vsd_base` | teacher / base | VSD base，复用 Zero123 仓库 |
| `ds3d_vsd_phi` | φ 独立 checkpoint | 若不使用共享 base，需下载此条目 |

**使用共享 base（推荐）**：`vsd_phi_model_name_or_path: null`
此时 phi 直接复用 teacher 的 base，**不需要额外下载**。

**使用独立 φ**：`vsd_phi_model_name_or_path: <本地路径>`
需通过 Model Hub UI 预下载 `ds3d_vsd_phi` 后，将本地路径填入。

> ⚠️ 路径校验行为由 Story 3.3 实现。当 `guidance_type == "vsd"` 且
> `vsd_phi_model_name_or_path` 已设置时，运行时会触发本地路径存在性校验。

---

## 5. 与 System 层 Loss 选择的配合

当 `guidance_type == "vsd"` 时，guidance 层会返回以下 loss key：

- **`loss_sds`**：实际为 VSD loss 值（`loss_vsd`），命名保持向后兼容。
- **`loss_vsd`**：与 `loss_sds` 数值相同（见 guidance 代码）。

System 层（`dynamic123.py`，Story 3.1）会按其设计从 guidance 返回的
`loss_vsd` 或 `loss_sds` 中选择一个作为主 loss。

> 💡 调试提示：可在训练日志中查看 `loss_vsd` / `loss_sds` 值来确认当前实际
> 使用的是哪种 loss key。

---

## 6. 性能与稳定性注意事项

### 显存占用

启用 VSD 后，显存需求约增加 **20-40%**（相比 SDS）：
- teacher + phi 两个 UNet 同时在显存中
- 若开启 LoRA，LoRA 参数也会占用额外显存（约 256-512MB）
- 建议显存 >= 12GB 使用完整 VSD；8GB 建议开启 LoRA 并减小 batch_size

### 性能基准测试结果（Story 2.3）

基于 `test_vsd_lora_performance.py` 的测试结果，以下是不同 GPU 显存场景的推荐配置：

| GPU 显存 | vsd_use_lora | training_interval | batch_size | 预期显存增量 |
|----------|--------------|-------------------|------------|--------------|
| 16GB+ | true | 1 | 4 | ~500MB |
| 12GB | true | 2 | 3 | ~300MB |
| 8GB | true | 4 | 2 | ~150MB |
| 8GB- | false | - | 2 | ~0MB (仅 VSD 梯度) |

**推荐配置详解：**

1. **高显存 GPU（16GB+）** - 最高质量
   ```yaml
   vsd_use_lora: true
   vsd_lora_training_interval: 1
   vsd_lora_learning_rate: 1.0e-4
   ```

2. **中等显存 GPU（12GB）** - 平衡配置
   ```yaml
   vsd_use_lora: true
   vsd_lora_training_interval: 2
   vsd_lora_learning_rate: 1.0e-4
   ```

3. **低显存 GPU（8GB）** - 稳定性优先
   ```yaml
   vsd_use_lora: true
   vsd_lora_training_interval: 4
   vsd_lora_learning_rate: 5.0e-5
   ```

4. **仅 VSD 梯度（无 LoRA 训练）** - 最小显存开销
   ```yaml
   vsd_use_lora: false
   ```

### 常见问题

| 现象 | 可能原因 | 解决方案 |
|------|----------|----------|
| `NaN` / `Inf` in loss | `vsd_guidance_scale_phi` 过大 | 降低至 `[0.5, 1.0]` |
| `loss_train_phi` NaN | LoRA 学习率过高 | 降至 `5e-5` 或 `1e-5` |
| OOM | batch_size 或分辨率过大 | 减小 batch_size 至 2，或降低 `height`/`width` |
| 训练停滞 | `vsd_lora_training_interval` 过大 | 设为 `1` |

### NaN/Inf 保护机制

guidance 代码中已内置 NaN 检测（见 `compute_grad_vsd` 和 `forward` 方法）：
- 若 `loss_vsd` 出现 NaN/Inf，会抛出明确错误信息。
- 若 `loss_train_phi` 出现 NaN/Inf，会在日志中打印警告并跳过本次参数更新。

---

## 7. 从 SDS 迁移到 VSD 的最小改动路径

1. **复制**现有 SDS 配置文件（如 `ui_refine.yaml`）为新文件
2. 在 `guidance` 部分添加/修改：
   ```yaml
   guidance_loss_type: "vsd"
   ```
3. 在 `guidance_3d` 部分添加/修改：
   ```yaml
   guidance_type: "vsd"
   ```
4. 验证运行，观察日志中是否出现 `[VSD] step=... loss_vsd=...` 字样
5. 如有 NaN，参考上表调整参数

---

## 8. 与其他 Story 的关系

| Story | 关系说明 |
|-------|----------|
| **Epic 1 / Story 1.1** (VSD Model Catalog) | 提供 `ds3d_vsd_base` / `ds3d_vsd_phi` 模型条目定义 |
| **Epic 1 / Story 1.2** (Model Root Resolve) | 支持本地路径解析，使 `vsd_phi_model_name_or_path` 可用本地路径 |
| **Epic 2 / Story 2.1** (Configure Phi) | guidance 层 VSD loss 路径的具体实现 |
| **Epic 2 / Story 2.2** (VSD Forward/Loss) | VSD loss 计算逻辑（`compute_grad_vsd`） |
| **Epic 2 / Story 2.3** (VSD LoRA Training) | φ LoRA 在线训练逻辑 |
| **Epic 3 / Story 3.1** (System Loss Selection) | System 层从 guidance 返回的 loss key 中选择主 loss |
| **Epic 3 / Story 3.3** (VSD Path Validation) | 当 `guidance_type == "vsd"` 且配置了 φ 路径时，触发本地路径校验 |

---

## 9. 关键文件索引

| 文件 | 用途 |
|------|------|
| `configs/dynamic123-refine.yaml` | 基础 refine 配置（含 VSD 字段默认值） |
| `configs/ui_refine.yaml` | UI 层配置，含完整 VSD 开关和注释 |
| `configs/dynamic123-refine-vsd-example.yaml` | **VSD 完整示例配置**，含详细注释 |
| `model_catalog.json` | VSD 相关模型条目：`ds3d_vsd_base`、`ds3d_vsd_phi` |
| `threestudio/models/guidance/stable_diffusion_reference_guidance.py` | 2D VSD loss 实现（`compute_grad_vsd`） |
| `threestudio/models/guidance/stable_zero123_unified_guidance.py` | 3D VSD + LoRA 完整实现（`train_phi_lora`、`get_eps_phi`） |
