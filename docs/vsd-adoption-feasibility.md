# 项目引入 VSD（Variational Score Distillation）可行性评估

本文档基于现有 DS3D 实现与 ProlificDreamer 的 VSD 方法，评估在项目中用 VSD 替代或并存 SDS 的可行性。

---

## 一、背景与动机

- **SDS 问题**：将扩散模型当作单点估计器，易导致过饱和、模糊、多样性不足。
- **VSD 思路**：ProlificDreamer 用变分/粒子视角建模 3D 渲染分布，引入可训练的 φ 模型（常为 LoRA）拟合「当前 3D 渲染图」的分布，梯度 = 预训练模型 score − φ 模型 score，从根本上去偏，可得到更逼真、细节更丰富的纹理。

---

## 二、项目现状

### 2.1 框架支持情况

- **3D 引导**（`application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py`）：
  - 已有 `guidance_type: str = "sds"`，注释标明 `in ["sds", "vsd"]`。
  - 已有完整 VSD 配置项：`vsd_phi_model_name_or_path`、`vsd_guidance_scale_phi`、`vsd_use_lora`、`vsd_lora_cfg_training`、`vsd_lora_n_timestamp_samples`、`vsd_use_camera_condition`、`vsd_camera_condition_type`、`sds_threshold_*`。
  - 已有 `pipe_phi: Optional[Zero123Pipeline] = None` 及 `pipe_phi` 的 getter。
  - **未实现部分**：
    - `configure()` 中未根据 `guidance_type == "vsd"` 加载或初始化 φ 模型（如从 base Zero123 + LoRA 加载）。
    - `forward()` 中仅有 SDS 分支（`get_eps_pretrain` + 时间步权重 + `w * (noise_pred - noise)`），无 VSD 分支。

- **2D 参考引导**（`stable_diffusion_reference_guidance.py`）：当前仅 SDS，无 VSD 配置或分支。

- **配置**：所有 `configs/dynamic123-*.yaml` 与 `ui_*.yaml` 中 `guidance_3d.guidance_type` 均为 `"sds"`。

### 2.2 结论

**框架层面已预留 VSD 接口与配置，但 3D 引导中 VSD 的 φ 模型加载与前向/梯度计算尚未实现；2D 引导未涉及 VSD。** 因此「框架允许」引入 VSD，只需在现有引导模块内补全实现并可选地扩展 2D。

---

## 三、VSD 实现要点（ProlificDreamer 对齐）

1. **φ 模型**：与预训练扩散模型（本项目为 Zero123）同结构或通过 LoRA 挂在 UNet 上，用于拟合「当前 3D 多视角渲染图」的分布；训练过程中 φ 随 3D 参数一起更新（或按论文做 LoRA 的在线训练）。
2. **梯度形式**：对渲染 latent 加噪得 \(z_t\)，用 teacher（冻结的 Zero123）与 φ 分别预测噪声，VSD 梯度 ∝ \(\epsilon_{\text{teacher}} - \epsilon_\phi\)，再按时间步加权并反传到 3D 参数。
3. **LoRA**：通常 φ 以 LoRA 形式在 base UNet 上训练，显存与算力更可控；需与现有 Zero123 diffusers 管线兼容。
4. **时间步与调度**：可与现有 `min_step_percent` / `max_step_percent`、`weighting_strategy` 复用或单独为 VSD 设一套；ProlificDreamer 有专门的时间调度与密度初始化，可择要引入。

---

## 四、需要改动的文件与方向

| 位置 | 改动方向 |
|------|----------|
| `threestudio/models/guidance/stable_zero123_unified_guidance.py` | ① `configure()`：当 `guidance_type == "vsd"` 时加载/初始化 φ（同 base 的 Zero123Pipeline + LoRA 或指定 `vsd_phi_model_name_or_path`）。② `forward()`：增加 `guidance_type == "vsd"` 分支，实现加噪、teacher/φ 双路预测、VSD 梯度与 loss，保持与现有 `loss_sds` 命名或新增 `loss_vsd` 供 system 使用。③ 若使用 LoRA，需在每步或每 N 步更新 φ（LoRA）参数。 |
| `threestudio/systems/base.py` 或 `dynamic123.py` | 若 VSD 返回的 key 与 SDS 不同（如 `loss_vsd`），需在此处根据 guidance 类型选用 loss。 |
| `configs/dynamic123-*.yaml`、`ui_*.yaml` | 提供 VSD 示例配置：`guidance_type: "vsd"`，以及 `vsd_phi_model_name_or_path`、`vsd_use_lora` 等必填项。 |
| （可选）`stable_diffusion_reference_guidance.py` | 若希望 2D 参考也使用 VSD，需单独增加 φ 与 VSD 分支，工作量相对独立。 |

---

## 五、依赖与风险

- **依赖**：ProlificDreamer 官方实现 [thu-ml/prolificdreamer](https://github.com/thu-ml/prolificdreamer)（Apache-2.0）可作参考；需确认 Zero123 的 UNet 与 diffusers LoRA 接口兼容性（当前项目已用 diffusers + Zero123Pipeline）。
- **显存与速度**：VSD 需同时前向 teacher 与 φ，显存约为纯 SDS 的 1.5–2 倍；φ 若为 LoRA 可缓解。可先在小分辨率或少量视角下验证。
- **训练稳定性**：VSD 对 φ 的初始化与学习率敏感，建议先复现论文或参考开源实现的时间调度与 LoRA 训练策略，再接入本项目。

---

## 六、实施建议

1. **阶段一（验证可行性）**：在 `stable_zero123_unified_guidance.py` 内补全 VSD 最小闭环：仅 3D 引导、φ 用与 teacher 相同的 base UNet（或 clone + LoRA），先不追求完整 ProlificDreamer 调度，验证前向与梯度是否与论文一致、loss 是否下降。
2. **阶段二（对齐论文）**：引入 LoRA 版 φ、时间调度与密度初始化等，与官方实现或论文超参对齐，对比 SDS 与 VSD 的过饱和与细节表现。
3. **阶段三（可选）**：若 2D 参考对质量影响大，再在 `stable_diffusion_reference_guidance.py` 中增加 VSD 选项。

---

## 七、与《扩散模型单视图 3D 生成：训练稳定性与参数设置分析》的关系

- 该文档中的 **时间步范围、梯度裁剪、时间步权重、beta schedule** 等建议主要针对 **SDS**，对 **VSD 同样重要**：VSD 分支中也可复用 `min_step_percent`/`max_step_percent`、`grad_clip`、`weighting_strategy`，以保持训练稳定。
- 引入 VSD 后，建议在文档中增加一节「VSD 专用参数」（如 φ 学习率、LoRA rank、是否与 3D 参数联合训练等），与现有 SDS 建议并列。

---

**结论**：项目在 3D 引导上已预留 VSD 配置与类型，**引入 VSD 在框架上是可行的**。建议按上述三阶段实施，先完成 3D 引导的 VSD 分支与 φ 加载，再对齐论文与开源实现，最后再考虑 2D 参考的 VSD。
