# 扩散模型单视图 3D 生成：训练稳定性与参数设置分析

本文档结合项目 `application/Scripts/algorithm/DS3D` 的现有实现与文献，对**基于扩散模型的单视图三维生成**的训练稳定性、扩散参数与调度器选择给出可操作建议。

---

## 一、当前实现概览

### 1.1 架构与扩散使用方式

- **流程**：单图 → Zero123/Stable Diffusion 作为 2D/3D 先验 → SDS（Score Distillation Sampling）蒸馏到 3D 表示（如 tetrahedra-SDF）。
- **3D 引导**：`stable_zero123_unified_guidance.py`，使用 **DDIMScheduler**（diffusers），参数：
  - `beta_schedule="scaled_linear"`
  - `clip_sample=False`, `set_alpha_to_one=False`, `steps_offset=1`
- **2D 参考引导**：`stable_diffusion_reference_guidance.py`，同样使用 **DDIMScheduler**（从预训练目录加载，未显式改 beta）。
- **LDM 侧**：`extern/ldm_zero123` 中 DDPM 支持 `make_beta_schedule` 的 `linear` / `cosine` / `sqrt_linear` / `sqrt`，默认 `linear_start=1e-4`, `linear_end=2e-2`, `cosine_s=8e-3`；推理可用 **DDIM** 或 **PLMS** sampler。

### 1.2 与稳定性相关的关键参数（当前）

| 项目 | 3D guidance (Zero123) | 2D guidance (SD Ref) | 说明 |
|------|------------------------|----------------------|------|
| 调度器 | DDIM (scaled_linear) | DDIM (预训练默认) | 训练时仅用 `add_noise` + 单步 pred，不跑完整采样 |
| 时间步范围 | min/max_step_percent | min/max_step_percent | 控制参与 SDS 的 t 范围 |
| 典型配置 | 0.2–0.6 或 0.3–0.8 | 0.2–0.6 | 见各 config yaml |
| 梯度权重 | dreamfusion / uniform / fantasia3d | sds | `weighting_strategy` |
| 梯度裁剪 | 可选 `grad_clip` | 可选 `grad_clip` | 用于 debiasing，见 2303.15413 |

---

## 二、提高训练稳定性的总体思路

1. **噪声调度（beta schedule）**：让高/中/低噪声段的权重更合理，避免末端噪声过大导致梯度爆炸或过饱和。
2. **调度器选择**：训练阶段主要影响 `add_noise` 与 `alphas_cumprod` 的曲线形状；与推理采样器可分开考虑。
3. **时间步采样范围（min/max_step_percent）**：限制在模型预测较准、方差不过大的 t 区间，是 SDS 里最直接、最常用的稳定手段。
4. **梯度裁剪与权重**：抑制高 t 或高 CFG 带来的梯度尖峰，配合时间步权重（如 DreamFusion/Fantasia3D）使用。
5. **引导强度与 CFG**：过大易过饱和、伪影；过小则信号弱；可随 step 或视角做调度（项目中已有 dynamic scale 等）。

下面分项说明参数建议与文献依据。

---

## 三、扩散模型参数与调度器建议

### 3.1 Beta Schedule（噪声调度）

**结论：优先考虑 cosine 或 scaled_linear；若用 linear 则适当缩小 linear_end。**

- **Linear（线性）**
  - 实现：`linear_start=1e-4`, `linear_end=2e-2`（LDM 默认）。
  - 特点：末端 β 较大，高 t 时噪声过强，SDS 梯度方差大，易导致训练不稳、过饱和或模糊。
  - 改进：减小 `linear_end`（如 1e-2）或减少高 t 的采样（见 3.3 节）。

- **Cosine（余弦）**
  - 文献：Improved DDPM 等。公式形如 ᾱ_t = cos²((t/T+s)/(1+s)·π/2)，s 为小常数（如 8e-3）。
  - 特点：两端变化平缓，中间噪声增加更快，在中等噪声段步数更多，通常更利于稳定训练和细节。
  - 实现：LDM 的 `util.make_beta_schedule("cosine", ...)` 已支持；diffusers 的 DDIMScheduler 可用 `beta_schedule="cosine"`（若模型预训练用 cosine 则更一致）。

- **Scaled linear**
  - 当前 Zero123 引导已用 `beta_schedule="scaled_linear"`，相对线性更温和，与 Stable Diffusion 常用设置一致，**可保留**。
  - 若改用 diffusers 的 cosine：需与 Zero123 预训练时的 schedule 一致，否则可能引入分布偏移。

**推荐**：
- 若 Zero123 预训练为 scaled_linear：保持 **scaled_linear** 即可。
- 若自己做 LDM/DDPM 训练：优先 **cosine**；若用 linear，建议 `linear_end` 控制在 1e-2 左右并配合较小 max_step_percent。

### 3.2 调度器（Scheduler）选择

**训练阶段（SDS）**：只用到「加噪」和「单步噪声预测」，不跑完整 ODE 求解。因此：
- 影响训练的是 **beta_schedule + num_train_timesteps + alphas_cumprod**，而不是「用 DDIM 还是 DPM 求解」。
- **DDIMScheduler** 已足够；保持 `clip_sample=False`, `set_alpha_to_one=False` 与预训练一致即可。

**推理阶段**（若在别处用同一模型做多步采样）：
- **DDIM**：一阶、稳定、易复现，适合高 CFG 的引导采样；步数多（如 50–100）时质量稳定。
- **DPM-Solver++**：高阶、少步数即可，但在大 guidance scale 下曾有稳定性问题；DPM-Solver++ 的改进版已缓解。若追求推理速度可试，建议 `solver_order=2`（guided）。
- 本项目当前 3D 生成是「SDS 优化 3D 参数」，不依赖多步采样器，故**训练稳定性主要看 beta schedule 与时间步范围**，调度器类型保持 DDIM 即可。

### 3.3 时间步范围：min_step_percent / max_step_percent

**结论：缩小高噪声区间、聚焦中低噪声是提高 SDS 稳定性的最有效手段之一。**

- **现象**：高 t（大噪声）时 ε-pred 方差大，SDS 梯度噪声大，易导致闪烁、过饱和、几何崩坏。
- **做法**：
  - 将 **max_step_percent** 控制在 **0.5–0.7**（即只用到 50%–70% 的 timestep），避免 0.9+ 的高噪声区。
  - **min_step_percent** 约 **0.05–0.2**，避免纯低噪声导致的过拟合与细节噪声。
- **项目现状**：多数 config 为 2D：0.2–0.6，3D：0.2–0.6 或 0.3–0.8。若出现训练抖动或过曝，可先尝试：
  - 3D：`max_step_percent: 0.6`（或 0.65），不要 0.8+；
  - 2D：保持 0.2–0.6 或略收紧到 0.25–0.55。
- **渐进式调度**：`dynamic123-coarse.yaml` 中已有按迭代数从 0.98/0.7 退火到 0.6/0.2 的配置，有利于 coarse 阶段更稳，可借鉴到 refine 或长训。

### 3.4 梯度裁剪（grad_clip）

- 论文 *Debiasing Scores and Prompts of 2D Diffusion for Robust Text-to-3D*（2303.15413）中，对 SDS 梯度做裁剪可减轻高 CFG/高 t 带来的偏差与不稳定。
- 实现：`stable_zero123_unified_guidance.py` 中已有 `grad_clip` 配置与 `update_step` 中的逻辑；`stable_diffusion_reference_guidance.py` 也有。
- **建议**：开启梯度裁剪，例如 `grad_clip: [0, 2.0, 8.0, 1000]`（随 step 从 2.0 变到 8.0）或固定值（如 5.0–10.0），先小范围调参观察 loss 与视觉效果。

### 3.5 时间步权重（weighting_strategy）

- **dreamfusion**：`w = 1 - α_t`，高 t 权重大，强调结构/布局，但高 t 噪声大，易不稳。
- **uniform**：`w = 1`，简单稳定，适合作为基线。
- **fantasia3d**：`w = √α_t · (1 - α_t)`，折中。
- **建议**：若当前用 dreamfusion 且抖动明显，可先改为 **uniform** 或 **fantasia3d** 观察；再配合缩小 max_step_percent 与 grad_clip 使用。

### 3.6 其他与稳定性相关的超参

- **guidance_scale（3D）**：配置中 0.5 或 [5, 5] 等。过大易过饱和；可尝试 3–7 并配合 grad_clip。
- **学习率与优化器**：当前 Adam lr=0.001, betas=(0.9, 0.99)。若 loss 震荡，可略降 lr 或使用 warmup。
- **精度**：trainer 使用 `precision: 32` 有利于数值稳定；若改 fp16，需注意 loss scaling 与梯度裁剪的配合。

---

## 四、实施优先级建议

| 优先级 | 项目 | 建议 |
|--------|------|------|
| 1 | 时间步范围 | 将 3D guidance 的 max_step_percent 限制在 0.6–0.65，必要时 min 提到 0.2 |
| 2 | 梯度裁剪 | 启用 grad_clip（如 5.0 或 [0, 2, 8, 1000]），尤其在高 guidance_scale 时 |
| 3 | 时间步权重 | 若 dreamfusion 不稳，试 uniform 或 fantasia3d |
| 4 | Beta schedule | 保持 scaled_linear；若自训 LDM 则用 cosine 或更小的 linear_end |
| 5 | 调度器 | 训练保持 DDIM；推理若需加速再试 DPM-Solver++（solver_order=2） |

---

## 五、文献与参考

- Improved DDPM（cosine schedule）
- *Debiasing Scores and Prompts of 2D Diffusion for Robust Text-to-3D*（grad clip）
- DPM-Solver++（高阶采样器与 guided 稳定性）
- SDS / VSD / RewardSDS 等（3D 生成中梯度与时间步加权）

---

## 六、本项目中可改动的具体位置

1. **3D 引导调度与时间步**  
   - `threestudio/models/guidance/stable_zero123_unified_guidance.py`  
   - `configure()` 中 `DDIMScheduler.from_config(..., beta_schedule="scaled_linear", ...)` 可改为 `"cosine"` 仅当确认 Zero123 预训练一致时。  
   - `update_step()` 中 `min_step` / `max_step` 由 `min_step_percent` / `max_step_percent` 计算；在对应 config yaml 中改 percent 即可。

2. **2D 引导**  
   - `stable_diffusion_reference_guidance.py`：scheduler 来自预训练；时间步与 grad_clip 在 config 中设置。

3. **LDM 训练（若存在）**  
   - `extern/ldm_zero123/models/diffusion/ddpm.py`：`register_schedule(..., beta_schedule="linear"|"cosine", linear_end=...)`  
   - `extern/ldm_zero123/modules/diffusionmodules/util.py`：`make_beta_schedule` 已支持 linear/cosine/sqrt_linear/sqrt。

4. **配置文件**  
   - 各 `configs/dynamic123-*.yaml` 中 `guidance_3d.min_step_percent` / `max_step_percent`、`guidance.grad_clip`、`guidance_3d.guidance_scale` 等。

按上述顺序调整，可在不改变整体架构的前提下明显提升单视图 3D 扩散训练的稳定性。

---

## 七、专利方法实现（训练稳定性增强）

本章节记录已实现的专利方法，用于解决背部变黑、纹理偏离等问题。

### 7.1 视角相关的三角函数缩放

**公式**: λ(θ) = λ_min + α · sin^β(θ/2)

**参数说明**:
- θ: 方位角（0-180度）
- λ_min: 正面视图的最小guidance scale（默认7.0）
- λ_max: 背面视图的最大guidance scale（用户配置）
- α = λ_max - λ_min
- β: 控制增长曲线形状（推荐0.6）

**β参数效果**:
- β < 1: 前期增长快，后期平缓（推荐，避免背部过高）
- β = 1: 标准sin曲线
- β > 1: 前期增长慢，后期加速

**效果**:
- 正面(θ=0): λ = λ_min，保持参考图一致性
- 背面(θ=180°): λ = λ_max，但增长曲线更平缓

**配置参数**:
```yaml
use_dynamic_scale: true
dynamic_scale_beta: 0.6
dynamic_scale_min_gs: 7.0
```

### 7.2 时间步退火

**目的**: 在训练后期逐渐降低guidance scale，防止过拟合和纹理失真。

**退火曲线**:
- step 0-5000: ratio = 1.0 (无变化)
- step 5000-15000: ratio 线性衰减 1.0 → 0.5
- step 15000+: ratio = 0.5 (最小值)

**配置参数**:
```yaml
use_timestep_anneal: true
timestep_anneal_start: 5000
timestep_anneal_end: 15000
guidance_scale_min_ratio: 0.5
```

### 7.3 CLIP相似度动态调节

**公式**: λ_CLIP = α · ln(1 + β · ReLU(ΔS_CLIP))

**原理**: 当生成质量提升快时增强引导，提升放缓时平滑引导力度。

**参数说明**:
- α (clip_dynamic_alpha): 缩放系数，默认5.0
- β (clip_dynamic_beta): 对数函数缩放系数，默认10.0
- ReLU: 确保只有正向改进才增加scale
- ln: 对数函数实现软饱和

**配置参数**:
```yaml
use_clip_dynamic: false  # 默认关闭，需要CLIP模型支持
clip_dynamic_alpha: 5.0
clip_dynamic_beta: 10.0
clip_sliding_window: 10
```

### 7.4 VSD模式适配

**特殊处理**: VSD模式使用两个模型
- **Teacher模型**: 使用动态guidance scale（可选）
- **Phi模型**: 默认使用固定scale（避免训练不稳定）

**原因**: Phi模型在训练过程中不断更新参数，如果guidance scale动态变化会导致训练目标不稳定。

**配置参数**:
```yaml
vsd_phi_use_dynamic_scale: false  # Phi模型默认不使用动态scale
```

### 7.5 实施优先级建议

| 优先级 | 方法 | 效果 | 复杂度 |
|--------|------|------|--------|
| 高 | 三角函数缩放 | 显著减少背部变黑 | 低 |
| 高 | 时间步退火 | 提高后期稳定性 | 低 |
| 中 | 时间步范围调整 | 减少高噪声区梯度方差 | 低 |
| 中 | 梯度裁剪 | 抑制梯度尖峰 | 低 |
| 低 | CLIP动态调节 | 自适应调节 | 中 |

---

## 八、更新记录

- 2026-03-22: 添加第七章"专利方法实现"
- 2026-03-22: 添加第八章"更新记录"
