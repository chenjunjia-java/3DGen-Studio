# Story 1.5: VSD模式适配

Status: done

## Story

As a 算法开发者,
I want 在VSD模式下正确处理动态guidance scale,
So that 使用VSD损失时不会因动态scale导致训练不稳定.

## Acceptance Criteria

1. **AC1: Config参数扩展**
   - Given Config dataclass
   - When 添加VSD适配参数
   - Then 应包含 `vsd_phi_use_dynamic_scale: bool = False` ✅ 已添加

2. **AC2: Teacher模型使用动态scale**
   - Given VSD模式的teacher分支（get_eps_pretrain）
   - When 计算噪声预测
   - Then teacher模型应使用动态guidance scale ✅ 已实现

3. **AC3: Phi模型使用固定scale**
   - Given VSD模式的phi分支（get_eps_phi）
   - When 计算噪声预测
   - Then phi模型默认使用固定scale（避免训练不稳定）✅ 已验证
4. **AC4: 日志输出**
   - Given VSD模式启用
   - When 训练开始
   - Then 应输出日志说明VSD模式下的scale使用情况 ✅ 已添加

## Tasks / Subtasks

- [x] Task 1: 在Config中添加vsd_phi_use_dynamic_scale参数 (AC: #1)
- [x] Task 2: 修改get_eps_pretrain使用动态scale (AC: #2)
- [x] Task 3: 确保get_eps_phi使用固定scale (AC: #3)
- [x] Task 4: 添加VSD模式日志输出 (AC: #4)

## Dev Notes

### VSD模式说明

VSD (Variational Score Distillation) 使用两个模型：
- **Teacher模型**: 预训练的扩散模型，用于计算SDS梯度
- **Phi模型**: LoRA在线训练的模型，用于估计分布

### 为什么Phi不用动态scale？

Phi模型在训练过程中不断更新参数。如果guidance scale动态变化，会导致：
1. 训练目标不稳定
2. LoRA难以收敛
3. 梯度方向不一致

### 实现要点

```python
# get_eps_pretrain - Teacher分支
def get_eps_pretrain(self, ...):
    # Teacher使用动态scale
    if self.cfg.use_dynamic_scale:
        gs = self.adaptive_angle_scale(azimuth, min_gs, max_gs, beta)
    else:
        gs = guidance_scale
    noise_pred = noise_pred_uncond + gs * diff
    return noise_pred

# get_eps_phi - Phi分支
def get_eps_phi(self, ...):
    # Phi使用固定scale
    if self.cfg.vsd_phi_use_dynamic_scale:
        gs = dynamic_gs  # 可选启用
    else:
        gs = self.cfg.vsd_guidance_scale_phi  # 固定值
    noise_pred = noise_pred_uncond + gs * diff
    return noise_pred
```

### 依赖

- Story 1.1 (三角函数缩放)
- Story 1.2 (时间步退火)
- Story 1.3 (CLIP动态调节)

### 参考文献

- [Source: training-stability-epics.md - Story 1.5]

## Dev Agent Record

### Agent Model Used

GLM-5[1m] (Claude Code)

### Completion Notes List

1. **Config参数添加**: 添加 `vsd_phi_use_dynamic_scale: bool = False`
2. **Teacher模型**: get_eps_pretrain已使用动态guidance_scale参数（由forward传递）
3. **Phi模型**: get_eps_phi使用固定的 `vsd_guidance_scale_phi`（默认1.0）
4. **VSD日志**: 在configure()中添加VSD模式配置日志

### File List

- `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py` (modified)
  - Config: 添加vsd_phi_use_dynamic_scale参数 (line 102)
  - configure: 添加VSD模式日志 (lines 234-239)

## Change Log

- 2026-03-22: 完成Story 1.5实现，所有AC满足
