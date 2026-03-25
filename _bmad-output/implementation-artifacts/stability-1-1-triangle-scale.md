# Story 1.1: 实现视角相关的三角函数缩放

Status: done

## Story

As a 算法开发者,
I want 在3D guidance中使用三角函数缩放替代线性缩放,
So that 背面视图的guidance scale增长更平缓，避免变黑问题.

## Acceptance Criteria

1. **AC1: Config参数扩展**
   - Given `stable_zero123_unified_guidance.py` 的 Config dataclass
   - When 添加新参数
   - Then 应包含 `dynamic_scale_beta: float = 0.6`
   - And 应包含 `use_dynamic_scale: bool = True` (开关控制)

2. **AC2: 动态scale计算**
   - Given `forward` 方法接收 azimuth 参数
   - When 调用 `get_eps_pretrain`
   - Then guidance_scale 应使用公式 λ(θ) = λ_min + α · sin^β(θ/2) 动态计算
   - And 使用已有的 `adaptive_angle_scale` 方法

3. **AC3: 参数边界**
   - Given θ=0 (正面视图)
   - When 计算动态scale
   - Then guidance_scale = λ_min (保持参考图一致性)
   - Given θ=π (背面视图)
   - When 计算动态scale
   - Then guidance_scale = λ_max = guidance_scale

4. **AC4: β参数效果**
   - Given β=0.6 (默认值)
   - When 绘制scale曲线
   - Then 曲线应前期增长快、后期平缓
   - And 避免背部guidance scale过高

## Tasks / Subtasks

- [x] Task 1: 扩展Config参数 (AC: #1)
  - [x] 1.1 在 Config dataclass 中添加 `dynamic_scale_beta: float = 0.6`
  - [x] 1.2 在 Config dataclass 中添加 `use_dynamic_scale: bool = True`

- [x] Task 2: 实现动态scale计算逻辑 (AC: #2, #3, #4)
  - [x] 2.1 在 `forward` 方法中，检查 `use_dynamic_scale` 开关
  - [x] 2.2 如果启用，调用 `adaptive_angle_scale` 计算动态guidance_scale
  - [x] 2.3 将计算结果传递给 `get_eps_pretrain`
  - [x] 2.4 确保batch中每个样本根据其azimuth独立计算

- [x] Task 3: 添加日志输出 (AC: #2)
  - [x] 3.1 添加可选的debug日志，输出当前guidance_scale值

## Dev Notes

### 关键发现

1. **已存在的方法**: `adaptive_angle_scale` 方法已在第397-425行实现，但**未被使用**！
   ```python
   def adaptive_angle_scale(self, azimuth, min_value, max_value, beta=1.0):
       # 公式: λ(θ) = λ_min + α * sin^β(θ/2)
       azimuth_abs = torch.abs(azimuth)
       theta_rad = torch.deg2rad(azimuth_abs)
       alpha = max_value - min_value
       sin_factor = torch.sin(theta_rad / 2).pow(beta)
       return min_value + alpha * sin_factor
   ```

2. **当前实现问题**: `forward` 方法（第597行）直接传递 `guidance_scale` 给 `get_eps_pretrain`，未使用动态计算

3. **参考实现**: `stable_diffusion_reference_guidance.py` 已有完整实现（第472-527行），可作为参考

### 实现要点

1. **修改位置**: `stable_zero123_unified_guidance.py`
   - Config: 第46-83行
   - forward方法: 第597-722行

2. **参数设置**:
   - `λ_min` = 固定值 (建议7.0，与2D guidance一致)
   - `λ_max` = `self.cfg.guidance_scale` (用户配置的值)
   - `β` = `self.cfg.dynamic_scale_beta` (默认0.6)

3. **batch处理**: azimuth是batch tensor，需要逐样本计算
   ```python
   # 示例实现
   if self.cfg.use_dynamic_scale:
       min_gs = 7.0  # 正面最小guidance scale
       max_gs = self.cfg.guidance_scale
       dynamic_gs = self.adaptive_angle_scale(
           azimuth, min_gs, max_gs, beta=self.cfg.dynamic_scale_beta
       )
   else:
       dynamic_gs = guidance_scale if guidance_scale is not None else self.cfg.guidance_scale
   ```

### 专利方法参考

**公式**: λ(θ) = λ_min + α · sin^β(θ/2)

**β参数说明**:
- β < 1: 前期增长快，后期平缓（**推荐**，避免背部过高）
- β = 1: 标准sin曲线
- β > 1: 前期增长慢，后期加速

### Project Structure Notes

- 目标文件: `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py`
- 参考文件: `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_diffusion_reference_guidance.py`
- 配置文件: `application/Scripts/algorithm/DS3D/configs/dynamic123-refine.yaml`

### References

- [Source: 专利 7a5c5ab1cf947678_local.md - 视角驱动的三角函数缩放策略]
- [Source: diffusion-training-stability-analysis.md - 3.3 时间步范围]
- [Source: stable_diffusion_reference_guidance.py#L363-L391 - adaptive_angle_scale实现]
- [Source: stable_diffusion_reference_guidance.py#L472-L527 - get_dynamic_guidance_scale实现]

## Dev Agent Record

### Agent Model Used

GLM-5[1m] (Claude Code)

### Debug Log References

- 动态scale计算日志输出: 每100步输出一次azimuth平均值和guidance scale信息
- 日志格式: `[DynamicScale] step=X azimuth_mean=Y° gs_avg=Z (min=A, max=B, β=C)`

### Completion Notes List

1. **Config参数扩展完成**: 添加了3个新配置参数
   - `use_dynamic_scale: bool = True` - 功能开关
   - `dynamic_scale_beta: float = 0.6` - β参数控制曲线形状
   - `dynamic_scale_min_gs: float = 7.0` - 正面视图最小guidance scale

2. **动态scale计算实现**: 在forward方法中集成adaptive_angle_scale
   - 当use_dynamic_scale=True时，使用公式 λ(θ) = λ_min + α · sin^β(θ/2)
   - 每个batch样本根据其azimuth独立计算
   - 正确传递dynamic_gs给get_eps_pretrain

3. **日志输出添加**: 每100步输出debug信息
   - 包含azimuth平均值、平均guidance scale、配置参数

### File List

- `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py` (modified)
  - Config: 添加动态scale相关参数 (lines 84-88)
  - forward: 添加动态scale计算逻辑和日志 (lines 644-664)

## Change Log

- 2026-03-22: 完成Story 1.1实现，所有AC满足
- 2026-03-22: 代码审查通过，修复4个patch问题（参数验证、类型检查、GPU同步优化）

## Senior Developer Review (AI)

**Review Date:** 2026-03-22
**Review Outcome:** ✅ Approved (after patches)

### Action Items

- [x] 添加beta参数验证 (beta <= 0 检查)
- [x] 添加min/max配置验证 (min_gs >= max_gs 检查)
- [x] 使用isinstance替代hasattr检查
- [x] 使用.item()避免GPU同步点
