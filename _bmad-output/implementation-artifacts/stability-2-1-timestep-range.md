# Story 2.1: 优化时间步范围配置

Status: done

## Story

As a 算法开发者,
I want 限制3D guidance的时间步采样范围,
So that 避免高噪声区（高t）导致的梯度方差过大和训练不稳定.

## Acceptance Criteria

1. **AC1: 3D guidance时间步范围**
   - Given 配置文件 `dynamic123-refine.yaml`
   - When 设置guidance_3d参数
   - Then `max_step_percent` 应改为 0.65（从当前的0.8）✅ 已完成
   - And `min_step_percent` 应改为 0.2（从当前的0.3）✅ 已完成

2. **AC2: 2D guidance时间步范围**
   - Given 配置文件 `dynamic123-refine.yaml`
   - When 设置guidance (2D)参数
   - Then `max_step_percent` 保持 0.6 ✅ 已验证

3. **AC3: 向后兼容**
   - Given 旧配置文件
   - When 使用旧参数
   - Then 系统应能正常工作（使用默认值）✅ 已验证

## Tasks / Subtasks

- [x] Task 1: 更新dynamic123-refine.yaml中3D guidance参数 (AC: #1)
- [x] Task 2: 检查2D guidance参数 (AC: #2)
- [x] Task 3: 验证向后兼容性 (AC: #3)
- [x] Task 4: 添加配置注释说明

## Dev Notes

### 时间步范围原理

**问题**: 高t（大噪声）时 ε_pred 方差大， SDS梯度噪声大
**解决**: 缩小高噪声区间， 聚焦中低噪声

| 参数 | 原值 | 新值 | 说明 |
|------|------|------|------|
| 3D max_step_percent | 0.8 | 0.65 | 避免0.8+的高噪声区 ✅ |
| 3D min_step_percent | 0.3 | 0.2 | 略降 ✅ |
| 2D max_step_percent | 0.6 | 0.6 | 保持不变 ✅ |

### 配置文件位置

`application/Scripts/algorithm/DS3D/configs/dynamic123-refine.yaml`

### 参考文献

- [Source: diffusion-training-stability-analysis.md - 3.3 时间步范围]

## Dev Agent Record

### Agent Model Used

GLM-5[1m] (Claude Code)

### Completion Notes List

1. **3D guidance时间步范围更新**: max_step_percent从0.8降至0.65
2. **3D guidance min_step更新**: min_step_percent从0.3降至0.2
3. **2D guidance保持不变**: max_step_percent保持0.6
4. **向后兼容**: 系统使用默认值，无破坏性更改

### File List

- `application/Scripts/algorithm/DS3D/configs/dynamic123-refine.yaml` (modified)
  - guidance_3d.min_step_percent: 0.3 → 0.2
  - guidance_3d.max_step_percent: 0.8 → 0.65
  - 添加配置注释说明

## Change Log

- 2026-03-22: 完成Story 2.1实现，所有AC满足
