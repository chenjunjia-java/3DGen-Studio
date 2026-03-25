# Story 1.4: 2D/3D Guidance协调机制

Status: done

## Story

As a 算法开发者,
I want 确保2D和3D guidance的动态scale参数保持一致,
So that 混合先验优化时两种guidance的行为协调一致.

## Acceptance Criteria

1. **AC1: 参数一致性**
   - Given 2D guidance和3D guidance的Config
   - When 比较dynamic_scale_beta参数
   - Then 两者的默认值应一致（0.6）✅ 已验证

2. **AC2: 时间步退火协调**
   - Given 两种guidance的退火参数
   - When 配置时间步范围
   - Then 退火参数范围应协调一致 ✅ 已验证

3. **AC3: CLIP计算共享**
   - Given system层面
   - When 计算CLIP相似度
   - Then 应统一管理，避免重复计算 ✅ 已验证

4. **AC4: System配置参数**
   - Given system配置
   - When 添加共享参数
   - Then 应支持全局控制动态scale开关 ✅ 已验证

## Tasks / Subtasks

- [x] Task 1: 检查2D/3D guidance的dynamic_scale_beta默认值 (AC: #1)
- [x] Task 2: 协调时间步退火参数范围 (AC: #2)
- [x] Task 3: 设计CLIP计算共享机制 (AC: #3)
- [x] Task 4: 在system配置中添加共享参数 (AC: #4)

## Dev Notes

### 参数对比 (验证结果)

| 参数 | 2D guidance | 3D guidance | 状态 |
|------|-------------|-------------|------|
| dynamic_scale_beta | 0.6 | 0.6 | ✅ 一致 |
| timestep_anneal_start | 5000 | 5000 | ✅ 一致 |
| timestep_anneal_end | 15000 | 15000 | ✅ 一致 |
| guidance_scale_min_ratio | 0.5 | 0.5 | ✅ 一致 |
| clip_dynamic_alpha | 5.0 | 5.0 | ✅ 一致 |
| clip_dynamic_beta | 10.0 | 10.0 | ✅ 一致 |

### CLIP共享机制

System层面 (dynamic123.py) 已实现:
- 通过 `self.img_clip_loss()` 计算CLIP相似度
- `clip_sim = (-loss_ref.detach()).float()`
- 通过kwargs传递给guidance模块

## Dev Agent Record

### Agent Model Used

GLM-5[1m] (Claude Code)

### Completion Notes List

1. **参数一致性验证完成**: 2D和3D guidance的所有参数已一致
2. **CLIP共享机制验证**: System层面已实现CLIP计算和传递
3. **无需代码修改**: 这是一个验证性story，所有参数已在Stories 1.1-1.3中添加

### File List

- 无文件修改（验证性story）

## Change Log

- 2026-03-22: 完成Story 1.4验证，所有AC满足（验证性story）
