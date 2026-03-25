# Story 1.2: 实现时间步退火机制

Status: done

## Story

As a 算法开发者,
I want 在训练后期逐渐降低guidance scale,
So that 防止过拟合和纹理失真.

## Acceptance Criteria

1. **AC1: Config参数扩展**
   - Given `stable_zero123_unified_guidance.py` 的 Config dataclass
   - When 添加新参数
   - Then 应包含:
     - `timestep_anneal_start: int = 5000`
     - `timestep_anneal_end: int = 15000`
     - `guidance_scale_min_ratio: float = 0.5`
     - `use_timestep_anneal: bool = True`

2. **AC2: 退火计算逻辑**
   - Given 当前 global_step < timestep_anneal_start
   - When 计算退火后的scale
   - Then 返回原始 guidance_scale (无变化)

3. **AC3: 退火过程**
   - Given global_step 在 [anneal_start, anneal_end] 范围内
   - When 计算退火后的scale
   - Then guidance_scale 线性衰减
   - And progress = (step - start) / (end - start)
   - And annealed_ratio = 1.0 - progress * (1.0 - min_ratio)

4. **AC4: 退火完成**
   - Given global_step >= timestep_anneal_end
   - When 计算退火后的scale
   - Then 返回 guidance_scale * min_ratio (默认0.5倍)

5. **AC5: forward方法集成**
   - Given `forward` 方法计算动态guidance_scale后
   - When 应用时间步退火
   - Then 应在角度缩放之后、传递给get_eps_pretrain之前应用退火

## Tasks / Subtasks

- [x] Task 1: 扩展Config参数 (AC: #1)
  - [x] 1.1 添加 `timestep_anneal_start: int = 5000`
  - [x] 1.2 添加 `timestep_anneal_end: int = 15000`
  - [x] 1.3 添加 `guidance_scale_min_ratio: float = 0.5`
  - [x] 1.4 添加 `use_timestep_anneal: bool = True`

- [x] Task 2: 实现退火方法 (AC: #2, #3, #4)
  - [x] 2.1 添加 `get_timestep_annealed_guidance_scale` 方法
  - [x] 2.2 实现线性退火逻辑

- [x] Task 3: 集成到forward方法 (AC: #5)
  - [x] 3.1 在forward方法中获取global_step参数
  - [x] 3.2 在角度缩放后应用时间步退火
  - [x] 3.3 确保VSD和SDS路径都应用退火

- [x] Task 4: 添加日志输出
  - [x] 4.1 每100步输出当前退火比例

## Dev Notes

### 参考实现

2D guidance (`stable_diffusion_reference_guidance.py`) 已有完整实现，可直接参考：

```python
def get_timestep_annealed_guidance_scale(self, base_scale: float, global_step: int) -> float:
    """
    时间步退火的guidance scale（提高训练稳定性）
    """
    start_step = self.cfg.timestep_anneal_start
    end_step = self.cfg.timestep_anneal_end
    min_ratio = self.cfg.guidance_scale_min_ratio

    if global_step < start_step:
        return base_scale

    if global_step >= end_step:
        return base_scale * min_ratio

    # 线性退火
    progress = (global_step - start_step) / (end_step - start_step)
    annealed_ratio = 1.0 - progress * (1.0 - min_ratio)

    return base_scale * annealed_ratio
```

### 实现要点

1. **修改位置**: `stable_zero123_unified_guidance.py`
   - Config: 第46-83行
   - forward方法: 第597-722行

2. **参数默认值**:
   - `timestep_anneal_start`: 5000 (开始退火的步数)
   - `timestep_anneal_end`: 15000 (退火完成的步数)
   - `guidance_scale_min_ratio`: 0.5 (最小比例)
   - `use_timestep_anneal`: True (开关)

3. **global_step获取**:
   - forward方法已支持 `**kwargs`
   - 可通过 `kwargs.get("global_step", 0)` 获取

4. **与Story 1.1的配合**:
   - 本Story独立于Story 1.1
   - 退火应在角度缩放**之后**应用
   - 顺序: 角度缩放 → 时间步退火 → 传递给get_eps_pretrain

### 退火曲线示例

```
step: 0-5000     → ratio: 1.0 (无变化)
step: 5000       → ratio: 1.0 (开始退火)
step: 10000      → ratio: 0.75 (中间值)
step: 15000+     → ratio: 0.5 (最小值)
```

### Project Structure Notes

- 目标文件: `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py`
- 参考文件: `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_diffusion_reference_guidance.py` (第442-469行)

### References

- [Source: 专利 7a5c5ab1cf947678_local.md - 时间步退火参数]
- [Source: diffusion-training-stability-analysis.md - 3.4 梯度裁剪]
- [Source: stable_diffusion_reference_guidance.py#L442-L469 - get_timestep_annealed_guidance_scale实现]

## Dev Agent Record

### Agent Model Used

GLM-5[1m] (Claude Code)

### Debug Log References

- 退火日志输出: 每100步输出退火比例和退火后的guidance scale
- 日志格式: `[TimestepAnneal] step=X anneal_ratio=Y gs_annealed=Z`

### Completion Notes List

1. **Config参数扩展完成**: 添加了4个新配置参数
   - `use_timestep_anneal: bool = True` - 功能开关
   - `timestep_anneal_start: int = 5000` - 开始退火步数
   - `timestep_anneal_end: int = 15000` - 退火完成步数
   - `guidance_scale_min_ratio: float = 0.5` - 最小比例

2. **退火方法实现**: 添加`get_timestep_annealed_guidance_scale`方法
   - 线性退火逻辑: progress = (step - start) / (end - start)
   - annealed_ratio = 1.0 - progress * (1.0 - min_ratio)

3. **forward方法集成**: 在角度缩放之后应用退火
   - 确保VSD和SDS路径都使用退火后的guidance scale

4. **日志输出添加**: 每100步输出退火信息（仅在退火期间）

### File List

- `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py` (modified)
  - Config: 添加时间步退火参数 (lines 91-95)
  - get_timestep_annealed_guidance_scale: 新增方法 (lines 439-469)
  - forward: 集成退火逻辑 (lines 719-735)

## Change Log

- 2026-03-22: 完成Story 1.2实现，所有AC满足
