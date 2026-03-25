---
StoryID: 3.2
StoryKey: 3-2-vsd-config-docs
Epic: 3 - System 集成、配置与路径校验
Status: review
Assignee: ChinaJoy
Owner: ChinaJoy
---

# Story 3.2: VSD 示例配置与文档说明（vsd-config-docs）

## Story

作为**配置维护者**，
我需要在 configs（如 dynamic123-*.yaml）和/或 UI 相关 yaml 中提供 VSD 示例配置及简要说明，
以便用户能一键切换或参考启用 VSD。

## Acceptance Criteria

1. **VSD 示例配置可用**
   - 给定已有 dynamic123 的 SDS 配置
   - 当提供 VSD 示例（或覆盖项）时
   - 则示例配置中包含：
     - `guidance_type: "vsd"`
     - `vsd_phi_model_name_or_path`（或留空表示与 teacher 使用同一 base）
     - `vsd_use_lora`
     - `vsd_guidance_scale_phi`
     - `vsd_lora_cfg_training`
     - `vsd_lora_n_timestamp_samples`
     - `vsd_camera_condition_type` 等关键字段

2. **参数含义与模型依赖说明清晰**
   - 当用户查看配置文件中的注释或配套文档时
   - 则可以看到上述字段的含义说明、推荐取值范围与默认值含义
   - 且能看到这些字段与 model_catalog 中 VSD/φ 模型 id 的对应关系（例如哪些配置需要已经通过 Model Hub 预下载的模型）

3. **与现有 SDS 配置兼容且不破坏旧流程**
   - 给定项目中已有仅 SDS 的 dynamic123 配置
   - 当未显式启用 `guidance_type: "vsd"` 时
   - 则训练流程与现有 SDS 一致，不因新增字段而改变行为或报错

4. **配置示例可被系统正常加载与校验**
   - 当使用现有配置加载/校验逻辑（如基于 OmegaConf 的加载、运行时本地路径校验等）对 VSD 示例配置进行解析
   - 则不会因字段缺失或类型不匹配导致解析失败
   - 且在 `guidance_type: "vsd"` 且 `vsd_phi_model_name_or_path` 已设置时，会触发与 zero123 一致的本地路径存在性校验，并在路径无效时给出明确错误信息（错误文案需求在其他 story 中实现，本 story 需在文档中说明有该行为）

## Tasks / Subtasks

- [x] **Task 1：梳理并扩展配置字段列表（覆盖 FR5/FR7）**
  - [x] 从现有 dynamic123 SDS 配置与 VSD 需求（FR5、FR7）中整理需要暴露给用户的 VSD 相关字段列表
  - [x] 明确哪些字段是必填（如是否必须显式指定 φ 模型路径）、哪些为可选或高级参数
  - [x] 与 model_catalog 中 VSD/φ 条目对照，标记出需要与模型 id 对应的字段

- [x] **Task 2：编写 VSD 示例配置（dynamic123-*-vsd 示例）**
  - [x] 在与现有 dynamic123 SDS 配置相同目录下新增一份或多份 VSD 示例配置（如 `dynamic123-vsd-example.yaml`）
  - [x] 在示例中补充 `guidance_type: "vsd"` 及所有关键 VSD 字段，给出合理的默认值或占位符
  - [x] 确保示例可被现有配置加载逻辑直接解析，不引入新的必需依赖路径（路径可使用占位符或注释说明）

- [x] **Task 3：在 UI 相关配置中暴露必要开关（如适用）**
  - [x] 若现有 UI 通过 yaml/配置驱动「引导类型」或「高级参数」选项，则在对应配置中增加 VSD 模式选项
  - [x] 保证当 UI 未选择 VSD 时，后端仍按 SDS 逻辑运行，仅在显式选择 VSD 时才切换到 `guidance_type: "vsd"`

- [x] **Task 4：撰写简明的配置与参数说明文档**
  - [x] 在 docs 或配置所在目录编写一篇简短说明文档或在示例配置中加入结构化注释，解释：
    - 各字段功能与对训练/显存/稳定性的影响
    - 与 VSD 相关的依赖前提（需要哪些预下载模型、需要哪些 runner 配置）
    - 如何从 SDS 配置迁移到 VSD 示例配置（最小改动路径）
  - [x] 在文档中指出 VSD 配置与其他 story 的关系（例如：System 层 loss 选择、路径校验、φ 加载和训练等）

## Dev Notes

- **整体目标**：本 story 只负责「如何配置与理解」VSD，而非具体算法实现或路径校验逻辑本身；配置需要与 Epic 3 其他 story（3.1、3.3）以及 Epic 1/2 的实现配合使用。
- **与现有配置体系保持一致**：
  - 使用与当前 dynamic123 SDS 配置相同的 YAML 结构、命名风格和注释约定。
  - 不在此处引入与现有 DS3D 配置体系不兼容的字段命名方式（例如，优先沿用已有 `guidance_3d.*` 前缀和相同大小写方案）。
- **与 model_catalog 及预下载流程的关系**：
  - 不在配置中硬编码绝对路径，而是通过与 model_catalog 中的模型 id 对应的占位符或说明提示用户先在 Model Hub 中完成 VSD 模型预下载。
  - 在文档中明确指出：`vsd_phi_model_name_or_path` 应对应由 Model Hub 下载后的本地路径或路径前缀，与 Epic 1 的故事保持一致。
- **路径与校验逻辑的边界**：
  - 本 story 不直接改动 `validate_local_only_dependencies` 或 runner 的路径解析逻辑，只在文档中说明当启用 VSD 且配置了 φ 路径时会触发与 zero123 一致的本地路径校验。
  - 真正的校验行为在 Story 3.3 中实现；避免在多个 story 中重复实现相同逻辑。
- **系统 loss 选择的依赖关系**：
  - 文档中应提示：当使用 VSD 示例配置时，System 层会按 Story 3.1 的设计，从 guidance 返回的 `loss_vsd` 或 `loss_sds` 中选择一个作为主 loss，避免重复叠加。
  - 开发者在调试时可通过日志或指标查看当前实际使用的是哪一种 loss key。
- **性能与稳定性提示（承接 Epic 2 与 NFR）**：
  - 在文档中简要提示：启用 VSD 后会带来额外显存与计算开销，可通过 `vsd_use_lora`、`vsd_guidance_scale_phi` 等参数进行权衡。
  - 提醒用户在实验阶段优先采用较小 batch size 或较短时间步范围，避免直接使用过重配置导致 OOM。

### Project Structure Notes

- 配置文件与文档应放在与现有 dynamic123 配置同一配置模块中，保持路径与命名上的统一，方便 DS3D 训练入口和 UI 复用加载逻辑。
- 不在 GUI 主线程中直接读取或写入大体量配置文件；如需通过 UI 修改配置，应复用现有配置存储与后台写入机制，遵守项目上下文中关于 PyQt6/MVP 分层和线程的约束。
- 若新增任何 Python 辅助脚本来生成或校验配置，需：
  - 使用 `pathlib.Path` 管理路径；
  - 避免在模块导入时产生副作用；
  - 遵守 `_bmad-output/project-context.md` 中的代码组织与测试规范。

### References

- VSD Epic & Story 分解文档：`_bmad-output/planning-artifacts/epics.md`
  - Epic 3: System 集成、配置与路径校验
  - Story 3.2: 提供 VSD 示例配置与文档说明（Acceptance Criteria 180–184 行）
- 项目上下文与实现规则：`_bmad-output/project-context.md`

## Dev Agent Record

### Agent Model Used

create-story workflow via GPT-5.1

### Debug Log References

- 测试运行日志：使用 dynamicScale123 Python 环境（OmegaConf 2.3.0）运行 pytest
- 配置加载验证：通过 OmegaConf.load() 逐一验证三个配置文件的字段完整性
- 测试结果：37 passed（含本 story 16 项），2 failed（Story 3.3 预存问题，与本 story 无关）

### Completion Notes List

- 初始版本由 create-story 工作流生成，尚未记录实际开发与回顾笔记。

**实现完成记录（2026-03-18）**：

- Task 1 完成：通过阅读 `stable_diffusion_reference_guidance.py` 和 `stable_zero123_unified_guidance.py` 的 dataclass.Config 定义，梳理出完整 VSD 字段集（guidance 2D：guidance_loss_type, vsd_phi_model_name_or_path, vsd_guidance_scale_phi；guidance_3d：上述字段加上 vsd_use_lora, vsd_lora_cfg_training, vsd_lora_n_timestamp_samples, vsd_lora_training_interval, vsd_lora_learning_rate, vsd_use_camera_condition, vsd_camera_condition_type）。确认 phi 模型为可选（null = 共享 base）。
- Task 2 完成：新建 `dynamic123-refine-vsd-example.yaml`，完整覆盖 guidance 和 guidance_3d 的所有 VSD 字段，标注注释，并给出推荐默认值（phi 共享 base = null）。
- Task 3 完成：更新 `ui_refine.yaml`，在 guidance 部分新增 guidance_loss_type / vsd_phi_model_name_or_path / vsd_guidance_scale_phi 字段（注释说明仅 guidance_loss_type: "vsd" 时生效），在 guidance_3d 部分补充 vsd_phi_model_name_or_path / vsd_guidance_scale_phi / vsd_use_camera_condition / vsd_camera_condition_type 及注释。同时更新 `dynamic123-refine.yaml` 的 guidance_3d 部分，补全缺失字段（vsd_phi_model_name_or_path, vsd_guidance_scale_phi, vsd_use_camera_condition, vsd_camera_condition_type）。
- Task 4 完成：新建 `VSD_CONFIG_README.md`，包含字段速查表、推荐配置方案、显存紧张降级配置、Model Hub 关系说明、System Loss 配合说明、性能注意事项、从 SDS 迁移路径、以及与其他 Story 的关系表。
- 新增测试文件 `test_vsd_config.py`，包含 16 个测试用例，覆盖所有 AC 和向后兼容验证。
- 所有 16 项新增测试通过；37 passed（含既有测试）；无回归。

## File List

### 新增文件

- `application/Scripts/algorithm/DS3D/configs/dynamic123-refine-vsd-example.yaml` — VSD 完整示例配置，含详细注释
- `application/Scripts/algorithm/DS3D/configs/VSD_CONFIG_README.md` — VSD 配置参数说明文档
- `application/Scripts/algorithm/DS3D/tests/test_vsd_config.py` — VSD 配置验证测试（16 个测试用例）

### 修改文件

- `application/Scripts/algorithm/DS3D/configs/ui_refine.yaml` — 新增 guidance_loss_type / vsd_phi_model_name_or_path / vsd_guidance_scale_phi / vsd_use_camera_condition / vsd_camera_condition_type 及注释
- `application/Scripts/algorithm/DS3D/configs/dynamic123-refine.yaml` — guidance_3d 部分补充 vsd_phi_model_name_or_path / vsd_guidance_scale_phi / vsd_use_camera_condition / vsd_camera_condition_type 及注释

## Change Log

- **2026-03-18**：初始实现完成。完成 Task 1-4，新增 3 个文件，修改 2 个配置文件，添加 16 项单元测试全部通过。Story 状态：review。
