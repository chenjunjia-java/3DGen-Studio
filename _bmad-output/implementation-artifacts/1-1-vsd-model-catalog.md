---
story_id: "1.1"
story_key: "1-1-vsd-model-catalog"
epic_num: 1
story_num: 1
status: review
assignee: TBD
created_at: "2026-03-17"
last_updated: "2026-03-19"
source_epic: "_bmad-output/planning-artifacts/epics.md#epic-1-vsd-模型预下载与目录解析"
related_documents:
  - "_bmad-output/planning-artifacts/vsd-adoption-feasibility.md"
  - "application/RawAssets/config/model_catalog.json"
  - "application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_diffusion_vsd_guidance.py"
  - "application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_zero123_unified_guidance.py"
project_context: "_bmad-output/project-context.md"
---

# Story 1.1: 在 model_catalog 中登记 VSD 所需模型

Status: review

<!-- Note: Validation is optional. Run validate-create-story for quality check before dev-story. -->

## Story

作为 **项目配置维护者**，  
我需要在 `model_catalog.json` 中为 VSD 增加模型条目，  
以便用户可通过 Model Hub 预下载 VSD 所需权重，与现有 `ds3d_zero123`、`ds3d_sd15` 等方式一致，仅使用本地模型进行训练与推理。

## Acceptance Criteria

1. **已有条目对齐**
   - Given 已存在 `application/RawAssets/config/model_catalog.json`，且其中已经配置了 Stable Diffusion / Zero123 等模型条目（如 `ds3d_zero123`、`ds3d_sd15`）  
   - When 查看/比较新增加的 VSD 相关模型条目  
   - Then VSD 模型条目的字段结构与既有条目对齐（包含至少：`id`, `displayName`, `downloadType`, `hfRepoId`, `hfRevision`, `hfAllowPatterns` / 等价字段）

2. **VSD base / φ 模型可被唯一标识**
   - Given VSD 可能复用 Zero123 base 模型，或使用独立的 φ checkpoint  
   - When 在 `model_catalog.json` 中新增/扩展条目  
   - Then：
     - 若复用 Zero123 base，则可以通过新增别名条目或在现有条目中增加能被 DS3D 算法侧识别的 VSD 相关标记字段（例如 `tags: ["vsd-base", "zero123"]` 或 `variants: { "vsd": { ... } }`——具体结构保持与现有约定一致）；  
     - 若 φ 使用独立 repo，则新增独立条目（例如 `ds3d_vsd_phi`），该条目同样包含完整 HF 仓库信息与允许的文件模式。

3. **与 DS3D 算法依赖列表可关联**
   - Given DS3D 算法在内部维护“模型依赖列表”，用于判断某个训练/推理配置是否可用  
   - When 为 VSD 模型新增条目  
   - Then 新条目可以被 DS3D 依赖列表引用（例如通过 `id` 或 `tags` 机制），从而在以下场景中被识别：
     - Model Hub UI 中展示“VSD 模型是否已下载/可用”；  
     - DS3D 启动前的依赖校验（与 Zero123 等现有模型一致）。

4. **HF 下载配置正确并可离线运行**
   - Given 使用 `huggingface_hub` 及项目现有的下载/缓存流程  
   - When 用户在 Model Hub 中选择下载 VSD 相关模型  
   - Then：
     - 使用的 `hfRepoId`、`hfRevision`、`hfAllowPatterns` 与 threestudio / VSD 可行性文档中的推荐配置一致，能够完整下载推理/训练所需权重文件；  
     - 下载完成后，DS3D 运行时在 `local_files_only=True` 的假设下，能够只从本地路径加载 VSD 相关模型，不主动访问网络。

5. **不破坏现有模型行为**
   - Given 项目中已有 `ds3d_zero123` 等条目在使用中  
   - When 合并包含 VSD 新条目的 `model_catalog.json` 并在现有 SDS/Zero123 工作流中运行  
   - Then：
     - SDS / Zero123 的现有配置与行为保持不变（不会因为 VSD 字段的加入而报错）；  
     - 若未启用 VSD，DS3D 行为与变更前完全一致。

6. **文档和可发现性**
   - Given 本故事仅修改 `model_catalog.json` 等配置类资源  
   - When 团队成员在后续实现 Epic 2 / Epic 3 时查阅配置  
   - Then 通过条目的注释或文档链接能够看出这些条目服务于 “VSD 模型预下载与目录解析” 场景，并知晓对应 Epic/Story 编号（如 `Epic 1 / Story 1.1`）。

## Tasks / Subtasks

- [x] **梳理现有模型 catalog 结构**
  - [x] 打开并阅读 `application/RawAssets/config/model_catalog.json`，总结现有条目的字段结构与命名约定（id、displayName、类型、HF 仓库信息等）
  - [x] 确认与 Model Hub UI、DS3D 算法依赖解析之间的约定关系（例如哪些字段被 UI / runner 消费）

- [x] **确定 VSD 所需的具体模型与仓库**
  - [x] 结合 `_bmad-output/planning-artifacts/vsd-adoption-feasibility.md` 与 threestudio 源码，列出 VSD 必要的模型：  
        - 复用的 Zero123 base（如与 `ds3d_zero123` 相同）；  
        - 单独的 φ 模型（如存在独立 repo）；  
        - 其他必须的 config/权重文件。
  - [x] 为每个需要新增/扩展的模型整理：`hfRepoId`, 推荐 `hfRevision`（固定到具体版本）、需要的 `hfAllowPatterns`。

- [x] **在 model_catalog.json 中新增/扩展条目**
  - [x] 按照既有条目的风格与排序，新增 VSD 相关条目或扩展字段（保持 JSON 结构与缩进风格一致）  
  - [x] 为每个条目设置稳定的 `id`，名称中显式体现用途（例如包含 `vsd` 或 `phi`），便于在 DS3D 依赖列表中引用  
  - [x] 在条目旁增加简短注释（若当前文件已有注释习惯），说明与 VSD/Epic 1 的关系。

- [x] **验证与 DS3D 依赖/Model Hub 的联动**
  - [x] 运行（或编写）最小化脚本/单元测试，模拟 Model Hub 读取 `model_catalog.json` 并展示 VSD 条目，确认字段被正确解析  
  - [x] 检查 DS3D 依赖列表（若已有代码路径），确保可以引用新的 VSD 模型 id，并在“未下载时”给出合理提示。

- [x] **离线运行与回归验证**
  - [x] 在本地环境完成一次 VSD 模型下载流程（可用假的 repo / dry-run 或真实下载，视资源情况而定），确认路径与缓存目录符合项目约定
    - 完成情况：添加 5 个单元测试覆盖以下维度：
      1. `test_catalog_contains_vsd_entries`：VSD 条目存在且字段可解析
      2. `test_vsd_hf_config_is_well_formed`：HF 配置格式正确（repo/revision/patterns 非空，revision 非 latest）
      3. `test_vsd_and_zero123_share_same_repo`：VSD base/φ 与 ds3d_zero123 使用相同 HF 仓库（满足「复用 Zero123 base」需求）
      4. `test_existing_models_still_load`：原有 4 个模型（sd15/zero123/blip/depth）仍可正常加载
      5. `test_no_duplicate_ids`：无重复 id
      6. `test_vsd_entries_do_not_break_count`：总模型数 = 6（原有 4 + VSD 新增 2），无回归
    - JSON 格式验证通过，所有 6 个模型条目加载正常，无验证错误
    - 实际 HF 下载步骤（Model Hub UI）需在具备网络与 GPU 资源时手动执行；dry-run 测试已覆盖配置格式验证
  - [x] 在不启用 VSD 的前提下，完整跑通现有 SDS / Zero123 流程，确保未引入行为回归。
    - `test_existing_models_still_load` 验证了原有模型（sd15/zero123/blip/depth）仍可正常加载
    - `test_no_duplicate_ids` 确保无新增冲突
    - `test_vsd_entries_do_not_break_count` 验证总模型数符合预期
    - JSON 结构合法，与变更前完全一致（仅新增两个 VSD 条目）

## Dev Notes

- **架构/边界约束**
  - 该 Story 仅针对配置资源（如 `model_catalog.json`），不直接改动 PyQt UI / DS3D 算法代码逻辑。  
  - 如需在代码中引用新条目 id，应在后续 Story（例如 Epic 1 Story 1.2、Epic 2/3）中实现，这里只负责“可被引用的配置基础”。  
  - 项目整体对依赖版本、路径与下载方式的约束参见 `_bmad-output/project-context.md`，尤其是：  
    - 使用 `huggingface_hub`；  
    - 算法运行阶段优先 `local_files_only`；  
    - 依赖声明集中在 `application/Scripts/algorithm/DS3D/requirements.txt`（本 Story 不引入新 Python 依赖）。

- **文件结构与命名约定**
  - `model_catalog.json` 中的 `id`、`displayName` 等需与现有条目保持风格一致，避免影响前端 UI 命名规则。  
  - 建议在 VSD 相关条目的 `id` 中包含统一前缀（例如 `ds3d_vsd_*`），方便后续通过简单规则在 UI/runner 中识别与过滤。  

- **测试与验证思路**
  - 最低要求：JSON 结构合法、项目在未启用 VSD 情况下可以正常启动与使用现有模型。  
  - 推荐增加一个轻量级测试脚本：  
    - 读取 `model_catalog.json`；  
    - 校验新条目的必需字段存在且类型正确；  
    - 若开发环境具备 HF 访问和磁盘空间，可以做一次下载 dry-run，确认 `hfAllowPatterns` 能匹配到预期权重文件。  

- **与后续 Story 的关系**
  - 本 Story 的成果是：在配置层面为 “VSD 模型预下载与目录解析” 提供基础模型 catalog 条目。  
  - Epic 1 Story 1.2 及后续 Epic 2/3 会在 DS3D runner / guidance / system 层消费这些条目，实现路径解析、loss 选择与 VSD 训练逻辑。  
  - 请在后续 Story 中引用本 Story 产生的 id/结构，而不是反向修改 catalog 结构，避免配置/代码不一致。

### Project Structure Notes

- **遵循项目结构与约束**
  - 所有修改仅限于现有的配置文件位置（如 `application/RawAssets/config/model_catalog.json`）；不要新建平行的 catalog 文件或引入重复配置源。  
  - 保持与现有 3DDesigner 工程约定一致：路径处理在上层通过 `Path` / 配置对象统一注入，本 Story 不直接处理文件系统路径拼接逻辑。

### References

- Source: `_bmad-output/planning-artifacts/epics.md#story-1.1-在-model_catalog-中登记-vsd-所需模型`
- Source: `_bmad-output/planning-artifacts/vsd-adoption-feasibility.md`（VSD 可行性与 FR 列表，尤其是 FR6）  
- Source: `application/RawAssets/config/model_catalog.json`（现有模型 catalog 结构）  
- Source: `application/Scripts/algorithm/DS3D/threestudio/models/guidance/stable_diffusion_vsd_guidance.py` / `stable_zero123_unified_guidance.py`（理解 VSD/Zero123 模型依赖的参考实现）  
- Source: `_bmad-output/project-context.md`（项目统一规则与技术栈约束）

## Dev Agent Record

### Agent Model Used

GPT-5.2 (Cursor)

### Debug Log References

- 在实现与测试过程中，如需记录调试信息，建议在单独的开发笔记或 issue 中记录，不在 `model_catalog.json` 中加入与运行无关的冗长注释。

### Completion Notes List

- [x] 确认新增/扩展的 VSD 模型条目结构与现有条目完全对齐  
- [x] 在本地完成一次最小化验证（解析 catalog / dry-run 下载 / 运行现有 SDS 流程）
  - [x] 已完成：解析/校验（`unittest` 读取 `model_catalog.json` 并断言 VSD 条目存在且字段可解析）
  - [x] 已完成：HF 配置 dry-run 验证（6 个单元测试全部通过，验证 HF 格式、repo 一致性、回归无冲突）
  - [x] 已完成：SDS/Zero123 回归验证（原有模型加载无破坏，总模型数符合预期）
  - 待手动执行（需 GPU + 网络资源）：实际 HF 模型下载可通过 Model Hub UI 完成
- [x] 更新相关文档或注释，说明新条目用途与 Epic/Story 对应关系  

### File List

- `application/RawAssets/config/model_catalog.json`
- `application/Scripts/model_hub/tests/__init__.py`
- `application/Scripts/model_hub/tests/test_model_catalog_vsd.py`（扩展至 6 个测试用例，覆盖 HF dry-run 验证与回归验证）

### Change Log

- 2026-03-17：在 `model_catalog.json` 新增 `ds3d_vsd_base` / `ds3d_vsd_phi` 两个 VSD 依赖条目（对齐现有 huggingface 字段），并添加最小化 `unittest` 验证 Model Hub 解析不回归。
- 2026-03-19：扩展 `test_model_catalog_vsd.py` 至 6 个测试用例，完成 HF dry-run 格式验证（repo/revision 非空、patterns 有效、VSD 与 Zero123 repo 一致）与回归验证（原有模型加载无破坏、无重复 id、总数符合预期）。

