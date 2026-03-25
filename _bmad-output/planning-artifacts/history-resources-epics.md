---
stepsCompleted: ["step-01-validate-prerequisites", "step-02-design-epics", "step-03-create-stories", "step-04-final-validation"]
inputDocuments:
  - 用户需求描述（历史资源面板功能）
  - _bmad-output/planning-artifacts/settings-epics.md
  - application/Scripts/designer/views/design_window.py
---

# 3DDesigner - 历史资源面板 Epic 与 Story 分解

## Overview

本文档将「历史资源面板」功能分解为可实现的 Epic 与 User Story。功能包括：在软件右侧显示历史资源面板，以网格形式展示用户生成的模型预览图，支持点击加载训练参数、删除历史记录等操作，并按照输入图片名称和生成日期分类存储。

## Requirements Inventory

### Functional Requirements

FR1: 在设计窗口右侧显示历史资源面板，以网格排列展示用户生成的模型预览图

FR2: 预览图来源于优化完成后的渲染图片，自动保存到历史记录

FR3: 点击预览图可以加载对应的训练参数到当前会话

FR4: 点击预览图后，左侧面板切换为导出面板以支持重新导出（依赖 mesh-export-optimization-epic）

FR5: 支持删除预览图，同时删除关联的保存内容（模型参数、checkpoint 等）

FR6: 模型训练参数按照输入图片名称和生成日期分类存储

FR7: 模型参数保存位置使用 settings-epic 中配置的 `trainingSaveDir` 路径

FR8: 预览图需显示关联的输入图片名称和生成日期信息

FR9: 支持清空全部历史记录功能

### NonFunctional Requirements

NFR1: 历史资源面板需与现有 UI 风格一致（使用 QSS 样式，参考现有面板样式）

NFR2: 预览图加载需要高效，大量历史记录时避免阻塞 UI

NFR3: 删除操作需要确认提示，防止误删

NFR4: 历史记录元数据需持久化到本地，重启应用后仍然可用

### Additional Requirements

- 需要与 mesh-export-optimization-epic（导出面板重导出功能）集成，该 epic 完成后方可实现完整的点击加载→重导出流程
- 需要读取 `AppConfigStore` 中的 `trainingSaveDir` 配置作为存储根目录
- **自包含存储设计**：每条历史记录存储在独立文件夹 `{trainingSaveDir}/{input_image_name}_{timestamp}/`，文件夹内包含所有恢复所需内容
- **简化删除逻辑**：删除历史记录 = 删除对应文件夹，无需逐项清理

### UX Design Requirements

UX-DR1: 预览图使用网格布局，每行显示 3-4 个预览图（根据面板宽度自适应）

UX-DR2: 每个预览图卡片包含：缩略图、输入图片名称、生成日期时间

UX-DR3: 预览图卡片悬停时显示删除按钮或操作图标

UX-DR4: 删除操作弹出确认对话框，显示「确定要删除此历史记录吗？相关模型参数将被永久删除。」

UX-DR5: 面板顶部显示「清空全部」按钮，点击需二次确认

UX-DR6: 空状态显示占位提示：「暂无历史记录，生成模型后将自动保存在这里」

### FR Coverage Map

FR1: Epic 1 - 历史资源面板 UI 框架
FR2: Epic 2 - 预览图自动保存
FR3: Epic 3 - 点击加载训练参数
FR4: Epic 3 - 左侧面板切换（依赖导出 epic）
FR5: Epic 4 - 删除历史记录
FR6: Epic 2 - 分类存储结构
FR7: Epic 2 - 使用 trainingSaveDir 配置
FR8: Epic 1 - 预览图信息显示
FR9: Epic 4 - 清空全部历史

---

## Epic List

### Epic 1: 历史资源面板 UI 框架
在设计窗口右侧创建历史资源面板，以网格形式展示历史记录预览图，支持空状态显示和基本信息展示。
**FRs covered:** FR1, FR8

### Epic 2: 预览图自动保存与存储管理
优化完成后自动保存预览图和训练参数到指定目录，按输入图片名称和日期分类存储。
**FRs covered:** FR2, FR6, FR7

### Epic 3: 历史记录加载与面板联动
点击历史记录预览图后加载训练参数，并触发左侧面板切换为导出面板（依赖导出 epic）。
**FRs covered:** FR3, FR4

### Epic 4: 历史记录删除管理
支持删除单条历史记录和清空全部历史，删除时同步清理磁盘上的关联文件。
**FRs covered:** FR5, FR9

---

## Epic 1: 历史资源面板 UI 框架

在设计窗口右侧创建历史资源面板，以网格形式展示历史记录预览图，支持空状态显示和基本信息展示。

### Story 1.1: 创建历史资源面板基础结构

**作为** 3DGen Studio 用户，
**我想要** 在设计窗口右侧看到一个历史资源面板，
**以便** 我可以查看之前生成的模型历史记录。

**Acceptance Criteria:**

- **Given** 用户打开设计窗口（Design Window）
- **When** 界面加载完成
- **Then** 右侧显示历史资源面板（HistoryPanel）
- **And** 面板与现有 UI 风格一致（使用 QSS 样式）
- **And** 面板占据右侧适当宽度（可考虑可调整宽度）
- **And** 面板包含标题栏「历史记录」

### Story 1.2: 实现预览图网格布局

**作为** 3DGen Studio 用户，
**我想要** 历史记录以网格形式展示，
**以便** 我可以快速浏览多个历史预览图。

**Acceptance Criteria:**

- **Given** 历史资源面板已创建
- **When** 存在历史记录数据
- **Then** 预览图以网格形式排列显示
- **And** 每行显示 3-4 个预览图（根据面板宽度自适应）
- **And** 预览图之间有适当间距
- **And** 支持垂直滚动浏览

### Story 1.3: 实现预览图卡片组件

**作为** 3DGen Studio 用户，
**我想要** 每个预览图显示相关信息，
**以便** 我可以识别不同的历史记录。

**Acceptance Criteria:**

- **Given** 网格布局已实现
- **When** 渲染预览图卡片
- **Then** 卡片包含缩略图（从保存的渲染图片加载）
- **And** 卡片显示输入图片名称
- **And** 卡片显示生成日期时间（格式：YYYY-MM-DD HH:mm）
- **And** 卡片悬停时有视觉反馈效果

### Story 1.4: 实现空状态显示

**作为** 3DGen Studio 用户，
**我想要** 在没有历史记录时看到友好提示，
**以便** 我了解这个面板的用途。

**Acceptance Criteria:**

- **Given** 历史资源面板已创建
- **When** 没有任何历史记录
- **Then** 显示空状态占位提示
- **And** 提示文字：「暂无历史记录，生成模型后将自动保存在这里」
- **And** 可选显示空状态图标

---

## Epic 2: 预览图自动保存与存储管理

优化完成后自动保存预览图和训练参数到指定目录，按输入图片名称和日期分类存储。

### Story 2.1: 设计并实现存储目录结构

**作为** 系统开发者，
**我想要** 定义清晰的存储目录结构，
**以便** 历史记录数据可以有序存储和检索。

**Acceptance Criteria:**

- **Given** settings-epic 已实现 `trainingSaveDir` 配置
- **When** 设计存储结构
- **Then** 目录结构为：`{trainingSaveDir}/{input_image_name}_{YYYYMMDD_HHmmss}/`
- **And** 每个生成任务创建独立的文件夹，文件夹名 = 输入图片名 + 时间戳
- **And** 文件夹内自包含所有恢复所需内容（预览图、训练参数、checkpoint 等）
- **And** 示例结构：
  ```
  {trainingSaveDir}/
  ├── cat_photo_20260321_143052/
  │   ├── preview.png          # 预览图
  │   ├── metadata.json        # 训练参数 + 元数据
  │   └── checkpoints/         # 模型 checkpoint（如需要）
  ├── dog_image_20260321_150230/
  │   ├── preview.png
  │   ├── metadata.json
  │   └── checkpoints/
  ```

### Story 2.2: 实现预览图自动保存

**作为** 3DGen Studio 用户，
**我想要** 模型优化完成后自动保存渲染预览图，
**以便** 历史记录可以自动生成。

**Acceptance Criteria:**

- **Given** 模型优化流程完成
- **When** 最终渲染图片生成
- **Then** 渲染图片自动保存到对应目录（`preview.png` 或类似命名）
- **And** 保存为合理尺寸的缩略图（如 256x256）
- **And** 保存过程不阻塞 UI

### Story 2.3: 实现训练参数与恢复数据自动保存

**作为** 3DGen Studio 用户，
**我想要** 所有恢复所需的数据自动保存到同一文件夹，
**以便** 后续可以完整地重新加载进行导出。

**Acceptance Criteria:**

- **Given** 模型优化流程完成
- **When** 保存历史记录
- **Then** 所有恢复所需内容保存到同一文件夹内
- **And** `metadata.json` 包含：输入图片名称、生成时间、训练配置参数、checkpoint 相对路径等
- **And** 输入图片缩略图保存到文件夹（防止原图被移动/删除后无法识别）
- **And** 文件夹自包含，不依赖外部文件即可恢复
- **And** 参数格式与后续加载逻辑兼容

### Story 2.4: 实现历史记录元数据管理

**作为** 系统开发者，
**我想要** 维护一个历史记录索引文件，
**以便** 快速加载和显示历史记录列表。

**Acceptance Criteria:**

- **Given** 历史记录存储目录已确定
- **When** 新增或删除历史记录
- **Then** 更新索引文件 `history_index.json`（存储在 `trainingSaveDir` 根目录）
- **And** 索引包含每条记录的：路径、输入图片名、生成时间、预览图路径
- **And** 索引按生成时间倒序排列（最新在前）

---

## Epic 3: 历史记录加载与面板联动

点击历史记录预览图后加载训练参数，并触发左侧面板切换为导出面板（依赖导出 epic）。

### Story 3.1: 实现点击加载训练参数

**作为** 3DGen Studio 用户，
**我想要** 点击历史预览图后加载对应的训练参数，
**以便** 我可以基于之前的生成结果继续操作。

**Acceptance Criteria:**

- **Given** 历史资源面板显示历史记录
- **When** 用户点击某个预览图卡片
- **Then** 系统读取该记录的 `metadata.json`
- **And** 训练参数加载到当前会话
- **And** 预览图显示选中状态

### Story 3.2: 实现左侧面板切换为导出面板

**作为** 3DGen Studio 用户，
**我想要** 点击历史记录后左侧面板自动切换为导出面板，
**以便** 我可以直接重新导出模型。

**Acceptance Criteria:**

- **Given** 用户点击了历史记录预览图
- **When** 训练参数加载完成
- **Then** 左侧面板切换为导出面板（Export Panel）
- **And** 导出面板显示加载的训练参数
- **And** 用户可以直接开始导出操作
- **Note:** 此 Story 依赖 mesh-export-optimization-epic 的完成

### Story 3.3: 实现加载状态反馈

**作为** 3DGen Studio 用户，
**我想要** 在加载历史记录时看到进度反馈，
**以便** 我知道系统正在处理我的请求。

**Acceptance Criteria:**

- **Given** 用户点击历史记录预览图
- **When** 加载过程进行中
- **Then** 显示加载状态指示器
- **And** 预览图卡片显示加载中状态
- **And** 加载完成后恢复正常显示

---

## Epic 4: 历史记录删除管理

支持删除单条历史记录和清空全部历史，删除时同步清理磁盘上的关联文件。

### Story 4.1: 实现单条历史记录删除 UI

**作为** 3DGen Studio 用户，
**我想要** 删除不需要的历史记录，
**以便** 清理不需要的模型数据。

**Acceptance Criteria:**

- **Given** 历史资源面板显示历史记录
- **When** 用户悬停在预览图卡片上
- **Then** 显示删除按钮（或操作图标）
- **And** 点击删除按钮弹出确认对话框
- **And** 确认对话框显示：「确定要删除此历史记录吗？相关模型参数将被永久删除。」

### Story 4.2: 实现单条历史记录删除逻辑

**作为** 系统开发者，
**我想要** 删除历史记录时直接删除整个文件夹，
**以便** 简单高效地清理所有关联数据。

**Acceptance Criteria:**

- **Given** 用户确认删除某条历史记录
- **When** 执行删除操作
- **Then** 删除对应的整个文件夹（包含预览图、参数、checkpoint 等所有内容）
- **And** 使用 `shutil.rmtree()` 或等效方法删除文件夹
- **And** 更新 `history_index.json` 索引
- **And** 从 UI 列表中移除该预览图卡片
- **And** 显示删除成功提示
- **Note:** 由于采用自包含存储设计，删除文件夹即删除该记录的全部内容，无需逐项清理

### Story 4.3: 实现清空全部历史记录功能

**作为** 3DGen Studio 用户，
**我想要** 一键清空所有历史记录，
**以便** 快速清理所有历史数据。

**Acceptance Criteria:**

- **Given** 历史资源面板顶部显示「清空全部」按钮
- **When** 用户点击「清空全部」
- **Then** 弹出二次确认对话框
- **And** 确认对话框显示：「确定要清空所有历史记录吗？此操作不可恢复。」
- **And** 确认后遍历并删除 `{trainingSaveDir}` 下所有历史记录文件夹
- **And** 删除 `history_index.json` 索引文件
- **And** UI 刷新显示空状态
- **Note:** 清空操作即批量删除所有历史文件夹，逻辑与单条删除一致

### Story 4.4: 实现右键菜单删除选项

**作为** 3DGen Studio 用户，
**我想要** 通过右键菜单删除历史记录，
**以便** 有多种方式执行删除操作。

**Acceptance Criteria:**

- **Given** 历史资源面板显示历史记录
- **When** 用户右键点击预览图卡片
- **Then** 显示上下文菜单
- **And** 菜单包含「删除」选项
- **And** 点击「删除」触发与 Story 4.1 相同的删除流程
