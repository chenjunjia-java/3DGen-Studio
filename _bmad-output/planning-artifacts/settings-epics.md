---
stepsCompleted: ["step-01-validate-prerequisites", "step-02-design-epics", "step-03-create-stories", "step-04-final-validation"]
inputDocuments:
  - 用户需求描述（设置页面功能）
  - application/Scripts/shared/app_config.py
  - application/Scripts/model_hub/views/model_hub_window.py
  - application/Scripts/designer/views/design_window.py
  - application/Scripts/algorithm/DS3D/ds3d_api/paths.py
---

# 3DDesigner - 用户设置功能 Epic 与 Story 分解

## Overview

本文档将「用户参数配置功能」分解为可实现的 Epic 与 User Story。功能包括：在软件右上角新增设置按钮、弹出设置页面，支持配置模型下载路径、3D 模型输出路径、训练参数保存路径，并接入现有框架。

## Requirements Inventory

### Functional Requirements

FR1: 在 Model Hub 窗口右上角新增设置按钮（齿轮图标），图标位置：`application/RawAssets/Sprites/Icons/Icon_setting.png`

FR2: 点击设置按钮后弹出模态设置对话框，包含可配置的路径选项

FR3: 设置页面需支持配置「模型参数下载路径」，该路径对应现有的 `cacheDir`，用于存储 HuggingFace 模型缓存及依赖

FR4: 设置页面需支持配置「3D 模型输出路径」，用于存储生成后的 3D 模型文件（默认为 `<baseDir>/jobs/<uuid>`）

FR5: 设置页面需支持配置「训练参数保存路径」，用于存储训练过程中的 checkpoint 和参数（默认为 `<outputDir>/<jobId>/save`）

FR6: 路径配置需支持文件夹选择对话框（`QFileDialog.getExistingDirectory`）

FR7: 配置保存需复用现有的 `AppConfigStore`，扩展 `AppConfig` 数据类以支持新增路径字段

FR8: 配置变更后需实时生效，无需重启应用

### NonFunctional Requirements

NFR1: 设置对话框需与现有 UI 风格一致（使用 QSS 样式）

NFR2: 路径输入需包含有效性校验，路径不存在时自动创建或提示用户

NFR3: 配置持久化到本地 JSON 文件（`app_config.json`）

### Additional Requirements

- 设置窗口需遵循现有的 MVC/MVP 模式，创建独立的 `SettingsWindow` 和 `SettingsController`
- 新增配置字段需向后兼容旧配置文件（缺失字段使用默认值）
- 图标资源已存在于 `application/RawAssets/Sprites/Icons/Icon_setting.png`

### UX Design Requirements

UX-DR1: 设置按钮使用 24x24 或 32x32 的图标尺寸
UX-DR2: 设置对话框标题：「设置」
UX-DR3: 路径配置项使用标签 + 只读输入框 + 浏览按钮的三段式布局
UX-DR4: 底部包含「保存」和「取消」按钮

### FR Coverage Map

FR1: Epic 1 - 设置按钮（齿轮图标）
FR2: Epic 1 - 设置对话框弹出
FR3: Epic 2 - 模型下载路径配置
FR4: Epic 2 - 3D 模型输出路径配置
FR5: Epic 2 - 训练参数保存路径配置
FR6: Epic 2 - 文件夹选择对话框
FR7: Epic 2 - AppConfig 扩展与持久化
FR8: Epic 2 - 配置实时生效

---

## Epic List

### Epic 1: 设置入口与对话框 UI
用户可以通过右上角齿轮按钮打开设置对话框，查看和操作配置界面。
**FRs covered:** FR1, FR2

### Epic 2: 路径配置管理与持久化
用户可以在设置对话框中配置、修改和保存各类路径，配置自动持久化并在后续操作中生效。
**FRs covered:** FR3, FR4, FR5, FR6, FR7, FR8

---

## Epic 1: 设置入口与对话框 UI

用户可以通过右上角齿轮按钮打开设置对话框，查看和操作配置界面。

### Story 1.1: 在 Model Hub 右上角添加设置按钮

**作为** 3DGen Studio 用户，
**我想要** 在 Model Hub 窗口右上角看到一个设置按钮（齿轮图标），
**以便** 我可以快速访问软件的设置功能。

**Acceptance Criteria:**

- **Given** 用户打开 Model Hub 窗口
- **When** 界面加载完成
- **Then** 右上角显示一个齿轮图标按钮
- **And** 按钮使用 `application/RawAssets/Sprites/Icons/Icon_setting.png` 作为图标
- **And** 按钮尺寸为 24x24 或 32x32 像素
- **And** 按钮与现有 UI 风格一致（使用 QSS 样式）

### Story 1.2: 点击设置按钮弹出设置对话框

**作为** 3DGen Studio 用户，
**我想要** 点击设置按钮后弹出一个设置对话框，
**以便** 我可以在专门的界面中查看和修改配置。

**Acceptance Criteria:**

- **Given** Model Hub 窗口已加载，设置按钮可见
- **When** 用户点击设置按钮
- **Then** 弹出一个模态对话框
- **And** 对话框标题为「设置」
- **And** 对话框与现有 UI 风格一致
- **And** 对话框居中显示在主窗口上
- **And** 对话框包含占位内容区域（用于后续路径配置）

---

## Epic 2: 路径配置管理与持久化

用户可以在设置对话框中配置、修改和保存各类路径，配置自动持久化并在后续操作中生效。

### Story 2.1: 扩展 AppConfig 数据模型支持多路径配置

**作为** 系统开发者，
**我想要** 扩展 `AppConfig` 数据类以支持新增的路径字段，
**以便** 系统能够存储和读取用户配置的各类路径。

**Acceptance Criteria:**

- **Given** 现有的 `AppConfig` 类只有 `cacheDir` 字段
- **When** 扩展 `AppConfig` 数据类
- **Then** 新增 `outputDir` 字段（3D 模型输出路径）
- **And** 新增 `trainingSaveDir` 字段（训练参数保存路径）
- **And** `AppConfig.fromDict()` 方法支持向后兼容，缺失字段使用默认值
- **And** `AppConfig.toDict()` 方法包含所有新字段
- **And** 默认值：`outputDir` 为 `<cacheDir>/jobs`，`trainingSaveDir` 为 `<cacheDir>/training`

### Story 2.2: 在设置对话框中添加路径配置 UI 组件

**作为** 3DGen Studio 用户，
**我想要** 在设置对话框中看到三个路径配置项，
**以便** 我可以查看和修改各类存储路径。

**Acceptance Criteria:**

- **Given** 设置对话框已打开
- **When** 界面渲染完成
- **Then** 显示三个路径配置项：「模型下载路径」、「3D 模型输出路径」、「训练参数保存路径」
- **And** 每个配置项使用「标签 + 只读输入框 + 浏览按钮」的三段式布局
- **And** 输入框显示当前配置的路径值
- **And** 浏览按钮显示「浏览...」文字

### Story 2.3: 实现文件夹选择对话框功能

**作为** 3DGen Studio 用户，
**我想要** 点击浏览按钮时弹出文件夹选择对话框，
**以便** 我可以方便地选择目标存储路径。

**Acceptance Criteria:**

- **Given** 设置对话框已打开，路径配置项可见
- **When** 用户点击某个路径的「浏览...」按钮
- **Then** 弹出系统文件夹选择对话框（`QFileDialog.getExistingDirectory`）
- **And** 对话框初始目录为当前配置的路径
- **And** 用户选择文件夹并确认后，对应输入框更新为新路径
- **And** 用户取消选择时，输入框保持原值不变

### Story 2.4: 实现配置保存与持久化

**作为** 3DGen Studio 用户，
**我想要** 点击保存按钮后配置被持久化到本地文件，
**以便** 下次启动软件时配置仍然有效。

**Acceptance Criteria:**

- **Given** 用户在设置对话框中修改了路径配置
- **When** 用户点击「保存」按钮
- **Then** 配置通过 `AppConfigStore.save()` 保存到 `app_config.json`
- **And** 保存成功后对话框关闭
- **And** 保存时自动创建不存在的目标目录
- **And** 显示保存成功的提示（状态栏或 Toast）

### Story 2.5: 实现配置取消功能

**作为** 3DGen Studio 用户，
**我想要** 点击取消按钮后放弃本次修改，
**以便** 我可以撤销误操作。

**Acceptance Criteria:**

- **Given** 用户在设置对话框中修改了路径配置
- **When** 用户点击「取消」按钮
- **Then** 对话框关闭，不保存任何修改
- **And** 下次打开设置对话框时显示上次保存的值

### Story 2.6: 配置变更实时生效

**作为** 3DGen Studio 用户，
**我想要** 保存配置后新路径立即生效，
**以便** 我无需重启软件即可使用新的存储位置。

**Acceptance Criteria:**

- **Given** 用户保存了新的路径配置
- **When** 后续操作需要使用这些路径时
- **Then** `AppConfigStore` 返回最新的配置值
- **And** 模型下载使用新的 `cacheDir`
- **And** 3D 模型生成使用新的 `outputDir`
- **And** 训练参数保存使用新的 `trainingSaveDir`
- **And** 无需重启应用

### Story 2.7: 路径有效性校验与提示

**作为** 3DGen Studio 用户，
**我想要** 在配置无效路径时得到提示，
**以便** 我可以及时修正配置问题。

**Acceptance Criteria:**

- **Given** 用户选择了一个路径
- **When** 路径无效（如无写入权限、路径格式错误）
- **Then** 显示警告提示
- **And** 输入框边框变为警告色
- **And** 保存按钮在路径无效时禁用
- **And** 路径有效时警告消失，保存按钮启用
