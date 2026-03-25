---
stepsCompleted: ["step-01-validate-prerequisites", "step-02-design-epics", "step-03-create-stories", "step-04-final-validation"]
inputDocuments:
  - _bmad-output/project-context.md
  - application/Scripts/designer/views/design_window.py
  - application/Scripts/designer/controllers/design_controller.py
  - application/Scripts/algorithm/DS3D/configs/ui_refine.yaml
  - application/Scripts/algorithm/DS3D/threestudio/models/renderers/nvdiff_rasterizer.py
  - E:/3DGC/threestudio-main/threestudio/models/materials/pbr_material.py
---

# 3DDesigner - UI 交互增强 Epic 分解

## Overview

本文档将「3D Designer UI 交互界面完善」需求分解为可实现的 Epic 与 User Story，涵盖模型参数配置和渲染模式切换两大核心功能。

## Requirements Inventory

### Functional Requirements

FR1: 用户可在左侧面板中配置模型参数，包括 guidance_scale（2D/3D引导强度）、min_step_percent/max_step_percent（时间步范围）、分辨率（height/width）等。

FR2: 点击「开始生成」后，参数配置UI应置灰或隐藏，防止运行时修改。

FR3: 在3D预览窗口之上添加一个叠加的widget工具栏，包含渲染模式切换按钮。

FR4: 渲染模式切换按钮支持四种模式：普通渲染（RGB）、法线渲染（Normal）、线框渲染（Wireframe）、PBR渲染。

FR5: 渲染模式切换按钮仅在第二阶段（refine阶段）显示，第一阶段（coarse）不显示。

FR6: 参数配置值应持久化到会话状态（DesignSessionState），并在生成任务中正确传递给算法配置。

FR7: 渲染模式切换时，通过 JSONL 通信协议向后端发送渲染模式变更请求，后端根据模式返回对应的渲染图像。

FR8: 线框渲染模式应支持显示网格拓扑结构，PBR渲染模式应使用物理材质（metallic/roughness）进行光照计算。

### NonFunctional Requirements

NFR1: UI响应性：参数配置面板不应阻塞主线程，参数变更应即时反映到UI状态。

NFR2: 遵循现有MVP架构：参数配置应通过 Controller → ViewModel → View 的数据流，不破坏分层边界（View不直接操作Model/Storage）。

NFR3: 兼容性：新功能应与现有的 coarse → refine 工作流兼容，不影响已有功能。

NFR4: 渲染模式切换延迟应 < 500ms，确保用户交互流畅。

### Additional Requirements

- 参数配置项应与 `ui_coarse.yaml` 和 `ui_refine.yaml` 中的关键参数对应
- 渲染模式切换需要后端（DS3D算法）支持对应渲染输出
- 叠加widget应与现有 PreviewWidget 的交互（右键拖拽、滚轮缩放）兼容
- PBR材质需要环境贴图（HDR）和FG LUT资源文件

### UX Design Requirements

UX-DR1: 参数配置面板使用分组布局，区分「2D引导参数」「3D引导参数」「分辨率设置」等逻辑分组。

UX-DR2: 数值型参数使用 Slider + SpinBox 组合，支持拖拽调整和精确输入。

UX-DR3: 渲染模式切换按钮使用图标 + 文字的形式，当前选中模式高亮显示。

UX-DR4: 叠加工具栏使用半透明背景，不遮挡主要预览内容，位于预览窗口底部或顶部。

UX-DR5: 参数配置面板在生成运行时整体置灰（disabled），视觉上明确表示不可编辑。

### FR Coverage Map

FR1: Epic 1 - 参数配置UI与状态管理
FR2: Epic 1 - 参数配置UI与状态管理
FR3: Epic 2 - 渲染模式切换UI
FR4: Epic 3 - 后端渲染模式支持
FR5: Epic 2 - 渲染模式切换UI
FR6: Epic 1 - 参数配置UI与状态管理
FR7: Epic 2 - 渲染模式切换UI + Epic 3 - 后端渲染模式支持
FR8: Epic 3 - 后端渲染模式支持

---

## Epic List

### Epic 1: 参数配置UI与状态管理
在左侧面板添加模型参数配置区域，支持配置 guidance_scale、时间步范围、分辨率等参数，并在生成时传递给算法。生成运行时UI置灰禁用。
**FRs covered:** FR1, FR2, FR6
**Dependency:** 依赖 mesh-export-optimization-epics Epic 4 Story 4.1（QStackedWidget 架构）

### Epic 2: 渲染模式切换UI
在3D预览窗口之上添加叠加工具栏，提供四种渲染模式切换按钮，仅在refine阶段显示。通过JSONL协议与后端通信实现实时切换。
**FRs covered:** FR3, FR4, FR5, FR7

### Epic 3: 后端渲染模式支持
扩展DS3D算法支持四种渲染模式输出：普通RGB、法线、线框、PBR。实现渲染模式切换的JSONL命令处理。
**FRs covered:** FR7, FR8

---

## Epic 1: 参数配置UI与状态管理

在左侧面板添加模型参数配置区域，支持配置 guidance_scale、时间步范围、分辨率等参数，并在生成时传递给算法。生成运行时UI置灰禁用。

**⚠️ 前置依赖说明：**
- 此 Epic 依赖 `mesh-export-optimization-epics` 的 **Epic 4 Story 4.1**（QStackedWidget 架构）
- 参数配置面板将集成到 InputPanel 的预留区域中
- **建议开发顺序**：等待 mesh-export Epic 4 Story 4.1 完成后，再开发此 Epic

### Story 1.1: 扩展 DesignSessionState 添加参数配置字段

作为**开发者**，
我需要在 `DesignSessionState` dataclass 中添加参数配置字段，
以便在会话状态中持久化用户配置的参数值。

**Acceptance Criteria:**

- **Given** 现有 `DesignSessionState` dataclass
- **When** 添加以下字段：
  - `guidance2dScale: float = 1.0`
  - `guidance3dScale: float = 0.5`
  - `minStepPercent: float = 0.2`
  - `maxStepPercent: float = 0.6`
  - `resolutionHeight: int = 64`
  - `resolutionWidth: int = 64`
- **Then** 字段带有默认值，与 `ui_refine.yaml` 中的默认值一致
- **And** 字段使用 Python 类型注解，遵循项目 dataclass 约定

### Story 1.2: 在 DesignController 中添加参数配置信号与方法

作为**开发者**，
我需要在 `DesignController` 中添加参数变更的信号和处理方法，
以便 View 层可以通过信号更新参数值，并在生成时传递给算法。

**Acceptance Criteria:**

- **Given** 现有 `DesignController` 类
- **When** 添加以下内容：
  - `paramsChanged = pyqtSignal(object)` 信号
  - `setGuidance2dScale(value: float)` 方法
  - `setGuidance3dScale(value: float)` 方法
  - `setStepRange(min_pct: float, max_pct: float)` 方法
  - `setResolution(height: int, width: int)` 方法
- **Then** 各方法更新 `self._state` 中对应字段并发射 `paramsChanged` 信号
- **And** 方法遵循 camelCase 命名约定

### Story 1.3: 创建参数配置面板 Widget

作为**用户**，
我需要在左侧面板看到一个参数配置区域，
以便我可以调整 guidance_scale、时间步范围、分辨率等参数。

**Acceptance Criteria:**

- **Given** `DesignWindow` 左侧面板已使用 QStackedWidget 架构（mesh-export Epic 4 Story 4.1）
- **When** 在 InputPanel 的预留参数配置区域中添加控件
- **Then** 区域包含以下控件：
  - 2D 引导强度：Slider (0.1-10.0) + SpinBox
  - 3D 引导强度：Slider (0.1-5.0) + SpinBox
  - 时间步范围：两个 Slider (0.0-1.0) 表示 min/max
  - 分辨率：ComboBox（64/128/256）或 SpinBox
- **And** 使用分组标题（如「2D 引导」「3D 引导」「分辨率」）组织控件
- **And** 控件值变更时通过信号通知 Controller
- **And** 参数配置区域位于 Prompt 输入框下方、开始生成按钮上方

**Architecture Note:**
- 此 Story 在 `mesh-export-optimization-epics` Story 4.1 创建的 InputPanel 预留区域中实现
- 参数配置面板是 InputPanel 的子组件，不是独立的顶层 Widget

### Story 1.4: 实现参数配置面板的启用/禁用状态

作为**用户**，
我需要在点击「开始生成」后看到参数配置面板置灰禁用，
以便我明确知道参数在运行时不可修改。

**Acceptance Criteria:**

- **Given** 参数配置面板已创建（在 InputPanel 内部）
- **When** 生成任务开始（`_onGenerationRunningChanged(True)`）
- **Then** 参数配置面板内所有控件设置为 `setEnabled(False)`
- **And** 视觉上控件显示为置灰状态
- **When** 生成任务结束（`_onGenerationRunningChanged(False)`）
- **Then** 参数配置面板内所有控件恢复为 `setEnabled(True)`

**Architecture Note:**
- 参数配置面板的启用/禁用状态由 InputPanel 管理
- 生成完成后，InputPanel 整体切换为 ExportPanel（由 mesh-export-optimization Epic 4 实现）
- 参数配置面板的禁用状态仅在生成进行中生效，生成完成后随 InputPanel 一起隐藏

### Story 1.5: 将参数配置传递给 DS3D 生成任务

作为**开发者**，
我需要在 `_startCoarse()` 和 `_startRefine()` 方法中将用户配置的参数传递给算法，
以便算法使用用户指定的参数运行。

**Acceptance Criteria:**

- **Given** `DesignController._startCoarse()` 和 `_startRefine()` 方法
- **When** 构建 `DS3DJobSpec` 时
- **Then** 根据用户配置添加 overrides：
  - `system.guidance.guidance_scale={state.guidance2dScale}`
  - `system.guidance_3d.guidance_scale={state.guidance3dScale}`
  - `system.guidance.min_step_percent={state.minStepPercent}`
  - `system.guidance.max_step_percent={state.maxStepPercent}`
  - `data.height={state.resolutionHeight}`
  - `data.width={state.resolutionWidth}`
- **And** coarse 和 refine 阶段使用对应的参数配置

---

## Epic 2: 渲染模式切换UI

在3D预览窗口之上添加叠加工具栏，提供四种渲染模式切换按钮，仅在refine阶段显示。通过JSONL协议与后端通信实现实时切换。

### Story 2.1: 创建渲染模式工具栏 Widget

作为**开发者**，
我需要创建一个可叠加在 PreviewWidget 之上的渲染模式工具栏，
以便用户可以在 refine 阶段切换渲染模式。

**Acceptance Criteria:**

- **Given** `PreviewWidget` 和 `design_window.py` 的布局结构
- **When** 创建 `RenderModeToolbar` 类（继承 QWidget）
- **Then** 工具栏包含四个按钮：普通、法线、线框、PBR
- **And** 使用 QToolButton 或 QPushButton，带图标和文字
- **And** 工具栏使用半透明背景（`rgba(30, 30, 30, 180)`）
- **And** 默认隐藏（`setVisible(False)`）

### Story 2.2: 将工具栏叠加到预览区域

作为**开发者**，
我需要将渲染模式工具栏叠加到预览窗口之上，
以便用户可以在预览时看到并操作工具栏。

**Acceptance Criteria:**

- **Given** `design_window.py` 中的 `_preview_stack` 布局
- **When** 使用 `QStackedWidget` 或绝对定位将工具栏放置在预览区域上方
- **Then** 工具栏位于预览窗口底部，水平居中
- **And** 工具栏不阻挡 PreviewWidget 的鼠标交互（右键拖拽、滚轮缩放）
- **And** 工具栏的 `setAttribute(Qt.WA_TransparentForMouseEvents, False)` 仅对自身生效

### Story 2.3: 实现渲染模式切换的阶段条件显示

作为**用户**，
我需要仅在 refine 阶段看到渲染模式工具栏，
以便在适当的阶段使用该功能。

**Acceptance Criteria:**

- **Given** `_onStageChanged(stage: str)` 回调方法
- **When** `stage == "refine"`
- **Then** 渲染模式工具栏 `setVisible(True)`
- **When** `stage` 为 "coarse" 或其他值
- **Then** 渲染模式工具栏 `setVisible(False)`

### Story 2.4: 扩展 DesignController 添加渲染模式信号

作为**开发者**，
我需要在 `DesignController` 中添加渲染模式变更的信号和方法，
以便 View 层可以通过信号触发渲染模式切换。

**Acceptance Criteria:**

- **Given** `DesignController` 类
- **When** 添加：
  - `renderModeChanged = pyqtSignal(str)` 信号（参数为 "rgb"|"normal"|"wireframe"|"pbr"）
  - `setRenderMode(mode: str)` 方法
- **Then** `setRenderMode` 方法发射 `renderModeChanged` 信号
- **And** 将渲染模式存储到 `_state` 中（可选）

### Story 2.5: 扩展 JSONL 协议支持渲染模式切换请求

作为**开发者**，
我需要扩展预览请求 JSONL 协议，添加渲染模式字段，
以便后端知道当前需要输出哪种渲染模式。

**Acceptance Criteria:**

- **Given** `_buildPreviewPayload()` 方法
- **When** 添加 `renderMode` 字段到 payload
- **Then** payload 包含：
  ```json
  {
    "type": "preview_request",
    "renderMode": "rgb" | "normal" | "wireframe" | "pbr",
    ...
  }
  ```
- **And** 渲染模式变更时设置 `_preview_dirty = True` 触发重新请求

---

## Epic 3: 后端渲染模式支持

扩展DS3D算法支持四种渲染模式输出：普通RGB、法线、线框、PBR。实现渲染模式切换的JSONL命令处理。

### Story 3.1: 扩展 DS3DJobRunner 支持渲染模式参数

作为**开发者**，
我需要在 `DS3DJobRunner` 中处理渲染模式参数，
以便将渲染模式传递给子进程。

**Acceptance Criteria:**

- **Given** `DS3DJobRunner` 和 `DS3DJobSpec` 类
- **When** `preview_request` payload 包含 `renderMode` 字段
- **Then** 将该字段原样传递给子进程的 stdin
- **And** 不影响现有预览请求的处理逻辑

### Story 3.2: 在 dynamic123 system 中实现渲染模式切换

作为**开发者**，
我需要在 `dynamic123.py` system 中处理渲染模式切换请求，
以便根据用户选择的模式输出对应的渲染图像。

**Acceptance Criteria:**

- **Given** `dynamic123.py` 中的 preview 处理逻辑
- **When** 收到 `renderMode` 字段
- **Then** 根据模式选择对应的输出：
  - `rgb`: 使用 `comp_rgb`
  - `normal`: 使用 `comp_normal`
  - `wireframe`: 需要新增线框渲染逻辑
  - `pbr`: 需要切换到 PBR 材质或使用 PBR shader
- **And** 将选中的图像编码为 JPEG 返回

### Story 3.3: 实现线框渲染模式

作为**开发者**，
我需要在渲染器中添加线框渲染支持，
以便用户可以查看网格拓扑结构。

**Acceptance Criteria:**

- **Given** `nvdiff_rasterizer.py` 渲染器
- **When** `renderMode == "wireframe"`
- **Then** 使用 nvdiffrast 的线框模式或手动绘制边缘
- **And** 输出线框图像（背景透明或黑色，网格线为白色或彩色）
- **And** 可参考 nvdiffrast 的 `ctx.rasterize` with wireframe mode

### Story 3.4: 实现 PBR 渲染模式

作为**开发者**，
我需要在 refine 阶段支持 PBR 材质渲染，
以便用户可以预览物理真实感的渲染效果。

**Acceptance Criteria:**

- **Given** `pbr_material.py` 和 `ui_refine.yaml` 配置
- **When** `renderMode == "pbr"` 且当前为 refine 阶段
- **Then** 切换材质为 `pbr-material` 或使用 PBR shader 进行渲染
- **And** 输出包含光照、金属度、粗糙度的 PBR 渲染图像
- **And** 确保环境贴图（HDR）资源可用

### Story 3.5: 在 run.py worker 中处理渲染模式切换

作为**开发者**，
我需要在 `run.py` 的 `worker_main` 中处理渲染模式变更的 JSONL 命令，
以便实时切换渲染输出模式。

**Acceptance Criteria:**

- **Given** `run.py` 中的 preview_request 处理逻辑
- **When** 收到包含 `renderMode` 的 preview_request
- **Then** 更新当前渲染模式状态
- **And** 调用 system 的渲染方法时传递渲染模式参数
- **And** 返回对应模式的渲染图像
