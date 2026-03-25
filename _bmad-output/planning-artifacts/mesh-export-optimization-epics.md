---
stepsCompleted: ["step-01-validate-prerequisites", "step-02-design-epics"]
inputDocuments:
  - application/Scripts/algorithm/DS3D/threestudio/models/exporters/mesh_exporter.py
  - E:/3DGC/SF3d/stable-fast-3d-main/sf3d/models/mesh.py
  - E:/3DGC/SF3d/stable-fast-3d-main/sf3d/system.py
  - application/Scripts/designer/views/design_window.py
---

# 3DDesigner - DMTet 网格导出优化 Epic 与 Story 分解

## Overview

本文档将「DMTet 转网格流程优化」分解为可实现的 Epic 与 User Story。主要优化目标包括：

### 算法层面
1. **模型平滑处理** - 通过重网格化实现平滑的网格表面
2. **四边面处理** - 支持将三角面转换为四边面，提升网格质量
3. **UV 展开优化** - 改进 UV 展开算法，减少纹理 seams

### UI/UX 层面
4. **左侧面板状态切换** - 生成完成后切换为导出选项面板
5. **导出进度反馈** - 显示导出进度条
6. **工作流程闭环** - 支持调整参数重新导出或重新生成

参考实现：Stable-Fast-3D (SF3D) 的 mesh.py 模块。

## Requirements Inventory

### Functional Requirements

**FR1: 四边面重网格化**
支持将 DMTet 提取的三角网格转换为四边面网格，参数包括目标顶点数、平滑迭代次数、折痕角度等。

**FR2: 三角面重网格化**
支持对三角网格进行高质量重网格化（Botsch 算法），支持网格简化、细分和拓扑优化。

**FR3: 网格平滑处理**
在重网格化过程中支持可配置的平滑迭代，消除表面噪声和不规则性。

**FR4: 导出配置扩展**
在 mesh_exporter 配置中增加重网格化相关选项：`remesh_type`（none/triangle/quad）、`vertex_count`、`smooth_iter` 等。

**FR5: UV 展开优化**
改进 UV 展开算法，支持更好的 island 布局和 padding 处理。

**FR6: 保持向后兼容**
新增的重网格化功能应作为可选步骤，不影响现有导出流程。

**FR7: 左侧面板状态管理**
生成完成后，左侧面板从"输入设置"切换为"导出选项"面板，显示重网格化类型选择和参数调整控件。

**FR8: 导出进度反馈**
点击导出按钮后，显示导出进度条（带百分比和状态文本），导出期间禁用其他操作。

**FR9: 导出后操作选择**
导出完成后提供两个选项：
- "调整参数重新导出" - 保持当前模型，修改参数后再次导出
- "重新生成" - 回到原始输入面板，重新开始整个流程

### NonFunctional Requirements

**NFR1: 性能要求**
四边面重网格化处理时间应控制在合理范围内（<30s 对于 10K 顶点网格）。

**NFR2: 质量要求**
- 生成的四边面网格应具有良好的流向场（rosy=4）
- 避免产生退化三角形或自相交
- 保持原始网格的几何特征

**NFR3: 依赖兼容性**
新增依赖库（pynim、gpytoolbox）应与现有 PyTorch/CUDA 环境兼容。

**NFR4: 显存控制**
重网格化操作应在 CPU 上执行，避免 GPU 显存溢出。

**NFR5: UI 响应性**
导出操作应在后台线程执行，保持 UI 响应；进度更新频率不低于 10fps。

**NFR6: 状态持久化**
导出参数应在会话间保持，用户下次打开时恢复上次的设置。

### Additional Requirements

**技术依赖：**
- `pynim`: 四边面重网格化核心库
- `gpytoolbox`: 三角面重网格化（remesh_botsch、decimate、subdivide）
- `trimesh`: 网格数据处理中间层

**接口设计参考（SF3D）：**
```python
# 四边面重网格化
def quad_remesh(
    quad_vertex_count: int = -1,
    quad_rosy: int = 4,
    quad_crease_angle: float = -1.0,
    quad_smooth_iter: int = 2,
    quad_align_to_boundaries: bool = False,
) -> Mesh

# 三角面重网格化
def triangle_remesh(
    triangle_average_edge_length_multiplier: Optional[float] = None,
    triangle_remesh_steps: int = 10,
    triangle_vertex_count: int = -1,
) -> Mesh
```

### UX Design Requirements

**UX-DR1: 左侧面板双状态设计**
左侧面板需要支持两种状态的切换：
- **状态 A（生成前）**：输入图片、Prompt、开始生成按钮（当前已实现）
- **状态 B（生成后/导出）**：重网格化选项、参数调整、导出按钮、重新生成按钮

使用 QStackedWidget 实现平滑切换，切换时带有视觉过渡效果。

**UX-DR2: 导出选项面板布局**
导出选项面板应包含：
- 重网格化类型选择（Radio Button Group）：三角面 / 四边面 / 不处理
- 参数滑块组：
  - 目标顶点数（Slider + SpinBox，范围 1K-50K，默认保持原始）
  - 平滑迭代次数（Slider，范围 0-10，默认 2）
  - 折痕角度（Slider，范围 0-180°，默认自动）
- 导出按钮（主操作，高亮样式）
- 重新生成按钮（次要操作，普通样式）

**UX-DR3: 导出进度对话框**
导出时显示模态进度对话框（或非模态 + 遮罩）：
- 标题："正在导出模型…"
- 进度条（带百分比）
- 状态文本（分阶段显示）：预处理 → 重网格化 → UV 展开 → 纹理烘焙 → 写入文件
- 取消按钮（支持中断导出）

**UX-DR4: 导出完成操作栏**
导出完成后，在导出选项面板底部显示操作栏：
- 成功提示："导出完成！文件保存至：{path}"
- "打开文件夹" 按钮
- "调整参数重新导出" 按钮
- "重新生成" 按钮（回到状态 A）

**UX-DR5: 参数预设系统**
提供常用参数预设快速选择：
- "快速导出"：不处理，直接导出
- "高质量四边面"：quad, 顶点数 5K, 平滑 2 次
- "游戏优化"：triangle, 顶点数 3K, 平滑 1 次
- "自定义"：用户手动调整

**UX-DR6: 实时预览（可选）**
参数调整后，可在预览区域实时显示网格线框效果（低优先级，可后续迭代）。

### FR Coverage Map

| FR | Epic | Story |
|----|------|-------|
| FR1 | Epic 2 | Story 2.1, 2.2 |
| FR2 | Epic 2 | Story 2.1, 2.3 |
| FR3 | Epic 2 | Story 2.2, 2.3 |
| FR4 | Epic 3 | Story 3.1 |
| FR5 | Epic 2 | Story 2.4 |
| FR6 | Epic 3 | Story 3.2 |
| FR7 | Epic 4 | Story 4.1, 4.2 |
| FR8 | Epic 4 | Story 4.3 |
| FR9 | Epic 4 | Story 4.4 |

### UX-DR Coverage Map

| UX-DR | Epic | Story |
|-------|------|-------|
| UX-DR1 | Epic 4 | Story 4.1 |
| UX-DR2 | Epic 4 | Story 4.2 |
| UX-DR3 | Epic 4 | Story 4.3 |
| UX-DR4 | Epic 4 | Story 4.4 |
| UX-DR5 | Epic 4 | Story 4.5 |
| UX-DR6 | Epic 4 | Story 4.6 (可选) |

---

## Epic List

### Epic 1: 依赖集成与 Mesh 类扩展
引入 pynim、gpytoolbox 依赖，在 threestudio Mesh 类中添加重网格化方法。
**FRs covered:** FR1, FR2, FR3

### Epic 2: 重网格化功能实现
实现四边面重网格化、三角面重网格化、平滑处理和 UV 展开优化。
**FRs covered:** FR1, FR2, FR3, FR5

### Epic 3: MeshExporter 集成与配置
将重网格化功能集成到 MeshExporter，添加配置选项，保持向后兼容。
**FRs covered:** FR4, FR6

### Epic 4: UI 状态管理与导出流程
实现左侧面板状态切换、导出选项面板、进度反馈和操作闭环。
**FRs covered:** FR7, FR8, FR9
**UX-DRs covered:** UX-DR1~UX-DR6
**Cross-Epic Dependency:** 此 Epic 的 Story 4.1 为 ui-enhancement-epics Epic 1 提供 QStackedWidget 架构基础

---

## Epic 1: 依赖集成与 Mesh 类扩展

引入 pynim、gpytoolbox 依赖，在 threestudio Mesh 类中添加重网格化方法。

### Story 1.1: 添加依赖库到 requirements.txt

作为**项目配置维护者**，
我需要在 DS3D 的 requirements.txt 中添加 pynim 和 gpytoolbox，
以便后续开发可以使用这些库进行重网格化操作。

**Acceptance Criteria:**

- **Given** 当前 DS3D/requirements.txt 已存在
- **When** 添加 `pynim` 和 `gpytoolbox` 依赖
- **Then** 依赖版本应明确指定或使用兼容的最新版本
- **And** 不与现有依赖（torch, numpy, trimesh 等）产生冲突

### Story 1.2: 在 Mesh 类中添加 quad_remesh 方法

作为**算法开发者**，
我需要在 threestudio 的 Mesh 类中实现 `quad_remesh()` 方法，
以便将三角网格转换为四边面网格。

**Acceptance Criteria:**

- **Given** Mesh 类已有 v_pos 和 t_pos_idx 属性
- **When** 调用 `mesh.quad_remesh(quad_vertex_count=N, quad_smooth_iter=2)`
- **Then** 返回一个新的 Mesh 对象，包含四边面网格
- **And** 使用 pynim.remesh 实现，参数包括 rosy=4, posy=4
- **And** 支持配置 smooth_iter 控制平滑迭代次数
- **And** 在 CPU 上执行，结果转回 torch.Tensor

### Story 1.3: 在 Mesh 类中添加 triangle_remesh 方法

作为**算法开发者**，
我需要在 threestudio 的 Mesh 类中实现 `triangle_remesh()` 方法，
以便对三角网格进行高质量重网格化。

**Acceptance Criteria:**

- **Given** Mesh 类已有 v_pos 和 t_pos_idx 属性
- **When** 调用 `mesh.triangle_remesh(triangle_vertex_count=N, triangle_remesh_steps=10)`
- **Then** 返回一个新的 Mesh 对象，包含优化后的三角网格
- **And** 使用 gpytoolbox.remesh_botsch 实现
- **And** 支持通过 triangle_vertex_count 控制目标顶点数（支持 decimate/subdivide）
- **And** 在 CPU 上执行，结果转回 torch.Tensor

---

## Epic 2: 重网格化功能实现

实现四边面重网格化、三角面重网格化、平滑处理和 UV 展开优化。

### Story 2.1: 实现四边面重网格化核心逻辑

作为**算法开发者**，
我需要实现完整的四边面重网格化流程，
以便生成高质量的四边面网格。

**Acceptance Criteria:**

- **Given** 输入为 DMTet 提取的三角网格
- **When** 执行四边面重网格化
- **Then** 调用 pynim.remesh 时使用 rosy=4（4方向对称场）
- **And** 支持配置 creaseAngle 保留硬边特征
- **And** 支持配置 align_to_boundaries 对齐边界
- **And** 输出网格使用 trimesh 进行中间处理确保拓扑正确

### Story 2.2: 实现网格平滑处理

作为**算法开发者**，
我需要在重网格化过程中集成平滑处理，
以便消除表面噪声并产生平滑的网格表面。

**Acceptance Criteria:**

- **Given** 重网格化配置中指定 smooth_iter > 0
- **When** 执行重网格化
- **Then** 在 pynim.remesh 中传入 smooth_iter 参数
- **And** 平滑迭代不应过度破坏几何特征
- **And** 支持在配置中设置 smooth_iter=0 跳过平滑

### Story 2.3: 实现三角面重网格化与网格简化

作为**算法开发者**，
我需要实现三角面重网格化并支持网格简化/细分，
以便在不同场景下灵活控制网格复杂度。

**Acceptance Criteria:**

- **Given** 输入网格顶点数与目标顶点数不同
- **When** triangle_vertex_count < 当前顶点数
- **Then** 使用 gpytoolbox.decimate 进行网格简化
- **When** triangle_vertex_count > 当前顶点数
- **Then** 使用 gpytoolbox.subdivide 进行网格细分
- **And** remesh_botsch 用于最终拓扑优化

### Story 2.4: 优化 UV 展开算法

作为**算法开发者**，
我需要改进现有的 UV 展开算法，
以便减少纹理 seams 并提高 UV 空间利用率。

**Acceptance Criteria:**

- **Given** 重网格化后的网格
- **When** 执行 UV 展开
- **Then** 支持配置 island_padding 参数
- **And** 使用 xatlas 或类似算法进行 UV 展开
- **And** UV 布局应最大化 UV 空间利用率

---

## Epic 3: MeshExporter 集成与配置

将重网格化功能集成到 MeshExporter，添加配置选项，保持向后兼容。

### Story 3.1: 扩展 MeshExporter 配置选项

作为**配置维护者**，
我需要在 MeshExporter 的 Config 中添加重网格化相关配置，
以便用户可以控制导出时的网格处理方式。

**Acceptance Criteria:**

- **Given** 当前 MeshExporter.Config 已有 save_uv, save_texture 等选项
- **When** 添加新配置项
- **Then** 新增以下配置项：
  ```python
  remesh_type: str = "none"  # in ['none', 'triangle', 'quad']
  remesh_vertex_count: int = -1  # -1 表示保持原始顶点数
  remesh_smooth_iter: int = 2  # 平滑迭代次数
  remesh_crease_angle: float = -1.0  # 折痕角度，-1 表示自动
  ```
- **And** 默认值为 "none"，不影响现有导出流程

### Story 3.2: 在 export_obj_with_mtl 中集成重网格化

作为**算法开发者**，
我需要在 MeshExporter.export_obj_with_mtl() 中集成重网格化调用，
以便导出时自动应用网格优化。

**Acceptance Criteria:**

- **Given** MeshExporter 配置中 remesh_type != "none"
- **When** 执行 export_obj_with_mtl()
- **Then** 在 isosurface() 后、unwrap_uv() 前调用对应的重网格化方法
- **And** 根据 remesh_type 选择 quad_remesh 或 triangle_remesh
- **And** 传入配置中的 vertex_count、smooth_iter 等参数
- **And** 当 remesh_type == "none" 时跳过重网格化，保持原有行为

### Story 3.3: 添加 YAML 配置示例

作为**配置维护者**，
我需要在 DS3D configs 目录中提供重网格化的配置示例，
以便用户可以参考使用。

**Acceptance Criteria:**

- **Given** 已有 dynamic123-refine.yaml 等配置文件
- **When** 在 exporter 配置段添加示例
- **Then** 提供四边面导出示例配置：
  ```yaml
  exporter:
    type: mesh-exporter
    save_name: model
    remesh_type: quad
    remesh_vertex_count: 5000
    remesh_smooth_iter: 2
    save_uv: true
    save_texture: true
  ```
- **And** 在注释中说明各参数含义

---

## Epic 4: UI 状态管理与导出流程

实现左侧面板状态切换、导出选项面板、进度反馈和操作闭环。

**⚠️ 跨 Epic 协调说明：**
- 此 Epic 的 Story 4.1 建立 QStackedWidget 架构，为 `ui-enhancement-epics` 的参数配置面板提供集成位置
- `ui-enhancement-epics` 的 Epic 1（参数配置UI）依赖此 Epic 的 Story 4.1 完成
- 建议开发顺序：先完成 Story 4.1（QStackedWidget 架构），再开发 ui-enhancement Epic 1

### Story 4.1: 实现左侧面板 QStackedWidget 双状态切换

作为**UI 开发者**，
我需要在 DesignWindow 中使用 QStackedWidget 管理左侧面板的两种状态，
以便在生成完成时平滑切换到导出选项面板。

**Acceptance Criteria:**

- **Given** 当前左侧面板是固定的输入设置布局
- **When** 重构为 QStackedWidget 架构
- **Then** 包含两个页面：
  - `InputPanel`：输入图片、Prompt、**参数配置区域（预留）**、开始生成（当前功能 + ui-enhancement Epic 1 扩展）
  - `ExportPanel`：重网格化选项、参数调整、导出按钮
- **And** InputPanel 布局结构为：图片输入 → Prompt输入 → **参数配置区域（预留占位）** → 开始生成按钮
- **And** 参数配置区域初始为空或占位符，由 ui-enhancement Epic 1 填充具体内容
- **And** Controller 提供 `generationCompleted` 信号触发切换
- **And** 切换时带有淡入淡出效果（可选）

**Dependency Note:**
- 此 Story 为 ui-enhancement-epics 的 Epic 1（参数配置UI）提供架构基础
- ui-enhancement Story 1.3 将在 InputPanel 的参数配置区域中实现具体控件

### Story 4.2: 实现导出选项面板 (ExportPanel)

作为**UI 开发者**，
我需要创建导出选项面板组件，
以便用户可以配置重网格化参数并执行导出。

**Acceptance Criteria:**

- **Given** ExportPanel 是一个独立的 QWidget
- **When** 构建面板 UI
- **Then** 包含以下控件：
  ```python
  # 重网格化类型选择
  self.remesh_type_group = QButtonGroup()  # Triangular / Quad / None

  # 参数控件
  self.vertex_count_spin = QSpinBox()  # 1K - 50K, default -1 (auto)
  self.smooth_iter_slider = QSlider()  # 0 - 10, default 2
  self.crease_angle_slider = QSlider()  # 0 - 180, default -1 (auto)

  # 操作按钮
  self.export_btn = QPushButton("导出模型")
  self.regen_btn = QPushButton("重新生成")
  ```
- **And** 参数变化时实时更新 Controller 中的导出配置
- **And** 控件有合适的 tooltip 说明

**Architecture Note:**
- ExportPanel 与 InputPanel 通过 QStackedWidget 切换，共享同一左侧面板区域
- 两个面板互斥显示：生成前显示 InputPanel，生成完成后切换为 ExportPanel

### Story 4.3: 实现导出进度对话框

作为**UI 开发者**，
我需要创建导出进度对话框，
以便用户能看到导出的实时进度和状态。

**Acceptance Criteria:**

- **Given** 用户点击"导出模型"按钮
- **When** 导出开始
- **Then** 显示进度对话框（非模态 + 主窗口遮罩）：
  ```python
  class ExportProgressDialog(QDialog):
      - 标题: "正在导出模型…"
      - QProgressBar (0-100%)
      - 状态标签 (分阶段: 预处理 → 重网格化 → UV展开 → 纹理烘焙 → 写入文件)
      - 取消按钮
  ```
- **And** Controller 提供 `exportProgressChanged(current, total, stage)` 信号
- **And** 导出在后台 QThread 执行，不阻塞 UI
- **And** 支持取消操作，中断导出流程

### Story 4.4: 实现导出完成操作栏

作为**UI 开发者**，
我需要在导出完成后显示操作选项，
以便用户可以选择下一步操作。

**Acceptance Criteria:**

- **Given** 导出成功完成
- **When** 关闭进度对话框
- **Then** 在 ExportPanel 底部显示完成状态栏：
  ```python
  # 成功提示
  success_label = QLabel("✓ 导出完成！文件保存至：{path}")
  open_folder_btn = QPushButton("打开文件夹")
  reexport_btn = QPushButton("调整参数重新导出")
  regenerate_btn = QPushButton("重新生成")
  ```
- **And** "重新生成" 按钮触发切换回 InputPanel 并重置状态
- **And** "调整参数重新导出" 保持当前模型，允许修改参数后再次导出

### Story 4.5: 实现参数预设系统

作为**UI 开发者**，
我需要在导出选项面板中添加预设选择功能，
以便用户可以快速应用常用配置。

**Acceptance Criteria:**

- **Given** ExportPanel 有多个参数控件
- **When** 添加预设下拉框
- **Then** 提供以下预设：
  | 预设名称 | remesh_type | vertex_count | smooth_iter |
  |---------|-------------|--------------|-------------|
  | 快速导出 | none | -1 | 0 |
  | 高质量四边面 | quad | 5000 | 2 |
  | 游戏优化 | triangle | 3000 | 1 |
  | 自定义 | (用户选择) | (用户输入) | (用户输入) |
- **And** 选择预设后自动填充参数控件
- **And** 手动修改参数后自动切换到"自定义"预设

### Story 4.6: (可选) 实现实时网格预览

作为**UI 开发者**，
我需要在预览区域添加网格线框显示模式，
以便用户可以在导出前预览重网格化效果。

**Acceptance Criteria:**

- **Given** 用户在 ExportPanel 中调整参数
- **When** 参数变化时
- **Then** 在 PreviewWidget 中叠加显示网格线框（wireframe overlay）
- **And** 支持切换显示模式：纯渲染 / 线框 / 混合
- **And** 线框颜色可配置，默认半透明白色
- **And** 此功能为低优先级，可在后续迭代中实现

---

## Implementation Notes

### 依赖库安装

```bash
pip install pynim
pip install gpytoolbox
```

### 代码修改位置

#### 算法层

1. **Mesh 类** (`threestudio/models/mesh.py`):
   - 添加 `quad_remesh()` 方法
   - 添加 `triangle_remesh()` 方法

2. **MeshExporter** (`threestudio/models/exporters/mesh_exporter.py`):
   - 扩展 Config 数据类
   - 在 `export_obj_with_mtl()` 中调用重网格化

3. **配置文件** (`configs/dynamic123-refine.yaml`):
   - 添加 exporter 重网格化配置示例

#### UI 层

4. **DesignWindow** (`designer/views/design_window.py`):
   - 将左侧面板改为 QStackedWidget
   - 添加 `InputPanel` 和 `ExportPanel` 两个页面
   - 连接 Controller 的状态切换信号

5. **新增组件** (`designer/views/widgets/`):
   - `export_panel.py` - 导出选项面板
   - `export_progress_dialog.py` - 导出进度对话框
   - `preset_combo.py` - 预设选择下拉框

6. **DesignController** (`designer/controllers/design_controller.py`):
   - 添加 `generationCompleted` 信号
   - 添加 `exportProgressChanged` 信号
   - 添加 `exportModel()` 方法
   - 添加 `regenerate()` 方法

### 架构设计建议

```
designer/
├── views/
│   ├── design_window.py          # 主窗口（包含 QStackedWidget 切换逻辑）
│   ├── panels/
│   │   ├── __init__.py
│   │   ├── input_panel.py        # 输入面板（现有逻辑抽离）
│   │   └── export_panel.py       # 导出面板（新增）
│   ├── widgets/
│   │   ├── export_progress_dialog.py  # 导出进度对话框
│   │   └── preset_combo.py       # 预设选择组件
│   └── preview_widget.py         # 预览组件（可选添加线框模式）
├── controllers/
│   └── design_controller.py      # 添加导出相关信号和方法
└── models/
    └── export_config.py          # 导出配置数据模型（新增）
```

### 风险与缓解

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| pynim 编译依赖 | 安装失败 | 提供 wheel 或使用 conda |
| 重网格化耗时 | 用户体验 | 显示进度信息，支持异步 |
| 四边面转换失败 | 网格退化 | 回退到三角面重网格化 |
| UI 状态复杂 | 维护困难 | 使用状态机模式管理面板切换 |
| 导出线程安全 | 数据竞争 | 使用 Qt 信号槽机制，避免共享状态 |
