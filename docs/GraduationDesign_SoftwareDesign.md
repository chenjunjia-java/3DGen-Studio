# 3DDesigner（3DGen Studio）毕业设计软件设计细节文档

> 本文档用于毕业论文写作的“软件设计与实现”章节参考，聚焦 **工程化架构能力**、**可扩展性**、**鲁棒性** 与 **性能/并发设计**。  
> 项目以 PyQt6 桌面端为主，包含“模型管理/下载/离线依赖管理”与“DS3D 单视图三维重建算法服务化接入”两条主线。

---

## 目录

- [1. 项目概述](#1-项目概述)
- [2. 需求与约束（工程视角）](#2-需求与约束工程视角)
- [3. 技术栈与关键选型理由](#3-技术栈与关键选型理由)
- [4. 总体架构（分层 + 事件驱动）](#4-总体架构分层--事件驱动)
- [5. 目录结构与模块职责](#5-目录结构与模块职责)
- [6. Model Hub（模型加载器）详细设计](#6-model-hub模型加载器详细设计)
  - [6.1 配置数据（Catalog）](#61-配置数据catalog)
  - [6.2 ViewModel 契约（View 与数据层解耦）](#62-viewmodel-契约view-与数据层解耦)
  - [6.3 下载与状态机（断点续传 + 持久化）](#63-下载与状态机断点续传--持久化)
  - [6.4 线程模型（UI 不阻塞）](#64-线程模型ui-不阻塞)
  - [6.5 顶部轮播图组件](#65-顶部轮播图组件)
  - [6.6 UI/样式系统（QSS）](#66-ui样式系统qss)
- [7. DS3D 算法服务化接入（子进程 + JSONL 事件流）](#7-ds3d-算法服务化接入子进程--jsonl-事件流)
  - [7.1 为什么选择子进程模式](#71-为什么选择子进程模式)
  - [7.2 DS3D Facade（外观类）](#72-ds3d-facade外观类)
  - [7.3 预处理流水线（可复用输入）](#73-预处理流水线可复用输入)
  - [7.4 训练进度回传（Lightning Callback）](#74-训练进度回传lightning-callback)
  - [7.5 本地依赖定位与完整性校验](#75-本地依赖定位与完整性校验)
- [8. 配置管理（AppConfig）与路径策略（Pathlib）](#8-配置管理appconfig与路径策略pathlib)
- [9. 错误处理与容错策略](#9-错误处理与容错策略)
- [10. 性能、并发与可取消性设计](#10-性能并发与可取消性设计)
- [11. 可测试性与工程规范](#11-可测试性与工程规范)
- [12. 安全与供应链风险控制](#12-安全与供应链风险控制)
- [13. 已知限制与后续演进路线](#13-已知限制与后续演进路线)
- [14. DMTet 阶段“可编辑优化网格”技术设计](#14-dmtet-阶段可编辑优化网格技术设计)
  - [14.1 背景与与系统定位](#141-背景与与系统定位)
  - [14.2 数据结构：四面体网格 + SDF + 形变场](#142-数据结构四面体网格--sdf--形变场)
  - [14.3 编辑操作模型（从交互到约束）](#143-编辑操作模型从交互到约束)
  - [14.4 优化目标：可编辑约束项与正则项](#144-优化目标可编辑约束项与正则项)
  - [14.5 交互式增量重优化（局部求解策略）](#145-交互式增量重优化局部求解策略)
  - [14.6 工程落地：与 DS3D worker 的 IPC 设计](#146-工程落地与-ds3d-worker-的-ipc-设计)
  - [14.7 导出与复现：编辑日志、checkpoint 与版本固化](#147-导出与复现编辑日志checkpoint-与版本固化)
  - [14.8 性能评估与用户体验指标](#148-性能评估与用户体验指标)
- [15. Refine 阶段“可编辑重建”亮点设计（已实现）](#15-refine-阶段可编辑重建亮点设计已实现)
  - [15.1 背景与系统定位](#151-背景与系统定位)
  - [15.2 可编辑项清单（UI→算法的控制面）](#152-可编辑项清单ui算法的控制面)
  - [15.3 关键技术 1：动态 guidance scale（CLIP 滑窗 + 对数映射）](#153-关键技术-1动态-guidance-scaleclip-滑窗--对数映射)
  - [15.4 关键技术 2：视角自适应 guidance（azimuth 的 sin 缩放）](#154-关键技术-2视角自适应-guidanceazimuth-的-sin-缩放)
  - [15.5 工程落地：Refine 可编辑协议（JSONL edit events）](#155-工程落地refine-可编辑协议jsonl-edit-events)
  - [15.6 可复现与回滚：Edit Timeline + 快照 checkpoint](#156-可复现与回滚edit-timeline--快照-checkpoint)
  - [15.7 评估指标（论文可量化）](#157-评估指标论文可量化)

---

## 1. 项目概述

本项目是一个桌面端 3D 生成/重建工具原型（UI 参考“Model Hub”设计稿），面向“算法模型包”与“重建任务”的工程化交付，核心包括：

- **Model Hub（模型加载器/模型中心）**  
  - 左侧模型列表、右侧模型详情与下载控制区（下载按钮/进度条/暂停继续/完成提示）  
  - 顶部轮播图（从本地资源目录自动读取并轮换）
  - 下载状态持久化（应用重启恢复）
- **DS3D 单视图三维重建算法的“可集成化改造”**  
  - 从脚本式运行改造为“可被 UI 调度的算法服务”
  - 离线依赖（HuggingFace 模型权重）可配置 + 本地加载
  - 训练/推理过程提供**实时进度事件流**

本设计强调将“UI、控制器、数据模型、存储、后台任务”彻底分离，避免常见的“UI 直接读写模型/文件/网络”的耦合与卡顿。

---

## 2. 需求与约束（工程视角）

### 2.1 功能性需求

- **模型目录可配置**：模型包/依赖下载到指定目录，且可被算法模块读取
- **断点续传**：下载中断后再次启动可恢复进度（至少保证 HF 缓存可恢复）
- **进度可视化**：下载与算法运行均可显示进度，并可暂停/继续/取消
- **容错**：配置缺失、资源目录缺失、下载异常、依赖不完整时不崩溃，给出可理解的错误提示
- **算法接入**：DS3D 以可调度方式运行，不阻塞 UI；输入来自预处理模块（背景/深度/法线/prompt）

### 2.2 非功能性要求

- **UI 响应性**：所有重任务必须离开 UI 主线程（Qt GUI 线程）
- **可维护性**：模块化 + 类型注解 + 明确数据流（signals/slots）
- **可扩展性**：后续可添加更多算法、更多模型依赖，不破坏 UI 层结构
- **可重现性**：配置与版本可固化；模型依赖走本地目录，减少“环境漂移”

---

## 3. 技术栈与关键选型理由

### 3.1 UI：PyQt6 + QSS

- **PyQt6**：成熟的桌面 UI 框架，signal/slot 模型天然适合事件驱动与跨线程通信。
- **QSS**：类似 CSS 的样式系统，便于实现暗色、霓虹、玻璃拟态等统一风格。

### 3.2 并发/后台任务：QThread + QProcess

- **QThread**：适合 I/O 密集任务（下载、文件写入）、轻量后台逻辑；通过信号回传进度，不阻塞 UI。
- **QProcess（子进程）**：适合深度学习训练/推理这种“资源重、依赖多、可能崩”的任务，提供：
  - 崩溃隔离（子进程挂了不拖 UI）
  - 一键取消（terminate/kill）
  - 标准输出事件流（JSONL）

### 3.3 模型下载：huggingface_hub（断点续传/缓存）

HuggingFace 生态提供了稳定的缓存与续传机制，优于手写 HTTP Range：

- `hf_hub_download(..., resume_download=True)`：中断后可恢复下载
- 与 `HF_HOME/HF_HUB_CACHE/TRANSFORMERS_CACHE` 等环境变量协同，实现统一缓存目录管理

---

## 4. 总体架构（分层 + 事件驱动）

整体是 **“分层架构 + 事件驱动（signals/slots）”**，表现为 **MVP/MVC 混合**但边界清晰：

- **View（仅渲染/交互）**
  - 不 import 数据层 Model（避免 View↔Model 直接交互）
  - 仅消费 ViewModel（VM）
- **Controller/Presenter（业务编排）**
  - 只发 signals，不持有 View
  - 读取 Model/Storage，驱动 Services
  - 将 Model 转换为 VM 给 View
- **Model（纯数据）** + **Storage（持久化）** + **Services（后台执行）**

典型数据流：

```mermaid
flowchart LR
  User((User)) --> View[View: PyQt Widgets]
  View -->|user intent| Controller[Controller: QObject]
  Controller --> Model[Model: catalog/state structs]
  Controller --> Storage[Storage: state.json/config]
  Controller --> Services[Services: QThread/QProcess workers]
  Services -->|signals/progress| Controller
  Controller -->|VM signals| View
```

关键约束（保证可维护性）：

- Controller **不引用 View**
- View **不引用 Model/Storage/Services**
- 只有 Controller 了解“真实业务对象”

---

## 5. 目录结构与模块职责

项目核心目录：

```
application/
  RawAssets/
    QssStyle/                 # demo.qss + model_hub.qss
    Sprites/Loader/           # 轮播图资源
    config/
      model_catalog.json      # 模型目录配置（可扩展 HF 依赖）
      app_config.json         # 项目级配置（开发/测试）
  Scripts/
    model_hub/                # UI 模块（Model Hub）
      controllers/
      models/
      storage/
      services/
      views/
      view_models.py
      main.py
    shared/
      app_config.py           # 统一的应用配置/路径管理（HF cache/modelsDir）
    algorithm/
      DS3D/                   # DS3D 算法（已服务化改造）
        ds3d_api/             # runner/events/preprocess/paths/callbacks
        worker_main.py        # 子进程入口
        run.py                # DS3DAlgorithm 外观类（无 main）
docs/
  GraduationDesign_SoftwareDesign.md
```

---

## 6. Model Hub（模型加载器）详细设计

### 6.1 配置数据（Catalog）

配置文件：`application/RawAssets/config/model_catalog.json`  
用于驱动左侧模型列表与右侧详情，并描述下载类型：

- `downloadType="mock"`：演示下载/本地模拟
- `downloadType="huggingface"`：从 HuggingFace repo snapshot 下载到本地目录

典型字段（简化）：

- `id/displayName/tag/description/...`
- `downloadType`
- `hfRepoId/hfRevision/hfLocalSubdir`

加载策略：

- Controller 启动时读取 catalog
- 若文件缺失/JSON 解析失败：使用内置默认列表（保证 UI 可启动）

### 6.2 ViewModel 契约（View 与数据层解耦）

文件：`application/Scripts/model_hub/view_models.py`

核心 VM：

- `ModelListItemVM`：左侧列表展示数据
- `ModelDetailsVM`：右侧标题/描述/specs 按钮文本等
- `DownloadStateVM`：下载区展示（状态、进度、速度、错误）

设计意图：

- View 只“展示字符串/数值”，不依赖任何业务数据结构
- Controller 在内部完成格式化（如 bytes → GB 文本）与状态机映射

### 6.3 下载与状态机（断点续传 + 持久化）

下载状态数据结构：`model_hub/models/download_state.py`  
持久化：`model_hub/storage/state_store.py` → `%LOCALAPPDATA%/3DGenStudio/state.json`

状态机（核心状态）：

- `not_started`：未开始
- `downloading`：下载中
- `paused`：暂停/中断恢复点
- `completed`：完成
- `failed`：失败（含错误信息）

关键策略：

- **节流保存**：Controller 接收到 progress 后每 ~0.8s 写一次 `state.json`，避免频繁 IO，同时保证崩溃恢复。
- **启动归一化**：若上次退出时仍处于 `downloading`，启动后转为 `paused`，避免 UI 误判“仍在下载中”。

### 6.4 线程模型（UI 不阻塞）

下载属于 I/O 密集，全部放到后台：

- Mock：`MockDownloaderWorker`（QThread + signals）
- HF：`HuggingFaceDownloaderWorker`（QThread + huggingface_hub）

UI 主线程仅：

- 发出“开始/暂停/继续/取消”的 intent 到 Controller
- 接收 Controller 的 VM signals 更新 UI

### 6.5 顶部轮播图组件

文件：`model_hub/views/widgets/image_carousel.py`

设计要点：

- 自动读取 `RawAssets/Sprites/Loader/*.png`
- 计时切换、淡入淡出
- 资源缺失时显示占位文本，不崩溃

### 6.6 UI/样式系统（QSS）

文件：

- `application/RawAssets/QssStyle/demo.qss`：基础暗色
- `application/RawAssets/QssStyle/model_hub.qss`：玻璃拟态/霓虹描边/按钮与进度条主题

通过 `model_hub/main.py` 在启动时加载并设置 `app.setStyleSheet(...)`。

---

## 7. DS3D 算法服务化接入（子进程 + JSONL 事件流）

### 7.1 为什么选择子进程模式

深度学习训练/推理的典型问题：

- CUDA/torch 初始化与显存占用复杂
- 依赖多、可能发生 native crash
- 运行时间长，取消需求强

因此采用 **QProcess 子进程**运行 DS3D worker：

- 崩溃隔离：算法挂了 UI 不崩
- 可取消：terminate→kill
- 事件回传：stdout 输出 JSONL，UI 可实时解析

### 7.2 DS3D Facade（外观类）

文件：`application/Scripts/algorithm/DS3D/run.py`

- 不再提供 main/CLI
- 统一对外接口 `DS3DAlgorithm`，封装：
  - `build_cfg(...)`
  - `run_from_cfg(...)`
  - `run(...)`
  - `validate_local_only_dependencies(...)`

外观模式的价值：

- 外部调用者（runner/worker）不需要关心内部拆分函数
- 便于后续替换实现或添加更多模式（train/test/export）

### 7.3 预处理流水线（可复用输入）

路径：`application/Scripts/algorithm/DS3D/ds3d_api/preprocess/*`

输出统一结构 `PreprocessResult`：

- `image_rgba.png`
- `depth.png`（占位/可替换 MiDaS）
- `normal.png`（占位/可替换法线网络）
- `prompt`（BLIP 本地生成）

预处理与主算法解耦后可以：

- 单独运行并缓存结果（重复实验不必重复预处理）
- UI 侧可先展示预处理结果以提升可解释性

### 7.4 训练进度回传（Lightning Callback）

文件：`ds3d_api/pl_callbacks.py`

实现 `JsonlTrainProgressCallback`：

- 在 `on_train_start/on_train_batch_end` 输出 JSONL progress
- UI 解析后显示训练进度条

### 7.5 本地依赖定位与完整性校验

文件：`ds3d_api/paths.py`

约定结构：

- `<model_root>/stable-diffusion-v1-5/`
- `<model_root>/stable-zero123/`
- `<model_root>/blip-image-captioning-large/`

提供：

- `getDependencyPath(model_root, "sd15")`：直接返回本地路径
- `checkDependency(...)`：轻量完整性校验（缺关键文件返回 missingFiles）

配合 View/Controller 可实现：

- “未下载依赖 → 显示 Download”
- “已完整 → 显示 Ready/Start”

---

## 8. 配置管理（AppConfig）与路径策略（Pathlib）

统一配置文件：`application/Scripts/shared/app_config.py`

- 默认配置位置：`%LOCALAPPDATA%/3DGenStudio/app_config.json`
- 开发配置位置：`application/RawAssets/config/app_config.json`

主要目的：

- 统一 `modelsDir` 与 `huggingfaceCacheDir`
- 统一设置 HF 环境变量（`applyHuggingFaceEnv`）
- 保证项目不依赖 PowerShell/Conda 会话的隐式环境

路径统一使用 `pathlib.Path`：

- 拼接健壮
- 跨平台更容易（Windows/macOS/Linux）
- 易于做 `resolve()/exists()` 校验

---

## 9. 错误处理与容错策略

关键容错点：

- Catalog 缺失/解析失败：回退默认数据，UI 不崩
- Loader 图片目录缺失：轮播显示占位
- HF 下载缺依赖：明确报错“缺少 huggingface_hub”
- 本地模型不完整：通过 `checkDependency` 提示缺失文件
- DS3D 运行异常：worker JSONL error → UI toast/log

原则：

- “可预期错误”用明确提示与可恢复操作（Retry/Resume）
- “不可预期错误”也要 fail-safe（不崩 UI，记录 details）

---

## 10. 性能、并发与可取消性设计

- UI 主线程：只做渲染与事件分发
- 下载：QThread（可 pause/resume/cancel）
- 算法：QProcess（可 terminate/kill）
- 状态存档：节流写入，避免 IO 颠簸

取消策略：

- 下载：协作式 cancel（HF：文件粒度；Mock：tick 粒度）
- 算法：强制 kill（进程级最可靠）

---

## 11. 可测试性与工程规范

- 纯 Python 层（Model/Storage/paths）可单元测试
- ViewModel 转换函数可测试（输入状态 → 输出文本）
- 子进程 runner 可用“伪 worker”注入模拟 JSONL 流做集成测试

工程规范：

- 类型注解 + dataclass
- 模块化分层（禁止跨层 import）
- 尽量把副作用（环境变量、IO）集中到单一入口（worker/config store）

---

## 12. 安全与供应链风险控制

HuggingFace 依赖存在供应链风险：

- 默认采用 **local_files_only**（算法运行阶段不联网）
- 下载阶段可以做：
  - revision 固定（commit hash）提升可重现性
  - SHA256 校验（后续可加到 catalog）
  - 受控下载源（企业内网镜像）

---

## 13. 已知限制与后续演进路线

### 13.1 当前限制

- HF 下载进度目前以“文件数”为主（可进一步统计 bytes 总量）
- HF 下载暂停/继续是“文件粒度协作式”，无法 mid-file 精确暂停
- 预处理深度/法线为占位实现（后续接 MiDaS/NormalNet）

### 13.2 后续演进（建议写入论文展望）

- 下载层升级为“字节级进度 + ETA + 速度曲线”
- 统一配置：ModelHub AppPaths 与 shared/app_config 进一步收敛为单一来源
- 增加任务队列：多模型下载队列、多 DS3D 任务排队
- 增加可视化：预处理结果预览、重建 mesh/texture viewer
- **新增亮点：Refine 阶段可编辑（实时调参/Prompt 编辑/ROI 约束/回滚）**  
  - 在不重启训练的前提下，用户可在 refine 阶段实时修改 prompt、guidance 强度与动态调度策略，并可对指定区域（ROI）施加约束，实现“人机协同的可控细化”。

---

## 14. DMTet 阶段“可编辑优化网格”技术设计

> 本章面向论文“关键技术与实现细节”部分，重点展示：**可编辑几何表示**、**交互约束建模**、**增量重优化策略**与**工程落地（IPC/可复现）**。  
> 本项目 DS3D 已包含 `tetrahedra-sdf-grid`（四面体网格 SDF + 形变场）几何模块，属于 DMTet/Marching Tetrahedra 体系的一种工程实现。

### 14.1 背景与与系统定位

#### 14.1.1 为什么在重建后需要“可编辑优化”

单视图三维重建在工程落地时常出现两类问题：

- **先验偏差**：guidance（如 SDS/VSD）会把几何拉向“训练集先验”，导致细节不符合用户主观需求。
- **局部缺陷**：遮挡/材质/光照造成局部几何缺失或鼓包，需要人工“雕刻修复”。

因此系统需要一个“后处理/编辑阶段”：

- 用户提供显式意图（推/拉/平滑/锁定/切割等）
- 系统在保持整体一致性（与输入图像/渲染损失/正则）的同时做**增量优化**

#### 14.1.2 DMTet 在本系统中的位置

在 DS3D 中，几何模块 `TetrahedraSDFGrid`（文件：`application/Scripts/algorithm/DS3D/threestudio/models/geometry/tetrahedra_sdf_grid.py`）核心是：

- `sdf ∈ R^{Nv×1}`：tet grid 顶点的 signed distance
- `deformation ∈ R^{Nv×3}`：tet grid 顶点的形变向量（可选开关）
- `MarchingTetrahedraHelper(resolution, load/tets/xxx_tets.npz)`：从 tet 网格提取等值面 mesh

“可编辑优化网格”阶段的工程目标：

- 保持 **tet grid 表示**作为唯一可优化状态（避免直接在三角网格上做不可导/不可控的操作）
- 将用户编辑转为 **可微约束**（loss terms），在有限步数内收敛
- 允许“局部编辑、局部重优化”，满足交互性能要求

### 14.2 数据结构：四面体网格 + SDF + 形变场

#### 14.2.1 四面体网格（tet grid）

预生成 tet 网格包含：

- `grid_vertices (Nv×3)`：基础顶点坐标（一般在标准化空间）
- `tets (Nt×4)`：每个 tet 由 4 个顶点索引组成
- `points_range/bbox`：用于在标准空间与世界空间之间缩放/映射

在代码中，tet 网格由 `MarchingTetrahedraHelper` 加载，例如：

- `load/tets/{resolution}_tets.npz`

工程意义：

- 结构固定（只优化标量/形变），优化更稳定
- 可对局部区域选择 active set（只更新少量顶点）

#### 14.2.2 SDF 与形变场

在可编辑阶段，推荐把可优化变量拆成两组：

- **主变量**：`deformation`（更直观地表达“表面推拉/雕刻”）
- **辅变量**：`sdf`（用于保持等值面位置、修正拓扑/厚度）

原因：

- 仅优化 `sdf` 容易出现局部“薄壳/毛刺”
- 仅优化 `deformation` 会受等值面采样约束，需要 `sdf` 微调以贴合

#### 14.2.3 Surface mesh 与 tet grid 的映射（编辑的关键）

用户编辑通常发生在提取出的三角 mesh 上，但优化发生在 tet grid 上。需要两层映射：

1) **surface vertex → tet**：找到该 surface vertex 所在的 tet（或邻域 tet）
2) **barycentric 表达**：用 tet 的 4 个顶点线性组合重建 surface vertex  
   \[
   \mathbf{v} = \sum_{k=1}^{4} w_k \mathbf{p}_k,\quad \sum w_k=1,\ w_k \ge 0
   \]

这样“编辑目标位置 \(\mathbf{v}^{target}\)”就能通过 `p_k`（tet 顶点坐标 + deformation）反向传播到优化变量。

> 论文写作建议：强调这是“可编辑与可导优化之间”的桥梁，是工程化难点。

### 14.3 编辑操作模型（从交互到约束）

本毕业设计建议实现以下最小但完整的编辑闭环（足以体现技术能力）：

#### 14.3.1 Sculpt（推/拉雕刻）

交互输入：

- `center`：刷子中心（世界坐标）
- `radius`：影响半径
- `delta`：沿法线的位移（push/pull）

约束建模（推荐两种实现路径）：

- **路径 A：对 surface vertices 做位置约束（更直观）**
  - 选取 brush 覆盖的 surface 顶点集合 \(\Omega\)
  - 目标位置：\(\mathbf{v}_i^{target}=\mathbf{v}_i+\delta\mathbf{n}_i\)
  - loss：
    \[
    \mathcal{L}_{pos}=\sum_{i\in\Omega}\|\mathbf{v}_i-\mathbf{v}_i^{target}\|_2^2
    \]
  - 通过 barycentric 映射把 \(\mathbf{v}\) 写成 tet 顶点变量的函数

- **路径 B：直接对 tet 顶点 deformation 做目标约束（工程更稳）**
  - 选取 brush 覆盖的 tet 顶点集合 \(\Omega_t\)
  - 将 \(\Delta\) 分配到该集合（例如高斯权重衰减）
  - loss：
    \[
    \mathcal{L}_{def}=\sum_{j\in\Omega_t}\|\mathbf{d}_j-\mathbf{d}_j^{target}\|_2^2
    \]

工程建议：毕业设计优先路径 B（更稳定、实现成本更低、易做局部 active set），同时在论文里给出路径 A 作为扩展方向。

#### 14.3.2 Pin/Lock（局部锁定）

目的：防止优化时把用户不想动的区域“拉走”。

实现方案：

- 对 pinned 区域的 deformation 加强约束：
  \[
  \mathcal{L}_{pin}=\sum_{j\in\Omega_{pin}}\|\mathbf{d}_j-\mathbf{d}_j^{ref}\|_2^2
  \]
- 或直接把 pinned 顶点从 optimizer 参数组里移除（冻结子集）

#### 14.3.3 Smooth（平滑刷）

可用于消除雕刻导致的局部噪声或锯齿。

常用正则项：

- Laplacian 平滑（可在 tet 邻接或 surface 邻接上做）：
  \[
  \mathcal{L}_{lap}=\sum_i\|\mathbf{p}_i-\frac{1}{|\mathcal{N}(i)|}\sum_{j\in\mathcal{N}(i)}\mathbf{p}_j\|_2^2
  \]
- deformation L2 正则（避免发散）：
  \[
  \mathcal{L}_{def\_mag}=\sum_i\|\mathbf{d}_i\|_2^2
  \]

### 14.4 优化目标：可编辑约束项与正则项

可编辑阶段的总损失（论文可写为“多项式损失”）：

\[
\mathcal{L}=\mathcal{L}_{render}+\lambda_{edit}\mathcal{L}_{edit}+\lambda_{reg}\mathcal{L}_{reg}
\]

- \(\mathcal{L}_{render}\)：保持与输入图像一致性（可选项；交互编辑时可降低权重以提速）
- \(\mathcal{L}_{edit}\)：用户意图约束（`pos/def/pin/smooth` 等）
- \(\mathcal{L}_{reg}\)：几何正则（`laplacian/edge-length/def-mag/sdf-smooth` 等）

工程落地建议把权重做成“模式预设”：

- **Preview 模式（交互）**：\(\lambda_{edit}\) 大，\(\lambda_{render}\) 小，步数少（20~50）
- **Finalize 模式（收敛）**：\(\lambda_{render}\) 回升，加入更多正则，步数多（200+）

### 14.5 交互式增量重优化（局部求解策略）

交互编辑的核心矛盾：**实时性 vs 稳定性**。推荐工程策略如下：

#### 14.5.1 Active set（只优化局部顶点）

- 将 brush 覆盖区域映射到 tet 顶点索引集合 \(\Omega_t\)
- optimizer 只更新 \(\Omega_t\) 的 deformation（以及可选的 sdf）
- 非 \(\Omega_t\) 顶点的梯度置零或不参与参数组

优点：

- 计算量与内存随区域大小缩放，交互稳定
- 可把每次编辑限定在几百~几千顶点，满足实时

#### 14.5.2 两阶段求解（更稳定）

1) **deformation-first**：只优化 deformation，使形状朝编辑目标移动  
2) **sdf-fine-tune**：小步优化 sdf，修正等值面贴合（避免薄壳）

#### 14.5.3 退化检测与回滚

可编辑优化常见退化：自交、极短边、法线翻转。建议实现：

- 每 N 步提取一次 mesh 做质量检查（快速指标即可）
- 若退化超过阈值：回滚到上一次 checkpoint（或减小 lr/步长）

#### 14.5.4 网格质量约束（推荐）

- Edge length 正则：避免出现极短边导致数值问题
- deformation clamp：限制最大形变 \(\|\mathbf{d}_i\| < d_{max}\)
- Outlier faces removal：对小连通分量面片做剔除（系统已有开关思想）

### 14.6 工程落地：与 DS3D worker 的 IPC 设计

当前系统 DS3D 以 **子进程**运行（QProcess），因此编辑交互需要 IPC（进程间通信）。论文可写两种方案并说明取舍：

#### 方案 A（推荐用于毕业设计）：文件式编辑日志（edits.jsonl）

- UI 将编辑操作追加写入：`<job_output>/edits.jsonl`
- DS3D worker 训练/编辑循环中轮询文件末尾（类似 tail）
- 优点：实现简单、稳定、天然可复现（日志即实验记录）
- 缺点：延迟取决于轮询间隔（可做到 100ms~500ms）

事件示例：

```json
{"type":"edit","time":123.4,"op":"sculpt","center":[0.1,0.2,0.3],"radius":0.15,"delta":0.02}
{"type":"edit","time":125.0,"op":"pin","tet_vertex_ids":[1,2,3]}
{"type":"edit","time":126.0,"op":"smooth","center":[0.0,0.1,0.2],"radius":0.2,"strength":0.5}
```

#### 方案 B（更实时）：stdin/stdout 双向 JSONL

- UI 通过 QProcess 写入 `stdin` 发送编辑事件
- worker stdout 继续输出 progress/artifact
- 优点：低延迟
- 缺点：需要处理缓冲与协议健壮性（工程复杂度更高）

论文写作建议：方案 A 作为毕业设计落地方案，方案 B 作为后续工作。

### 14.7 导出与复现：编辑日志、checkpoint 与版本固化

为了论文实验可复现，建议统一输出以下文件：

- `edits.jsonl`：编辑操作序列（可重放）
- `ckpts/last.ckpt`：训练/几何参数 checkpoint
- `export/mesh.obj`：最终导出 mesh
- `meta.json`：记录 HF revision、关键超参数、时间戳、环境信息

### 14.8 性能评估与用户体验指标

建议在论文中给出量化指标（体现工程能力）：

- **交互延迟**：一次编辑到看到更新 mesh 的时间（Preview 目标 < 200ms；Finalize < 2s）
- **局部优化耗时**：active set 大小 vs step 数 vs GPU 占用曲线
- **网格质量**：极短边比例、翻转面比例、非流形比例（可用简单统计）
- **一致性变化**：编辑前后重投影误差/渲染损失变化（若启用 \(\mathcal{L}_{render}\)）

---

## 15. Refine 阶段“可编辑重建”亮点设计（已实现）

> 本章面向毕业设计“创新点/亮点”与“关键技术实现”部分。与第 14 章的 **几何后处理编辑（DMTet）**不同，本章强调 **在 refine 训练阶段内的在线可编辑（in-training editing）**：用户在算法迭代过程中即时注入意图，系统将其转化为可微约束与调度策略，并稳定地作用于下一轮优化。

### 15.1 背景与系统定位

单视图 3D 重建常见矛盾是：模型需要迭代才能收敛，但用户往往在看到中间结果后才产生“更想要什么”的明确意图（例如更锐利的边缘、弱化某些纹理、调整风格/细节强度）。若每次修改都要重启训练，会导致：

- **迭代成本高**：重启会重复已学到的结构细节，浪费时间与显存。
- **交互闭环断裂**：用户意图无法及时反馈到优化过程中，体验差。
- **不可控性强**：仅靠固定 schedule 的 guidance，很难适配不同视角/不同收敛阶段。

因此，本项目在 DS3D 的 refine 阶段引入“可编辑控制面”，并与现有系统实现对齐：

- 训练系统入口：`application/Scripts/algorithm/DS3D/threestudio/systems/dynamic123.py`（注册名 `dynamic123-system`）
- refine 分支：`cfg.refinement=True` 时启用 2D/3D guidance 融合、CLIP 约束与动态调度策略

### 15.2 可编辑项清单（UI→算法的控制面）

在 refine 阶段，UI 对算法提供最小但完整的一组“在线可编辑参数”（建议在论文中以“控制面参数表”呈现）：

- **Prompt 类**
  - `prompt`：主 prompt（支持实时编辑）
  - `negative_prompt`：负向 prompt（抑制不想要的细节）
  - `view_dependent_prompt`：按视角追加（例如 `front/side/back view`），与现有方向提示逻辑兼容
- **Guidance 强度类**
  - `guidance_2d_scale=[min,max]`：2D guidance 的动态范围
  - `guidance_3d_scale=[min,max]`：3D guidance 的动态范围
  - `use_dynamic_scale`：是否启用动态 scale（允许在训练中切换）
- **动态调度策略类（可编辑的“策略超参”）**
  - `dynamic_guidance_window / dynamic_guidance_update_interval`
  - `dynamic_guidance_log_beta / dynamic_guidance_delta_cap`
  - `view_angle_sin_beta`：视角自适应缩放强度
- **区域约束类（ROI，可选但论文亮点强）**
  - `roi_mask`：用户在输入图像/渲染图上圈定区域（例如前景细化、背景抑制）
  - `roi_weight`：ROI 相关损失权重（细化时提高局部控制力）

工程原则：这些参数均可在 **不中断进程** 的情况下更新，并在下一次 `training_step` 生效；关键状态（prompt embedding、动态滑窗）需要按策略刷新或延续，以保持稳定性。

### 15.3 关键技术 1：动态 guidance scale（CLIP 滑窗 + 对数映射）

refine 阶段的一个工程化问题是：固定 guidance scale 往往在不同阶段表现两极：

- 早期 scale 太大 → 结构不稳、产生伪细节
- 后期 scale 太小 → 细节难以收敛、质感偏软

本项目采用 **“CLIP 相似度滑窗增益 → 对数归一化 → 映射到 [min,max]”**的动态调度（在 `dynamic123.py` 中实现），核心思想：

- 用 CLIP similarity 近似衡量“当前渲染与目标（GT/参考）的一致性改善速度”
- 取滑窗内平均增量 \(\Delta \bar{S}\)，仅对正增量做响应（避免震荡）
- 通过对数映射压缩极端值，得到稳定的归一化系数 \(norm\in[0,1]\)

论文可写为：

\[
\Delta \bar{S}=\frac{S_{last}-S_{first}}{L-1},\quad
norm=\frac{\log(1+\beta \cdot \max(\Delta \bar{S},0))}{\log(1+\beta\cdot cap)}
\]

最终映射为：

\[
scale=scale_{min}+(scale_{max}-scale_{min})\cdot norm
\]

该策略的价值：

- **自适应**：收敛快时增加约束强度，收敛慢/停滞时自动回落
- **稳健**：滑窗与对数映射抑制噪声，避免 step-to-step 抖动
- **可编辑**：窗口大小、更新间隔、\(\beta\)、cap 可在 UI 中实时调节，适配不同任务/风格

### 15.4 关键技术 2：视角自适应 guidance（azimuth 的 sin 缩放）

在单视图重建里，不同视角的“不确定性”差异很大：侧视/背视往往更依赖先验，正视更容易贴近输入。为此，refine 阶段引入一个轻量视角因子（已在 `dynamic123.py` 中落地）：

- 输入：随机相机的 `azimuth`（\([-180^\circ,180^\circ]\)）
- 将 \(|azimuth|\) 映射到 \([0,\pi]\)，取半角正弦得到 \(sin\_factor\in[0,1]\)
- 用 \(sin\_factor^{\beta}\) 控制缩放曲线陡峭程度（\(\beta\) 可编辑）

\[
sin\_factor=\sin(\theta/2)^{\beta},\quad \theta=\mathrm{deg2rad}(\mathrm{clamp}(|azimuth|,0,180))
\]

工程意义：

- **按视角分配约束**：对侧面/背面（更难）给予更强 guidance，减少塌陷与漂移
- **与动态 scale 正交**：一个控制“随训练进度/收敛速度”的全局强度，一个控制“随视角”的局部强度
- **可解释**：曲线与参数含义清晰，便于论文描述与消融实验

### 15.5 工程落地：Refine 可编辑协议（JSONL edit events）

Refine 可编辑的工程关键，是把 UI 的操作变成稳定、可扩展、可复现的协议。延续第 7 章/第 14 章的思想，建议统一采用 **JSONL 事件**：

- **UI → worker**：发送 `type="edit"` 的控制事件（stdin 或文件式日志均可）
- **worker → UI**：继续输出 `stage/progress/artifact/log/error` 等事件

事件示例（论文可直接引用）：

```json
{"type":"edit","scope":"refine","op":"update_prompt","prompt":"a ceramic teapot, studio lighting","negative_prompt":"low quality, blur"}
{"type":"edit","scope":"refine","op":"update_scales","guidance_2d_scale":[1.5,6.0],"guidance_3d_scale":[0.5,3.0],"use_dynamic_scale":true}
{"type":"edit","scope":"refine","op":"update_schedule","dynamic_guidance_window":20,"dynamic_guidance_update_interval":20,"dynamic_guidance_log_beta":10.0,"dynamic_guidance_delta_cap":0.01,"view_angle_sin_beta":1.0}
{"type":"edit","scope":"refine","op":"set_roi","roi_mask_path":".../roi.png","roi_weight":2.0}
{"type":"edit","scope":"refine","op":"snapshot","name":"before_detail_boost"}
{"type":"edit","scope":"refine","op":"rollback","name":"before_detail_boost"}
```

实现要点（工程可落地、论文表达清晰）：

- **幂等性**：同一类参数更新可重复发送，worker 以“最后一次”为准。
- **热更新边界**：prompt 更新需刷新 text embedding 缓存；动态滑窗可选择“保留历史”或“重置”（作为可配置策略写入论文）。
- **线程/进程安全**：解析与应用更新必须是非阻塞的，避免影响训练主循环；建议用队列在 step 边界统一 apply。

### 15.6 可复现与回滚：Edit Timeline + 快照 checkpoint

为了把“可编辑”转化为“可复现实验”，Refine 阶段必须输出可重放的时间线：

- `edit_timeline.jsonl`：记录所有 edit events（顺序即实验过程）
- `meta.json`：记录关键超参、随机种子、HF revision、代码版本信息
- `ckpts/<name>.ckpt`：在 `snapshot` 时保存训练状态（或至少保存几何/材质参数）

这样论文中可以给出两类对照实验：

- **无编辑 vs 有编辑**：量化编辑带来的质量提升与收敛速度变化
- **可回滚性**：展示“编辑失误→回滚→继续优化”的工程可靠性

### 15.7 评估指标（论文可量化）

建议给出能体现“工程 + 算法”的指标组合：

- **交互延迟**：一次 edit event 生效到结果可见的时间（目标 < 1~2 个迭代周期）
- **稳定性**：编辑后 loss 曲线是否出现爆炸/震荡（可用方差或最大梯度统计）
- **质量提升**：CLIP 相似度提升、重投影误差变化、或用户主观评分（MOS）
- **可复现性**：相同 edit timeline + seed 的重复运行结果一致性（差异统计）

## 附录 A：典型时序（下载 + DS3D 任务）

```mermaid
sequenceDiagram
participant UI as View
participant C as Controller
participant D as Downloader(QThread)
participant S as StateStore
participant P as DS3D(QProcess)

UI->>C: clickDownload(modelId)
C->>D: start(job)
D-->>C: progress(...)
C->>S: save(state.json)
C-->>UI: downloadStateChanged(DownloadStateVM)

UI->>C: clickGenerate3D()
C->>P: start DS3D worker
P-->>C: JSONL progress/stage/artifact
C-->>UI: update progress/log panel
```

---

## 附录 B：核心接口与数据契约（论文写作友好版）

本附录以“接口表 + 字段解释”的形式，方便在论文中直接引用。

### B.1 Model Hub 信号/接口总览（Controller ↔ View）

> 设计原则：**View 只消费 ViewModel（VM）**，不 import/依赖业务 Model。

| 模块 | 方向 | 名称 | 输入/输出 | 说明 |
|---|---|---|---|---|
| `ModelHubWindow` | View→Controller | `selectModel(modelId)` | `str` | 用户点击左侧模型项 |
| `ModelHubWindow` | View→Controller | `startDownload(modelId)` | `str` | 点击下载按钮 |
| `ModelHubWindow` | View→Controller | `pauseDownload()` / `resumeDownload()` | - | 暂停/继续下载 |
| `ModelHubController` | Controller→View | `modelListChanged` | `list[ModelListItemVM]` | 列表数据（已格式化） |
| `ModelHubController` | Controller→View | `selectedModelChanged` | `ModelDetailsVM` | 详情面板数据 |
| `ModelHubController` | Controller→View | `downloadStateChanged` | `DownloadStateVM` | 下载区状态 |
| `ModelHubController` | Controller→View | `carouselImagesChanged` | `list[Path]` | 轮播图片路径 |
| `ModelHubController` | Controller→View | `toastRequested(level,msg)` | `str,str` | 轻提示/错误信息 |

### B.2 ViewModel 字段解释

#### `ModelListItemVM`

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | `str` | 模型唯一 ID（catalog key） |
| `title` | `str` | 左侧列表显示名 |
| `tag` | `str` | 右侧标签（如版本号/算法系列） |

#### `ModelDetailsVM`

| 字段 | 类型 | 说明 |
|---|---|---|
| `id/title/tag/description` | `str` | 基础展示字段 |
| `fileSizeText` | `str` | 已格式化文本（如 `4.50 GB`） |
| `vramText` | `str` | 显存需求文本 |
| `estTimeText` | `str` | 预估时间文本 |
| `downloadButtonText` | `str` | 下载按钮文本（Controller 负责映射） |
| `downloadEnabled` | `bool` | 是否可点击 |

#### `DownloadStateVM`

| 字段 | 类型 | 说明 |
|---|---|---|
| `status` | `str` | `not_started/downloading/paused/completed/failed` |
| `progressKind` | `str` | `bytes` 或 `files`（HF 快照下载为 files） |
| `done/total` | `int` | 进度数值（字节或文件数） |
| `speedText` | `str` | 已格式化速度（仅 bytes 模式） |
| `detailText` | `str` | 已格式化“当前/总量”文本 |
| `errorText` | `str` | 错误文本（failed 时展示） |

### B.3 `state.json`（下载状态持久化）建议 Schema

> 当前实现为单文件存档，可在论文中说明“原子替换写入 + 节流保存”。

```json
{
  "version": 1,
  "downloads": {
    "ds3d_sd15": {
      "modelId": "ds3d_sd15",
      "status": "paused",
      "progressKind": "files",
      "bytesDownloaded": 123,
      "totalBytes": 456,
      "speedBytesPerSec": 0.0,
      "partFilePath": "",
      "finalFilePath": "C:/Users/.../3DGenStudio/models/ds3d/stable-diffusion-v1-5",
      "updatedAt": "2026-02-17T...",
      "errorMessage": ""
    }
  }
}
```

> 字段名沿用历史（`bytesDownloaded/totalBytes`），在 `files` 模式下表示“文件数”，用于保持兼容与最小改动成本。

### B.4 JSONL 事件协议（DS3D/下载子进程可复用）

> 设计目标：**一行一个 JSON**（JSON Lines），方便 UI 增量解析与实时刷新。

公共字段：

- `type`：`stage/progress/artifact/log/error`
- `jobId`：任务 ID

#### `stage`

```json
{"type":"stage","jobId":"<id>","name":"preprocess"}
```

#### `progress`

```json
{"type":"progress","jobId":"<id>","stage":"train","current":120,"total":2000,"message":""}
```

#### `artifact`

```json
{"type":"artifact","jobId":"<id>","kind":"trial_dir","path":".../Results/xxx"}
```

#### `error`

```json
{"type":"error","jobId":"<id>","message":"DS3D 运行失败","details":"...stack or reason..."}
```

---

## 附录 C：架构图/状态机图（可直接截图放论文）

### C.1 Model Hub 分层与关键类关系（类图）

```mermaid
classDiagram
direction LR

class ModelHubWindow {
  -ModelHubController _controller
  +selectModel()
  +startDownload()
}

class ModelHubController {
  -StateStore _state_store
  -ModelCatalog _catalog
  -DownloaderWorker _download_worker
  +startup()
  +selectModel()
  +startDownload()
  +pauseDownload()
  +resumeDownload()
  <<QObject>>
}

class ModelCatalog {
  +load() (items,err)
}

class StateStore {
  +load() (snapshot,err)
  +save(snapshot)
}

class MockDownloaderWorker {
  +start(job)
  +pause()
  +resume()
  +cancel()
  <<QObject>>
}

class HuggingFaceDownloaderWorker {
  +start(job)
  +pause()
  +resume()
  +cancel()
  <<QObject>>
}

class AppConfigStore {
  +load() AppConfig
  +applyHuggingFaceEnv()
}

class ModelListItemVM
class ModelDetailsVM
class DownloadStateVM

ModelHubWindow --> ModelHubController
ModelHubController --> ModelCatalog
ModelHubController --> StateStore
ModelHubController --> MockDownloaderWorker
ModelHubController --> HuggingFaceDownloaderWorker
ModelHubController --> ModelListItemVM
ModelHubController --> ModelDetailsVM
ModelHubController --> DownloadStateVM
AppConfigStore ..> HuggingFaceDownloaderWorker : provide cache dir
```

> 论文强调点：**View 只依赖 VM**；Controller 不引用 View；后台 worker 通过 signals 回传，UI 主线程不阻塞。

### C.2 下载状态机（state diagram）

```mermaid
stateDiagram-v2
  [*] --> not_started
  not_started --> downloading: startDownload
  downloading --> paused: pause / app_exit
  paused --> downloading: resume
  downloading --> completed: finished
  downloading --> failed: error
  paused --> failed: error
  failed --> downloading: retry
  completed --> [*]
```

### C.3 DS3D 子进程任务（启动/取消）时序图

```mermaid
sequenceDiagram
participant UI as UI(View)
participant C as Controller
participant Proc as QProcess(DS3D worker)
participant Algo as DS3DAlgorithm

UI->>C: clickGenerate(jobSpec)
C->>Proc: start(worker_main.py ...)
Proc-->>C: JSONL {type:stage,name:preprocess}
Proc-->>C: JSONL {type:progress,stage:train,...}
Proc-->>C: JSONL {type:artifact,kind:trial_dir,...}
C-->>UI: update progress/log panel
UI->>C: cancel
C->>Proc: terminate (timeout->kill)
```

---

## 附录 D：论文写作可复用“实现细节模板”（推荐段落结构）

为了让论文表达更“工程化”，建议将每个关键模块按以下模板写作：

1. **问题与目标**：要解决什么工程痛点（卡 UI、不可复现、依赖耦合等）
2. **设计约束**：线程模型、依赖隔离、离线要求、可取消性、可扩展性
3. **架构方案**：分层图/类图/时序图（可用本附录图）
4. **关键实现**：核心数据结构、状态机、接口表、伪代码
5. **容错与边界情况**：缺配置、网络中断、资源缺失、重启恢复
6. **性能与评估**：响应性、吞吐、延迟、资源占用
7. **小结与演进**：当前实现点与后续可扩展点

特别是第 14 章（DMTet 可编辑优化）建议按：

- 表示选择（tet+sdf+deform 的理由）
- 编辑→约束建模（loss 项）
- 局部 active set 与两阶段求解
- IPC 与可复现（edits.jsonl / meta.json）
- 指标（交互延迟/网格质量/一致性）

