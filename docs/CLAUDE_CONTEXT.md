# 3DDesigner 项目上下文

## 项目概述

**3DDesigner (3DGen Studio)** 是一个基于 PyQt6 的桌面端 3D 生成/重建工具，用于单视图三维重建。

### 核心功能
1. **Model Hub（模型加载器）** - 已完成
   - 模型目录浏览与详情展示
   - HuggingFace 模型下载（支持断点续传）
   - 下载状态持久化
   - 顶部轮播图展示

2. **3D Preview（3D 预览界面）** - 开发中
   - 中间窗口显示 NeRF/DMTet 渲染结果
   - 实时渲染进度展示
   - 参数控制面板（prompt、guidance scale 等）
   - 可编辑重建（Refine 阶段在线调参）

### 技术栈
- **UI 框架**: PyQt6 + QSS 样式
- **并发模型**: QThread (下载/IO) + QProcess (算法子进程)
- **算法核心**: DS3D (NeRF → DMTet 两阶段重建)
- **依赖管理**: HuggingFace Hub (本地缓存 + local_files_only)
- **进程通信**: JSONL 事件流 (stdout/stdin 或文件式日志)

---

## 架构原则

### 1. 分层架构 (MVC/MVP 混合)

```
View (PyQt Widgets)
  ↓ user intent
Controller (QObject)
  ↓ 读写
Model + Storage + Services
```

**关键约束**:
- View **只消费 ViewModel**，不 import Model/Storage/Services
- Controller **不引用 View**，只通过 signals 通信
- 所有业务逻辑在 Controller，View 只负责渲染

### 2. 并发与线程模型

| 任务类型 | 实现方式 | 用途 |
|---------|---------|------|
| UI 渲染 | Qt 主线程 | 事件分发、界面更新 |
| I/O 密集 | QThread | 文件下载、状态存储 |
| 算法运行 | QProcess | DS3D 训练/推理（崩溃隔离） |

**原则**: UI 主线程只做渲染，所有重任务必须离开主线程。

### 3. 事件驱动通信

- **UI ↔ Controller**: Qt signals/slots
- **Controller ↔ Worker**: signals (progress/finished/error)
- **UI ↔ DS3D subprocess**: JSONL 事件流

---

## 目录结构

```
3DDesigner/
├── application/
│   ├── RawAssets/
│   │   ├── QssStyle/              # demo.qss, model_hub.qss
│   │   ├── Sprites/Loader/        # 轮播图资源
│   │   └── config/
│   │       ├── model_catalog.json # 模型目录配置
│   │       └── app_config.json    # 应用配置
│   └── Scripts/
│       ├── model_hub/             # 第一界面（模型下载器）
│       │   ├── controllers/       # 业务逻辑编排
│       │   ├── models/            # 数据结构（纯数据）
│       │   ├── storage/           # 持久化（state.json）
│       │   ├── services/          # 后台任务（QThread workers）
│       │   ├── views/             # UI 组件（PyQt widgets）
│       │   ├── view_models.py     # ViewModel 契约
│       │   └── main.py            # 入口
│       ├── shared/
│       │   └── app_config.py      # 统一配置管理
│       └── algorithm/
│           └── DS3D/              # DS3D 算法
│               ├── ds3d_api/      # 服务化接口
│               │   ├── runner.py
│               │   ├── events.py
│               │   ├── paths.py
│               │   └── preprocess/
│               ├── threestudio/   # 算法核心
│               │   ├── models/
│               │   │   ├── geometry/  # NeRF, DMTet
│               │   │   ├── renderers/ # 渲染器
│               │   │   └── materials/
│               │   └── systems/
│               │       └── dynamic123.py  # Refine 可编辑系统
│               ├── worker_main.py # 子进程入口
│               └── run.py         # DS3DAlgorithm 外观类
├── docs/
│   ├── GraduationDesign_SoftwareDesign.md  # 详细设计文档
│   ├── CLAUDE_CONTEXT.md                   # 本文档
│   ├── CODING_GUIDELINES.md                # 编码规范
│   └── CONSTRAINTS.md                      # 关键约束
└── .cursor/
    └── rules/                     # Cursor 规则（可选）
```

---

## 关键模块说明

### Model Hub (第一界面)

**职责**: 模型目录浏览、下载管理、状态持久化

**核心类**:
- `ModelHubWindow` (View): 主窗口 UI
- `ModelHubController` (Controller): 业务编排
- `ModelCatalog` (Model): 模型目录数据
- `StateStore` (Storage): 下载状态持久化
- `HuggingFaceDownloaderWorker` (Service): HF 下载任务

**数据流**:
```
User → View → Controller → Worker (QThread)
                  ↓ signals
            ViewModel → View (update UI)
```

### DS3D Algorithm (算法核心)

**职责**: 单视图 3D 重建（NeRF coarse → DMTet refine）

**运行模式**: QProcess 子进程（崩溃隔离 + 可取消）

**核心接口**:
- `DS3DAlgorithm.run(...)`: 外观类统一入口
- `worker_main.py`: 子进程入口（输出 JSONL 事件）
- `ds3d_api/runner.py`: 任务调度器

**依赖管理**:
- 本地路径: `<model_root>/stable-diffusion-v1-5/`, `stable-zero123/`, `blip-image-captioning-large/`
- 完整性校验: `ds3d_api/paths.py::checkDependency(...)`

### 3D Preview (第二界面 - 开发中)

**职责**: 渲染结果展示、参数控制、可编辑重建

**核心组件**:
- 中间窗口: 显示渲染图片（QLabel + QPixmap）
- 左侧面板: 参数控制（prompt、guidance scale、动态调度策略）
- 右侧面板: 进度条、日志输出、阶段状态

**渲染流程**:
```
User 输入参数 → Controller 启动 DS3D worker (QProcess)
                     ↓ stdout JSONL
              解析事件 (stage/progress/artifact)
                     ↓
              更新 UI (进度条/图片/日志)
```

---

## ViewModel 契约

**设计原则**: View 只展示字符串/数值，不依赖业务数据结构。

### 核心 ViewModel

**ModelListItemVM** (左侧列表项):
```python
@dataclass
class ModelListItemVM:
    id: str          # 模型 ID
    title: str       # 显示名称
    tag: str         # 标签（版本/算法系列）
```

**ModelDetailsVM** (右侧详情):
```python
@dataclass
class ModelDetailsVM:
    id: str
    title: str
    tag: str
    description: str
    fileSizeText: str        # "4.50 GB"
    vramText: str            # "8 GB"
    estTimeText: str         # "~10 min"
    downloadButtonText: str  # "Download" / "Resume" / "Completed"
    downloadEnabled: bool
```

**DownloadStateVM** (下载状态):
```python
@dataclass
class DownloadStateVM:
    status: str              # not_started/downloading/paused/completed/failed
    progressKind: str        # bytes/files
    done: int
    total: int
    speedText: str           # "2.5 MB/s"
    detailText: str          # "1.2 GB / 4.5 GB"
    errorText: str
```

---

## JSONL 事件协议

**设计目标**: 一行一个 JSON，方便增量解析与实时刷新。

### 事件类型

**stage** (阶段切换):
```json
{"type":"stage","jobId":"xxx","name":"preprocess"}
{"type":"stage","jobId":"xxx","name":"coarse"}
{"type":"stage","jobId":"xxx","name":"refine"}
```

**progress** (进度更新):
```json
{"type":"progress","jobId":"xxx","stage":"train","current":120,"total":2000,"message":"Training NeRF..."}
```

**artifact** (产物输出):
```json
{"type":"artifact","jobId":"xxx","kind":"trial_dir","path":"D:/Results/xxx"}
{"type":"artifact","jobId":"xxx","kind":"render_image","path":"D:/Results/xxx/render_001.png"}
```

**log** (日志):
```json
{"type":"log","jobId":"xxx","level":"info","message":"Preprocessing completed"}
```

**error** (错误):
```json
{"type":"error","jobId":"xxx","message":"CUDA out of memory","details":"..."}
```

**edit** (可编辑事件 - Refine 阶段):
```json
{"type":"edit","scope":"refine","op":"update_prompt","prompt":"a ceramic teapot","negative_prompt":"blur"}
{"type":"edit","scope":"refine","op":"update_scales","guidance_2d_scale":[1.5,6.0],"use_dynamic_scale":true}
```

---

## 配置管理

### app_config.json

**位置**:
- 开发: `application/RawAssets/config/app_config.json`
- 生产: `%LOCALAPPDATA%/3DGenStudio/app_config.json`

**关键字段**:
```json
{
  "modelsDir": "D:/3DGenStudio/models",
  "huggingfaceCacheDir": "D:/3DGenStudio/hf_cache",
  "outputDir": "D:/3DGenStudio/outputs"
}
```

**用途**:
- 统一 HF 环境变量 (`HF_HOME`, `HF_HUB_CACHE`)
- 算法依赖路径定位
- 输出目录管理

### model_catalog.json

**位置**: `application/RawAssets/config/model_catalog.json`

**用途**: 驱动 Model Hub 左侧列表与下载配置

**典型条目**:
```json
{
  "id": "ds3d_sd15",
  "displayName": "Stable Diffusion 1.5",
  "tag": "v1.5",
  "description": "...",
  "downloadType": "huggingface",
  "hfRepoId": "runwayml/stable-diffusion-v1-5",
  "hfRevision": "main",
  "hfLocalSubdir": "stable-diffusion-v1-5"
}
```

---

## 状态持久化

### state.json

**位置**: `%LOCALAPPDATA%/3DGenStudio/state.json`

**用途**: 下载状态持久化（断点续传）

**策略**:
- 节流保存: 每 ~0.8s 写一次（避免频繁 IO）
- 启动归一化: `downloading` → `paused`（避免误判）
- 原子替换: 写临时文件 → rename（防止损坏）

---

## 开发环境

### Python 环境
- Python 3.10+
- PyQt6
- PyTorch (CUDA 支持)
- huggingface_hub

### 启动方式

**Model Hub**:
```bash
cd application/Scripts/model_hub
python main.py
```

**DS3D Worker (调试)**:
```bash
cd application/Scripts/algorithm/DS3D
python worker_main.py --config <config.yaml>
```

### 调试技巧

**查看 JSONL 输出**:
```bash
# 子进程 stdout 会输出 JSONL 事件
tail -f <output_dir>/worker.log
```

**检查依赖完整性**:
```python
from ds3d_api.paths import checkDependency
result = checkDependency(model_root, "sd15")
print(result.missingFiles)
```

---

## 常见问题

### Q: View 可以直接读取配置文件吗？
**A**: 不可以。View 只消费 ViewModel，所有配置读取由 Controller 完成。

### Q: 如何添加新的下载类型？
**A**:
1. 在 `model_catalog.json` 添加配置
2. 实现新的 `DownloaderWorker`（继承基类）
3. 在 `ModelHubController` 中注册

### Q: DS3D 子进程崩溃怎么办？
**A**:
- QProcess 提供崩溃隔离，UI 不会崩溃
- 通过 `error` 事件通知 UI
- 用户可重试或查看日志

### Q: 如何实现可编辑重建？
**A**:
- UI 发送 `edit` 事件（JSONL）到 worker
- Worker 在训练循环中轮询/解析事件
- 更新参数后继续优化（不重启）

---

## 后续开发重点

### 第二界面（3D Preview）
- [ ] 渲染结果展示窗口
- [ ] 参数控制面板（prompt、guidance scale）
- [ ] 实时进度与日志展示
- [ ] 可编辑重建交互（Refine 阶段）

### 可编辑重建（Refine 阶段）
- [ ] 动态 guidance scale（CLIP 滑窗 + 对数映射）
- [ ] 视角自适应 guidance（azimuth sin 缩放）
- [ ] ROI 约束（区域细化）
- [ ] 快照与回滚（checkpoint 管理）

### DMTet 可编辑优化（后续）
- [ ] Sculpt 雕刻（推/拉）
- [ ] Pin/Lock 局部锁定
- [ ] Smooth 平滑刷
- [ ] 增量重优化（active set）

---

## 参考文档

- [GraduationDesign_SoftwareDesign.md](GraduationDesign_SoftwareDesign.md) - 详细设计文档
- [CODING_GUIDELINES.md](CODING_GUIDELINES.md) - 编码规范
- [CONSTRAINTS.md](CONSTRAINTS.md) - 关键约束
