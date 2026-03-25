# 目录结构与模块职责速查

## 项目根

```
application/
  RawAssets/QssStyle/       # demo.qss, model_hub.qss, designer.qss
  RawAssets/Sprites/Loader/
  RawAssets/config/        # model_catalog.json, app_config.json
  Scripts/
    model_hub/              # Model Hub UI 模块
    shared/                 # app_config.py
    algorithm/DS3D/         # DS3D 算法服务化
docs/                       # 权威设计文档
_bmad/knowledge/            # 本知识库（供 BMAD 与 AI 引用）
_bmad-output/               # BMAD 输出（project-context、planning 等）
```

## Model Hub（application/Scripts/model_hub/）

| 子目录/文件 | 职责 |
|-------------|------|
| controllers/ | 业务编排：响应 View 意图，驱动 Model/Storage/Services，发出 VM signals |
| models/ | 数据模型：catalog 条目、下载状态等 |
| storage/ | 持久化：state.json、AppPaths 等 |
| services/ | 后台 Worker：Mock 下载、HuggingFace 下载、DS3D job runner（QThread/QProcess） |
| views/ | PyQt 界面：主窗口、列表、详情、下载区、轮播等 |
| view_models.py | ViewModel 契约：ModelListItemVM、ModelDetailsVM、DownloadStateVM |
| main.py | 入口：QApplication、QSS、Controller + Window、startup/shutdown |

## 共享（application/Scripts/shared/）

- `app_config.py`：统一 AppConfig（modelsDir、huggingfaceCacheDir、HF 环境变量）。

## DS3D（application/Scripts/algorithm/DS3D/）

| 路径 | 职责 |
|------|------|
| run.py | DS3DAlgorithm 外观类：build_cfg、run_from_cfg、run、validate_local_only_dependencies；无 CLI |
| worker_main.py | 子进程入口，供 QProcess 启动 |
| ds3d_api/ | runner、events、preprocess、paths、callbacks（如 JSONL 进度） |
| ds3d_api/paths.py | 本地依赖路径与完整性校验 |
| ds3d_api/preprocess/ | 预处理流水线：背景移除、深度、法线、BLIP prompt，输出 PreprocessResult |
| threestudio/ | 算法核心：systems（如 dynamic123）、models（geometry、guidance、exporters 等） |

## 配置与资源

- 模型目录：`application/RawAssets/config/model_catalog.json`。
- 应用配置：开发用 `RawAssets/config/app_config.json`；用户级 `%LOCALAPPDATA%/3DGenStudio/app_config.json`。
- 下载状态：`%LOCALAPPDATA%/3DGenStudio/state.json`，Controller 节流写入；启动时 downloading→paused 归一化。
