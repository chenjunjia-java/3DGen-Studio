# 技术栈与选型

## UI：PyQt6 + QSS

- PyQt6：桌面 UI，signal/slot 适合事件驱动与跨线程通信。
- QSS：`application/RawAssets/QssStyle/demo.qss`、`model_hub.qss`、`designer.qss`，在 `model_hub/main.py` 中 `app.setStyleSheet(...)` 加载。

## 并发与后台

- **QThread**：I/O 密集（下载、文件）；通过 signals 回传进度。
- **QProcess**：深度学习训练/推理；崩溃隔离、可取消、stdout JSONL 事件流。

## 模型与下载

- **huggingface_hub**：`hf_hub_download(..., resume_download=True)` 断点续传；与 HF_HOME/HF_HUB_CACHE 等环境变量配合。
- 环境变量由 `shared/app_config.py` 的 `applyHuggingFaceEnv` 统一设置。

## 配置与路径

- **AppConfig**：`application/Scripts/shared/app_config.py`，统一 modelsDir、huggingfaceCacheDir。
- **路径**：统一 `pathlib.Path`；用户数据默认 `%LOCALAPPDATA%/3DGenStudio`。

## DS3D 算法侧

- Lightning 2.0.0、OmegaConf 2.3.0、diffusers<0.20、transformers 4.30.1、rembg 2.0.43 等（见 `application/Scripts/algorithm/DS3D/requirements.txt`）。
- threestudio 内部：YAML + CLI overrides；本地依赖走本地目录，运行阶段建议 `local_files_only`。

## 工程规范

- 类型注解 + dataclass；模块化分层，禁止跨层 import；副作用集中到单一入口（worker/config store）；长任务必须在后台（QThread/QProcess）。
