# 数据流、关键 API 与扩展点

## 典型时序

1. **下载**：View 点击下载 → Controller 启动 DownloaderWorker（QThread）→ Worker signals progress → Controller 更新 VM、节流写 state.json → View 显示进度/暂停/完成。
2. **3D 重建**：View 点击生成 → Controller 启动 DS3D 子进程（QProcess）→ Worker stdout JSONL（stage/progress/artifact/log/error）→ Controller 解析并更新 VM → View 显示进度/日志/结果。

## Model Hub 契约

- View 只消费 ViewModel；不直接依赖 Model/Storage/Services。
- ViewModel：ModelListItemVM、ModelDetailsVM、DownloadStateVM（见 view_models.py）。
- 下载状态机：not_started → downloading ⇄ paused → completed/failed；启动时 downloading 归一化为 paused。

## DS3D 对外 API

- **文件**：`application/Scripts/algorithm/DS3D/run.py`
- **类**：`DS3DAlgorithm`
- **方法**：build_cfg、run_from_cfg/run、validate_local_only_dependencies、ensure_prompt。
- **入口**：无 CLI；由 worker_main.py 或其它 orchestrator 调用，控制 cwd/env/model_root。

## 预处理与路径

- 预处理：`ds3d_api/preprocess/`，输出统一结构（如 PreprocessResult），可单独运行并缓存。
- 路径：paths.py 的 getDependencyPath、checkDependency；约定子目录如 stable-diffusion-v1-5/、stable-zero123/、blip-image-captioning-large/。

## 事件流协议（JSONL）

- Worker→UI：stdout JSONL，类型 stage、progress、artifact、log、error 等。
- Refine 可编辑：UI→Worker 可发送 type="edit" 的 JSONL（update_prompt、update_scales、update_schedule、set_roi、snapshot、rollback 等），详见 docs/GraduationDesign_SoftwareDesign.md 第 15 章。
- DMTet 可编辑（设计）：可选用文件式 edits.jsonl（sculpt/pin/smooth），worker 轮询。

## 扩展点

- **新算法**：新增 facade + worker_main，由 Controller 通过 QProcess 启动，统一 JSONL 协议。
- **新下载类型**：catalog 扩展 downloadType，services 增加对应 Worker。
- **新 UI 模块**：保持 View 不依赖 Model/Storage，通过 Controller 的 VM signals 对接。
