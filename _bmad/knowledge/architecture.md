# 总体架构（分层 + 事件驱动）

## 项目定位

3DDesigner（3DGen Studio）是基于**单视图扩散模型三维重建**的桌面预览软件，两条主线：

1. **Model Hub**：模型管理、HuggingFace/本地下载、状态持久化与 UI。
2. **DS3D 算法服务化**：单视图 3D 重建以子进程方式被 UI 调度，支持 JSONL 进度事件与 Refine/DMTet 可编辑扩展。

## 架构风格

**分层 + 事件驱动（Signals/Slots）**，MVP/MVC 混合、边界清晰：

- **View**：仅渲染与交互，**不** import Model/Storage/Services，只消费 ViewModel（VM）。
- **Controller**：业务编排，只发 signals、不持有 View；读写 Model/Storage，驱动 Services；将 Model 转为 VM 供 View。
- **Model**：纯数据（catalog、下载状态等）。
- **Storage**：持久化（state.json、配置等）。
- **Services**：后台执行（QThread 下载、QProcess 运行 DS3D）。

## 数据流

```
User → View（用户意图）→ Controller
Controller → Model / Storage / Services
Services（QThread/QProcess）→ signals/progress → Controller
Controller → VM signals → View（更新 UI）
```

**关键约束**：Controller 不引用 View；View 不引用 Model/Storage/Services；仅 Controller 了解真实业务对象。

## 线程与进程

- **UI 主线程**：仅渲染与事件分发；所有重任务必须离开主线程。
- **下载**：QThread（如 HuggingFaceDownloaderWorker），支持暂停/继续/取消，signals 回传进度。
- **算法**：QProcess 运行 DS3D worker，崩溃隔离、可 terminate/kill，stdout 输出 JSONL 供 UI 解析。

## 与 BMAD 的衔接

- 本知识库由各模块 config 的 `project_knowledge` 引用，bmad-help 等会在此读取架构与模块边界，给出与项目一致的建议。
