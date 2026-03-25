# Story: 实现预览图自动保存

## Story ID
history-2-2-auto-save-preview

## Epic
history-epic-2: 预览图自动保存与存储管理

## User Story

**作为** 3DGen Studio 用户，
**我想要** 模型优化完成后自动保存渲染预览图，
**以便** 历史记录可以自动生成。

## Acceptance Criteria

- **Given** 模型优化流程完成
- **When** 最终渲染图片生成
- **Then** 渲染图片自动保存到对应目录（`preview.png`）
- **And** 保存为合理尺寸的缩略图（如 256x256）
- **And** 保存过程不阻塞 UI

## Technical Context

### 相关文件
- `application/Scripts/designer/controllers/design_controller.py` - 设计控制器（修改）
- `application/Scripts/designer/services/history_storage.py` - 存储服务

### 实现要点
1. 在 DesignController 中监听生成完成事件
2. 获取当前预览帧的 QImage
3. 缩放并保存为 PNG
4. 使用 HistoryStorageService 保存

## Dependencies
- history-2-1-storage-structure (已完成)

## Status
ready-for-dev
