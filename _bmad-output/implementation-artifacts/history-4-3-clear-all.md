# Story: 实现清空全部历史记录功能

## Story ID
history-4-3-clear-all

## Epic
history-epic-4: 历史记录删除管理

## User Story

**作为** 3DGen Studio 用户，
**我想要** 一键清空所有历史记录，
**以便** 快速清理所有历史数据。

## Acceptance Criteria

- **Given** 历史资源面板顶部显示「清空全部」按钮
- **When** 用户点击「清空全部」
- **Then** 弹出二次确认对话框
- **And** 确认对话框显示：「确定要清空所有历史记录吗？此操作不可恢复。」
- **And** 确认后遍历并删除 `{trainingSaveDir}` 下所有历史记录文件夹
- **And** 删除 `history_index.json` 索引文件
- **And** UI 刷新显示空状态

## Technical Context

### 相关文件
- `application/Scripts/designer/views/panels/history_panel.py` - 历史资源面板
- `application/Scripts/designer/services/history_storage.py` - 存储服务

### 实现要点
1. 清空全部按钮触发确认对话框
2. 调用 HistoryStorageService.clear_all_history()
3. 更新 UI 显示空状态

## Dependencies
- history-4-2-delete-logic (已完成)

## Status
done
