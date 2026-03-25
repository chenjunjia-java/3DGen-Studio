# Story: 实现空状态显示

## Story ID
history-1-4-empty-state

## Epic
history-epic-1: 历史资源面板 UI 框架

## User Story

**作为** 3DGen Studio 用户，
**我想要** 在没有历史记录时看到友好提示，
**以便** 我了解这个面板的用途。

## Acceptance Criteria

- **Given** 历史资源面板已创建
- **When** 没有任何历史记录
- **Then** 显示空状态占位提示
- **And** 提示文字：「暂无历史记录，生成模型后将自动保存在这里」
- **And** 可选显示空状态图标

## Technical Context

### 相关文件
- `application/Scripts/designer/views/panels/history_panel.py` - 历史资源面板

### 实现要点
1. 空状态组件在 HistoryPanel 中实现
2. 无历史记录时显示
3. 有历史记录时隐藏

## Dependencies
- history-1-1-panel-base-structure (已完成)

## Status
done
