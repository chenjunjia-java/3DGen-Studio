# Story: 实现单条历史记录删除 UI

## Story ID
history-4-1-delete-ui

## Epic
history-epic-4: 历史记录删除管理

## User Story

**作为** 3DGen Studio 用户，
**我想要** 删除不需要的历史记录，
**以便** 清理不需要的模型数据。

## Acceptance Criteria

- **Given** 历史资源面板显示历史记录
- **When** 用户悬停在预览图卡片上
- **Then** 显示删除按钮（或操作图标）
- **And** 点击删除按钮弹出确认对话框
- **And** 确认对话框显示：「确定要删除此历史记录吗？相关模型参数将被永久删除。」

## Technical Context

### 相关文件
- `application/Scripts/designer/views/widgets/preview_card.py` - 预览卡片
- `application/Scripts/designer/views/panels/history_panel.py` - 历史资源面板

### 实现要点
1. 卡片悬停时显示删除按钮
2. 点击删除触发确认对话框
3. 确认后发出删除信号

## Dependencies
- history-1-3-preview-card (已完成)

## Status
done
