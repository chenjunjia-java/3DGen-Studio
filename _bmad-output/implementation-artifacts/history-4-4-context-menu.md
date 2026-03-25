# Story: 实现右键菜单删除选项

## Story ID
history-4-4-context-menu

## Epic
history-epic-4: 历史记录删除管理

## User Story

**作为** 3DGen Studio 用户，
**我想要** 通过右键菜单删除历史记录，
**以便** 有多种方式执行删除操作。

## Acceptance Criteria

- **Given** 历史资源面板显示历史记录
- **When** 用户右键点击预览图卡片
- **Then** 显示上下文菜单
- **And** 菜单包含「删除」选项
- **And** 点击「删除」触发与 Story 4.1 相同的删除流程

## Technical Context

### 相关文件
- `application/Scripts/designer/views/widgets/preview_card.py` - 预览卡片

### 实现要点
1. 重写 contextMenuEvent
2. 创建 QMenu 添加删除选项
3. 复用删除逻辑

## Dependencies
- history-4-1-delete-ui (已完成)

## Status
optional
