# Story: 实现预览图网格布局

## Story ID
history-1-2-grid-layout

## Epic
history-epic-1: 历史资源面板 UI 框架

## User Story

**作为** 3DGen Studio 用户，
**我想要** 历史记录以网格形式展示，
**以便** 我可以快速浏览多个历史预览图。

## Acceptance Criteria

- **Given** 历史资源面板已创建
- **When** 存在历史记录数据
- **Then** 预览图以网格形式排列显示
- **And** 每行显示 3-4 个预览图（根据面板宽度自适应）
- **And** 预览图之间有适当间距
- **And** 支持垂直滚动浏览

## Technical Context

### 相关文件
- `application/Scripts/designer/views/panels/history_panel.py` - 历史资源面板（修改）
- `application/Scripts/designer/views/widgets/preview_card.py` - 预览卡片组件（新建）

### 实现要点
1. 使用 QGridLayout 或 QFlowLayout 实现网格布局
2. 根据面板宽度动态计算每行显示数量
3. 卡片之间设置适当间距（8px）
4. 支持响应式布局（面板宽度变化时重新排列）

## Dependencies
- history-1-1-panel-base-structure (已完成)

## Status
ready-for-dev
