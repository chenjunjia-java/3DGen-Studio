# Story: 实现点击加载训练参数

## Story ID
history-3-1-load-params

## Epic
history-epic-3: 历史记录加载与面板联动

## User Story

**作为** 3DGen Studio 用户，
**我想要** 点击历史预览图后加载对应的训练参数，
**以便** 我可以基于之前的生成结果继续操作。

## Acceptance Criteria

- **Given** 历史资源面板显示历史记录
- **When** 用户点击某个预览图卡片
- **Then** 系统读取该记录的 `metadata.json`
- **And** 训练参数加载到当前会话
- **And** 预览图显示选中状态

## Technical Context

### 相关文件
- `application/Scripts/designer/views/panels/history_panel.py` - 历史资源面板
- `application/Scripts/designer/controllers/design_controller.py` - 设计控制器

### 实现要点
1. 点击卡片时读取 metadata.json
2. 应用参数到当前会话状态
3. 更新卡片选中状态

## Dependencies
- history-epic-2 (已完成)

## Status
ready-for-dev
