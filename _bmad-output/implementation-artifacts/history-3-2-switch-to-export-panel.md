# Story: 实现左侧面板切换为导出面板

## Story ID
history-3-2-switch-to-export-panel

## Epic
history-epic-3: 历史记录加载与面板联动

## User Story

**作为** 3DGen Studio 用户，
**我想要** 点击历史记录后左侧面板自动切换为导出面板，
**以便** 我可以直接重新导出模型。

## Acceptance Criteria

- **Given** 用户点击了历史记录预览图
- **When** 训练参数加载完成
- **Then** 左侧面板切换为导出面板（Export Panel）
- **And** 导出面板显示加载的训练参数
- **And** 用户可以直接开始导出操作

## Technical Context

### 相关文件
- `application/Scripts/designer/views/design_window.py` - 设计窗口
- `application/Scripts/designer/views/panels/export_panel.py` - 导出面板

### 实现要点
1. 切换 QStackedWidget 到导出面板
2. 加载历史参数到导出配置
3. 注意：依赖 mesh-export-optimization-epic 的完成

## Dependencies
- mesh-export-epic-4 (已完成)
- history-3-1-load-params (已完成)

## Status
ready-for-dev
