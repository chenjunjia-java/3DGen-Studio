# Story: 实现预览图卡片组件

## Story ID
history-1-3-preview-card

## Epic
history-epic-1: 历史资源面板 UI 框架

## User Story

**作为** 3DGen Studio 用户，
**我想要** 每个预览图显示相关信息，
**以便** 我可以识别不同的历史记录。

## Acceptance Criteria

- **Given** 网格布局已实现
- **When** 渲染预览图卡片
- **Then** 卡片包含缩略图（从保存的渲染图片加载）
- **And** 卡片显示输入图片名称
- **And** 卡片显示生成日期时间（格式：YYYY-MM-DD HH:mm）
- **And** 卡片悬停时有视觉反馈效果

## Technical Context

### 相关文件
- `application/Scripts/designer/views/widgets/preview_card.py` - 预览卡片组件

### 实现要点
1. PreviewCard 继承 QWidget
2. 包含缩略图、名称、日期标签
3. 悬停时显示删除按钮
4. 点击时发出信号
5. 支持选中状态

## Dependencies
- history-1-2-grid-layout (已完成)

## Status
done
