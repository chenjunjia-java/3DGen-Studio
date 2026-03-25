# Story: 实现加载状态反馈

## Story ID
history-3-3-load-feedback

## Epic
history-epic-3: 历史记录加载与面板联动

## User Story

**作为** 3DGen Studio 用户，
**我想要** 在加载历史记录时看到进度反馈，
**以便** 我知道系统正在处理我的请求。

## Acceptance Criteria

- **Given** 用户点击历史记录预览图
- **When** 加载过程进行中
- **Then** 显示加载状态指示器
- **And** 预览图卡片显示加载中状态
- **And** 加载完成后恢复正常显示

## Technical Context

### 相关文件
- `application/Scripts/designer/views/widgets/preview_card.py` - 预览卡片

### 实现要点
1. 卡片支持 loading 状态
2. 显示旋转加载动画或进度条
3. 异步加载避免阻塞 UI

## Dependencies
- history-3-1-load-params (已完成)

## Status
done
