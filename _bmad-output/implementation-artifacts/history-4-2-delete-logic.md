# Story: 实现单条历史记录删除逻辑

## Story ID
history-4-2-delete-logic

## Epic
history-epic-4: 历史记录删除管理

## User Story

**作为** 系统开发者，
**我想要** 删除历史记录时直接删除整个文件夹，
**以便** 简单高效地清理所有关联数据。

## Acceptance Criteria

- **Given** 用户确认删除某条历史记录
- **When** 执行删除操作
- **Then** 删除对应的整个文件夹（包含预览图、参数等所有内容）
- **And** 使用 `shutil.rmtree()` 删除文件夹
- **And** 更新 `history_index.json` 索引
- **And** 从 UI 列表中移除该预览图卡片
- **And** 显示删除成功提示

## Technical Context

### 相关文件
- `application/Scripts/designer/services/history_storage.py` - 存储服务
- `application/Scripts/designer/controllers/design_controller.py` - 设计控制器

### 实现要点
1. 调用 HistoryStorageService.delete_history_folder()
2. 更新索引文件
3. 刷新 UI 显示

## Dependencies
- history-4-1-delete-ui (已完成)

## Status
done
