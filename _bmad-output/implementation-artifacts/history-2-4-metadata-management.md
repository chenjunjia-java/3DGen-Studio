# Story: 实现历史记录元数据管理

## Story ID
history-2-4-metadata-management

## Epic
history-epic-2: 预览图自动保存与存储管理

## User Story

**作为** 系统开发者，
**我想要** 维护一个历史记录索引文件，
**以便** 快速加载和显示历史记录列表。

## Acceptance Criteria

- **Given** 历史记录存储目录已确定
- **When** 新增或删除历史记录
- **Then** 更新索引文件 `history_index.json`（存储在 `trainingSaveDir` 根目录）
- **And** 索引包含每条记录的：路径、输入图片名、生成时间、预览图路径
- **And** 索引按生成时间倒序排列（最新在前）

## Technical Context

### 相关文件
- `application/Scripts/designer/services/history_storage.py` - 存储服务

### history_index.json 结构
```json
{
  "version": 1,
  "updated_at": "2026-03-21T14:30:00",
  "records": [
    {
      "path": "/path/to/cat_photo_20260321_143052",
      "input_image_name": "cat_photo",
      "created_at": "2026-03-21 14:30",
      "folder_name": "cat_photo_20260321_143052"
    }
  ]
}
```

## Dependencies
- history-2-1-storage-structure (已完成)

## Status
done
