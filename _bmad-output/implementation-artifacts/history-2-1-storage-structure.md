# Story: 设计并实现存储目录结构

## Story ID
history-2-1-storage-structure

## Epic
history-epic-2: 预览图自动保存与存储管理

## User Story

**作为** 系统开发者，
**我想要** 定义清晰的存储目录结构，
**以便** 历史记录数据可以有序存储和检索。

## Acceptance Criteria

- **Given** settings-epic 已实现 `trainingSaveDir` 配置
- **When** 设计存储结构
- **Then** 目录结构为：`{trainingSaveDir}/{input_image_name}_{YYYYMMDD_HHmmss}/`
- **And** 每个生成任务创建独立的文件夹，文件夹名 = 输入图片名 + 时间戳
- **And** 文件夹内自包含所有恢复所需内容（预览图、训练参数、checkpoint 等）

## Technical Context

### 相关文件
- `application/Scripts/designer/services/history_storage.py` - 历史存储服务（新建）

### 存储结构设计
```
{trainingSaveDir}/
├── history_index.json           # 历史记录索引
├── cat_photo_20260321_143052/   # 历史记录文件夹
│   ├── preview.png              # 预览图
│   ├── input_thumbnail.png      # 输入图片缩略图
│   └── metadata.json            # 训练参数 + 元数据
├── dog_image_20260321_150230/
│   ├── preview.png
│   ├── input_thumbnail.png
│   └── metadata.json
```

### 实现要点
1. 创建 HistoryStorageService 类
2. 实现目录创建和命名规则
3. 提供路径生成方法
4. 集成 AppConfigStore 获取 trainingSaveDir

## Dependencies
- settings-epic (已完成)

## Status
ready-for-dev
