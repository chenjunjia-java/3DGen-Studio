# Story: 实现训练参数与恢复数据自动保存

## Story ID
history-2-3-auto-save-params

## Epic
history-epic-2: 预览图自动保存与存储管理

## User Story

**作为** 3DGen Studio 用户，
**我想要** 所有恢复所需的数据自动保存到同一文件夹，
**以便** 后续可以完整地重新加载进行导出。

## Acceptance Criteria

- **Given** 模型优化流程完成
- **When** 保存历史记录
- **Then** 所有恢复所需内容保存到同一文件夹内
- **And** `metadata.json` 包含：输入图片名称、生成时间、训练配置参数
- **And** 输入图片缩略图保存到文件夹
- **And** 文件夹自包含，不依赖外部文件即可恢复

## Technical Context

### 相关文件
- `application/Scripts/designer/controllers/design_controller.py` - 设计控制器
- `application/Scripts/designer/services/history_storage.py` - 存储服务

### metadata.json 结构
```json
{
  "input_image_name": "cat_photo",
  "created_at": "2026-03-21 14:30",
  "config": {
    "guidance_2d_scale": 1.0,
    "guidance_3d_scale": 1.0,
    "resolution": [512, 512]
  }
}
```

## Dependencies
- history-2-2-auto-save-preview (已完成)

## Status
ready-for-dev
