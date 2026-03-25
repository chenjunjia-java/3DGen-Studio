# Story: 在 Model Hub 右上角添加设置按钮

## Story ID
settings-1-1-add-settings-button

## Epic
settings-epic-1: 设置入口与对话框 UI

## User Story

**作为** 3DGen Studio 用户，
**我想要** 在 Model Hub 窗口右上角看到一个设置按钮（齿轮图标），
**以便** 我可以快速访问软件的设置功能。

## Acceptance Criteria

- **Given** 用户打开 Model Hub 窗口
- **When** 界面加载完成
- **Then** 右上角显示一个齿轮图标按钮
- **And** 按钮使用 `application/RawAssets/Sprites/Icons/Icon_setting.png` 作为图标
- **And** 按钮尺寸为 24x24 或 32x32 像素
- **And** 按钮与现有 UI 风格一致（使用 QSS 样式）

## Technical Context

### 相关文件
- `application/Scripts/model_hub/views/model_hub_window.py` - Model Hub 主窗口
- `application/RawAssets/Sprites/Icons/Icon_setting.png` - 设置图标
- `application/RawAssets/QssStyle/model_hub.qss` - QSS 样式文件

### 实现要点
1. 在 ModelHubWindow 的标题栏或右上角区域添加 QPushButton/QToolButton
2. 设置按钮图标为 Icon_setting.png
3. 设置合适的尺寸 (24x24 或 32x32)
4. 应用与现有 UI 一致的 QSS 样式

## Dependencies
- 无前置依赖

## Status
ready-for-dev
