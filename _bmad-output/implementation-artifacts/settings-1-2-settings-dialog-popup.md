# Story: 点击设置按钮弹出设置对话框

## Story ID
settings-1-2-settings-dialog-popup

## Epic
settings-epic-1: 设置入口与对话框 UI

## User Story

**作为** 3DGen Studio 用户，
**我想要** 点击设置按钮后弹出一个设置对话框，
**以便** 我可以在专门的界面中查看和修改配置。

## Acceptance Criteria

- **Given** Model Hub 窗口已加载，设置按钮可见
- **When** 用户点击设置按钮
- **Then** 弹出一个模态对话框
- **And** 对话框标题为「设置」
- **And** 对话框与现有 UI 风格一致
- **And** 对话框居中显示在主窗口上
- **And** 对话框包含占位内容区域（用于后续路径配置）

## Technical Context

### 相关文件
- `application/Scripts/model_hub/views/dialogs/settings_dialog.py` - 设置对话框
- `application/RawAssets/QssStyle/model_hub.qss` - QSS 样式文件

### 实现要点
1. SettingsDialog 继承 QDialog
2. 设置 windowTitle 为「设置」
3. 设置 modal 为 True
4. 居中显示在父窗口上
5. 包含保存和取消按钮

## Dependencies
- settings-1-1-add-settings-button (已完成)

## Status
ready-for-dev
