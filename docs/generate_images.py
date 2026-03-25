#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成项目文档图片"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 确保输出目录存在
output_dir = 'd:/Users/ChinaJoy/Desktop/3DDesigner/docs/images'
os.makedirs(output_dir, exist_ok=True)

# 定义颜色
colors = {
    'view': '#4ECDC4',
    'controller': '#FFE66D',
    'model': '#95E1D3',
    'storage': '#F38181',
    'service': '#AA96DA',
    'arrow': '#2C3E50'
}

# 1. 项目架构图
print("Creating 01_architecture.png...")
fig, ax = plt.subplots(1, 1, figsize=(14, 10))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')
ax.set_title('3DDesigner 项目架构图', fontsize=18, fontweight='bold', pad=20)

# 绘制层级框
layers = [
    (0.5, 7.5, 13, 2, 'View 视图层 (PyQt6)', colors['view']),
    (0.5, 5, 13, 2, 'Controller 控制层', colors['controller']),
    (0.5, 2.5, 6, 2, 'Model 数据层', colors['model']),
    (7.5, 2.5, 6, 2, 'Storage 持久化层', colors['storage']),
]

for x, y, w, h, label, color in layers:
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                          facecolor=color, edgecolor='#2C3E50', linewidth=2, alpha=0.8)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - 0.3, label, ha='center', va='top', fontsize=12, fontweight='bold')

# View层组件
view_components = ['ModelHubWindow', 'DesignWindow', 'InputPanel', 'ExportPanel', 'PreviewWidget']
for i, comp in enumerate(view_components):
    ax.text(1.5 + i*2.4, 8.3, comp, ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

# Controller层组件
ctrl_components = ['ModelHubController', 'DesignController']
for i, comp in enumerate(ctrl_components):
    ax.text(3 + i*7, 5.7, comp, ha='center', va='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

# Model层组件
model_components = ['ModelCatalog', 'DownloadState']
for i, comp in enumerate(model_components):
    ax.text(1.8 + i*3, 3.2, comp, ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

# Storage层组件
storage_components = ['state.json', 'app_config.json']
for i, comp in enumerate(storage_components):
    ax.text(8.8 + i*3, 3.2, comp, ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

# Services层 (独立)
service_box = FancyBboxPatch((0.5, 0.3), 13, 1.8, boxstyle="round,pad=0.05",
                              facecolor=colors['service'], edgecolor='#2C3E50', linewidth=2, alpha=0.8)
ax.add_patch(service_box)
ax.text(7, 1.8, 'Services 服务层 (后台任务)', ha='center', va='top', fontsize=12, fontweight='bold')

service_components = ['HuggingFaceDownloader (QThread)', 'DS3DJobRunner (QProcess)', 'PreviewSocket']
for i, comp in enumerate(service_components):
    ax.text(2.5 + i*4.5, 0.9, comp, ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

# 绘制箭头表示数据流
arrow_style = dict(arrowstyle='->', color=colors['arrow'], lw=2)
ax.annotate('', xy=(7, 7.5), xytext=(7, 7), arrowprops=arrow_style)
ax.annotate('', xy=(3.5, 5), xytext=(3.5, 4.5), arrowprops=arrow_style)
ax.annotate('', xy=(10.5, 5), xytext=(10.5, 4.5), arrowprops=arrow_style)
ax.annotate('', xy=(7, 2.5), xytext=(7, 2.1), arrowprops=arrow_style)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '01_architecture.png'), dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print("Created: 01_architecture.png")

# 2. 数据流图
print("Creating 02_dataflow.png...")
fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 14)
ax.set_ylim(0, 8)
ax.axis('off')
ax.set_title('3DDesigner 数据流图', fontsize=18, fontweight='bold', pad=20)

# 流程节点
nodes = [
    (1, 4, 'User\n用户操作', '#E8F5E9'),
    (3.5, 6, 'View\n视图层', '#4ECDC4'),
    (6, 4, 'Controller\n控制层', '#FFE66D'),
    (8.5, 6, 'Model\n数据层', '#95E1D3'),
    (11, 4, 'Services\n服务层', '#AA96DA'),
    (13, 6, 'VM\n视图模型', '#F38181'),
]

for x, y, label, color in nodes:
    rect = FancyBboxPatch((x-0.8, y-0.5), 1.6, 1, boxstyle="round,pad=0.1",
                          facecolor=color, edgecolor='#2C3E50', linewidth=2)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center', fontsize=10, fontweight='bold')

# 箭头和标签
arrows = [
    ((1.8, 4.3), (2.7, 5.7), '用户意图'),
    ((4.3, 6), (5.2, 4.3), 'Signal'),
    ((6.8, 4.3), (7.7, 5.7), '读/写'),
    ((8.5, 5.5), (10.2, 4.5), '后台执行'),
    ((11.8, 4.3), (12.2, 5.5), 'Progress'),
    ((12.2, 6), (4.3, 6), 'VM Signal'),
]

for start, end, label in arrows:
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='->', color='#2C3E50', lw=2))
    mid_x = (start[0] + end[0]) / 2
    mid_y = (start[1] + end[1]) / 2
    ax.text(mid_x, mid_y + 0.3, label, ha='center', va='bottom', fontsize=8, color='#666')

# 添加说明
ax.text(7, 1, '关键约束: Controller不引用View; View不引用Model/Storage/Services',
        ha='center', va='center', fontsize=11, style='italic',
        bbox=dict(boxstyle='round', facecolor='#FFF9C4', alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '02_dataflow.png'), dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print("Created: 02_dataflow.png")

# 3. 技术栈图
print("Creating 03_techstack.png...")
fig, ax = plt.subplots(figsize=(12, 10))
ax.set_xlim(0, 12)
ax.set_ylim(0, 10)
ax.axis('off')
ax.set_title('3DDesigner 技术栈', fontsize=18, fontweight='bold', pad=20)

tech_categories = [
    ('UI框架', [(6, 8.5, 'PyQt6 + QSS')], '#4ECDC4'),
    ('并发模型', [(3, 6.5, 'QThread\n(I/O密集)'), (9, 6.5, 'QProcess\n(算法推理)')], '#FFE66D'),
    ('模型下载', [(6, 5, 'HuggingFace Hub\n断点续传')], '#95E1D3'),
    ('3D算法', [(3, 3, 'PyTorch Lightning'), (9, 3, 'threestudio\nDS3D')], '#AA96DA'),
    ('配置管理', [(6, 1.5, 'YAML + JSON\npathlib.Path')], '#F38181'),
]

for cat_name, items, color in tech_categories:
    for x, y, label in items:
        rect = FancyBboxPatch((x-1.5, y-0.6), 3, 1.2, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor='#2C3E50', linewidth=2, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x, y, label, ha='center', va='center', fontsize=10, fontweight='bold')

# 添加类别标签
ax.text(0.5, 8.5, 'UI框架:', fontsize=11, fontweight='bold', va='center')
ax.text(0.5, 6.5, '并发:', fontsize=11, fontweight='bold', va='center')
ax.text(0.5, 5, '下载:', fontsize=11, fontweight='bold', va='center')
ax.text(0.5, 3, '算法:', fontsize=11, fontweight='bold', va='center')
ax.text(0.5, 1.5, '配置:', fontsize=11, fontweight='bold', va='center')

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '03_techstack.png'), dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print("Created: 03_techstack.png")

# 4. 模块关系图
print("Creating 04_modules.png...")
fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')
ax.set_title('3DDesigner 模块关系图', fontsize=18, fontweight='bold', pad=20)

# Model Hub 模块
mh_rect = FancyBboxPatch((0.5, 5), 6, 4.5, boxstyle="round,pad=0.1",
                          facecolor='#E3F2FD', edgecolor='#1976D2', linewidth=2)
ax.add_patch(mh_rect)
ax.text(3.5, 9, 'Model Hub 模块', ha='center', va='center', fontsize=14, fontweight='bold', color='#1976D2')

mh_components = [
    (1.5, 7.5, 'ModelHubWindow'),
    (5, 7.5, 'ModelHubController'),
    (1.5, 6, 'ModelCatalog'),
    (5, 6, 'HuggingFaceDownloader'),
]
for x, y, label in mh_components:
    rect = FancyBboxPatch((x-1, y-0.4), 2, 0.8, boxstyle="round,pad=0.05",
                          facecolor='white', edgecolor='#1976D2', linewidth=1)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center', fontsize=9)

# DS3D 算法模块
ds3d_rect = FancyBboxPatch((7.5, 5), 6, 4.5, boxstyle="round,pad=0.1",
                            facecolor='#F3E5F5', edgecolor='#7B1FA2', linewidth=2)
ax.add_patch(ds3d_rect)
ax.text(10.5, 9, 'DS3D 算法模块', ha='center', va='center', fontsize=14, fontweight='bold', color='#7B1FA2')

ds3d_components = [
    (8.5, 7.5, 'DS3DJobRunner'),
    (12, 7.5, 'PreviewSocket'),
    (8.5, 6, 'Preprocess Pipeline'),
    (12, 6, 'threestudio'),
]
for x, y, label in ds3d_components:
    rect = FancyBboxPatch((x-1, y-0.4), 2, 0.8, boxstyle="round,pad=0.05",
                          facecolor='white', edgecolor='#7B1FA2', linewidth=1)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center', fontsize=9)

# Designer 模块
designer_rect = FancyBboxPatch((3.5, 0.5), 7, 4, boxstyle="round,pad=0.1",
                                facecolor='#E8F5E9', edgecolor='#388E3C', linewidth=2)
ax.add_patch(designer_rect)
ax.text(7, 4, 'Designer 设计模块', ha='center', va='center', fontsize=14, fontweight='bold', color='#388E3C')

designer_components = [
    (5, 2.5, 'DesignWindow'),
    (9, 2.5, 'DesignController'),
    (5, 1.2, 'InputPanel\nExportPanel'),
    (9, 1.2, 'PreviewWidget\nHistoryPanel'),
]
for x, y, label in designer_components:
    rect = FancyBboxPatch((x-1.2, y-0.5), 2.4, 1, boxstyle="round,pad=0.05",
                          facecolor='white', edgecolor='#388E3C', linewidth=1)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center', fontsize=8)

# 连接线
ax.annotate('', xy=(3.5, 4.5), xytext=(3.5, 5), arrowprops=dict(arrowstyle='<->', color='#666', lw=1.5))
ax.annotate('', xy=(10.5, 4.5), xytext=(10.5, 5), arrowprops=dict(arrowstyle='<->', color='#666', lw=1.5))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '04_modules.png'), dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print("Created: 04_modules.png")

# 5. 工作流程图
print("Creating 05_workflow.png...")
fig, ax = plt.subplots(figsize=(14, 6))
ax.set_xlim(0, 14)
ax.set_ylim(0, 6)
ax.axis('off')
ax.set_title('3DDesigner 3D重建工作流程', fontsize=18, fontweight='bold', pad=20)

workflow_steps = [
    (1.5, 3, '输入图片\n+ Prompt', '#E8F5E9'),
    (4, 3, '预处理\n(背景移除/深度)', '#FFF3E0'),
    (6.5, 3, 'Coarse\n粗略生成', '#E3F2FD'),
    (9, 3, 'Refine\n精细优化', '#F3E5F5'),
    (11.5, 3, '导出\nOBJ/GLB', '#FFEBEE'),
]

for i, (x, y, label, color) in enumerate(workflow_steps):
    rect = FancyBboxPatch((x-1, y-0.7), 2, 1.4, boxstyle="round,pad=0.1",
                          facecolor=color, edgecolor='#2C3E50', linewidth=2)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center', fontsize=10, fontweight='bold')

    # 添加步骤编号
    ax.text(x, y+1.2, f'Step {i+1}', ha='center', va='center', fontsize=9,
            bbox=dict(boxstyle='circle', facecolor='#2C3E50', edgecolor='none'),
            color='white')

    # 绘制箭头
    if i < len(workflow_steps) - 1:
        next_x = workflow_steps[i+1][0]
        ax.annotate('', xy=(next_x-1, y), xytext=(x+1, y),
                    arrowprops=dict(arrowstyle='->', color='#2C3E50', lw=2))

# 底部说明
ax.text(7, 0.8, '实时预览通过 WebSocket 与前端通信，支持 JSONL 进度事件',
        ha='center', va='center', fontsize=10, style='italic',
        bbox=dict(boxstyle='round', facecolor='#FFF9C4', alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, '05_workflow.png'), dpi=150, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print("Created: 05_workflow.png")

print("\n所有图片已生成到 docs/images/ 目录")
