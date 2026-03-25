---
stepsCompleted: ['step-01-init', 'step-02-discovery', 'step-02b-vision', 'step-02c-executive-summary']
inputDocuments:
  - _bmad-output/project-context.md
  - _bmad/knowledge/index.md
  - _bmad/knowledge/tech-stack.md
  - _bmad/knowledge/modules.md
  - _bmad/knowledge/data-flow-and-apis.md
  - _bmad/knowledge/constraints-and-coding.md
  - _bmad/knowledge/architecture.md
  - docs/vsd-adoption-feasibility.md
workflowType: 'prd'
documentCounts:
  briefCount: 0
  researchCount: 0
  projectDocsCount: 8
classification:
  projectType: desktop_app
  domain: scientific
  complexity: medium
  projectContext: brownfield
  prdScope: full_system
---

# Product Requirements Document - 3DDesigner

**Author:** ChinaJoy
**Date:** 2026-03-22

## 执行摘要

### 产品愿景

**3DDesigner**（3DGen Studio）是一款基于单视图扩散模型的 3D 重建桌面软件，旨在让普通用户通过极简操作，从单张图片生成高质量的 3D 模型。

**目标用户**：需要进行 3D 内容创作的用户，包括但不限于游戏开发者、设计师、3D 艺术家、以及希望快速将 2D 图像转换为 3D 模型的创作者。

**解决的核心问题**：
- 传统 3D 建模门槛高，需要专业技能和大量时间
- 现有 3D 重建工具操作复杂，需要多角度图片或专业设备
- 云端 3D 生成服务依赖网络，存在隐私和延迟问题

### 产品差异化

**核心竞争力**：算法质量——用户能够从单张图片看到真实物体的 3D 重现，这一刻的惊喜是产品成功的关键。

**差异化优势**：

| 优势 | 描述 |
|------|------|
| **极简易用** | 傻瓜式操作流程：下载模型 → 拖入图片 → 点击生成，无需专业知识 |
| **高质量重建** | 基于扩散模型的先进算法，能够重现实际场景中的物体细节 |
| **离线能力** | 桌面端本地运行，无需云端依赖，保护数据隐私 |

**用户"惊喜时刻"**：当用户第一次看到生成的 3D 模型能够重现实际场景中的物体时——这就是他们意识到"这正是我需要的"时刻。

## 项目分类

| 属性 | 值 |
|------|-----|
| **项目类型** | 桌面应用 |
| **领域** | 科学计算 / AI |
| **复杂度** | 中等 |
| **项目背景** | Brownfield（现有系统文档化） |
| **PRD 范围** | 全系统（Model Hub + DS3D） |
