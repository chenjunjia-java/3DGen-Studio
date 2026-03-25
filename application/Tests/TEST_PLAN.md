# 3DDesigner 系统测试计划

**版本:** 1.0
**日期:** 2026-03-22
**Python环境:** dynamicScale123
**测试框架:** pytest + pytest-qt

---

## 1. 测试概述

### 1.1 测试范围

本文档覆盖以下功能模块的端到端测试：

| 模块 | 相关Epic | 优先级 |
|------|----------|--------|
| 设置路径配置 | settings-epic | P0 |
| 模型下载路径应用 | settings-epic | P0 |
| 3D Designer界面 | ui-enhancement-epic | P0 |
| 预览交互 | ui-enhancement-epic | P0 |
| RGBA渲染→QImage流程 | vsd, ui-enhance | P0 |
| 渲染模式切换 | ui-enhancement-epic | P1 |
| 历史记录 | history-resources-epic | P1 |
| 模型参数保存 | training-stability-epic | P1 |
| 导出功能 | mesh-export-optimization-epic | P1 |

### 1.2 测试环境

```bash
# 激活conda环境
conda activate dynamicScale123

# 安装测试依赖
pip install pytest pytest-qt pytest-cov pytest-timeout

# 运行所有测试
pytest application/Tests/ -v --tb=short

# 运行特定测试模块
pytest application/Tests/test_settings.py -v
pytest application/Tests/test_designer_workflow.py -v
pytest application/Tests/test_export.py -v
```

---

## 2. 测试用例清单

### 2.1 Settings Epic 测试 (P0)

#### TC-SET-001: 模型保存路径更改

**测试目标:** 验证用户能够更改模型保存路径

**前置条件:**
- 应用已启动
- Model Hub窗口可见

**测试步骤:**
1. 点击右上角设置按钮（齿轮图标）
2. 设置对话框弹出
3. 修改「模型下载路径」为新的有效路径
4. 点击保存

**预期结果:**
- [ ] 设置按钮可见且可点击
- [ ] 对话框标题为「设置」
- [ ] 路径输入框显示当前值
- [ ] 浏览按钮可弹出文件夹选择对话框
- [ ] 保存后配置持久化到 `app_config.json`
- [ ] 无需重启应用

**测试代码位置:** `test_settings.py::TestSettingsPath::test_change_model_download_path`

---

#### TC-SET-002: 保存路径应用到模型下载

**测试目标:** 验证保存路径更改后能正确应用到模型下载环节

**前置条件:**
- TC-SET-001 已通过
- 新路径已设置

**测试步骤:**
1. 在Model Hub选择一个模型下载
2. 观察下载路径是否使用新配置

**预期结果:**
- [ ] 模型下载到新配置的 `cacheDir` 路径
- [ ] HuggingFace缓存使用 `cacheDir/huggingface`
- [ ] 环境变量 `HF_HOME` 正确设置

**测试代码位置:** `test_settings.py::TestSettingsPath::test_path_applied_to_download`

---

#### TC-SET-003: 3D模型输出路径配置

**测试目标:** 验证3D模型输出路径配置生效

**测试步骤:**
1. 打开设置对话框
2. 修改「3D模型输出路径」
3. 保存并开始新的生成任务
4. 检查输出目录

**预期结果:**
- [ ] 输出目录使用 `outputDir` 或默认 `cacheDir/jobs`
- [ ] 任务文件夹正确创建

**测试代码位置:** `test_settings.py::TestSettingsPath::test_output_dir_config`

---

#### TC-SET-004: 训练参数保存路径配置

**测试目标:** 验证训练参数保存路径配置生效

**测试步骤:**
1. 打开设置对话框
2. 修改「训练参数保存路径」
3. 完成一次模型生成
4. 检查历史记录保存位置

**预期结果:**
- [ ] 历史记录保存到 `trainingSaveDir`
- [ ] 目录结构为 `{trainingSaveDir}/{input_image_name}_{timestamp}/`

**测试代码位置:** `test_settings.py::TestSettingsPath::test_training_save_dir_config`

---

### 2.2 3D Designer 工作流测试 (P0)

#### TC-DES-001: 图片输入与预处理

**测试目标:** 验证输入图片后能正常进行预处理

**前置条件:**
- Design Window已打开
- DS3D依赖已下载

**测试步骤:**
1. 点击选择图片按钮
2. 选择一张测试图片
3. 等待预处理完成

**预期结果:**
- [ ] 图片选择对话框正常弹出
- [ ] 预览区显示选择的图片
- [ ] 自动开始预处理（去背景、深度估计）
- [ ] 生成RGBA图片
- [ ] 自动生成prompt
- [ ] 「开始生成」按钮变为可点击

**测试代码位置:** `test_designer_workflow.py::TestDesignerWorkflow::test_image_preprocessing`

---

#### TC-DES-002: 开始生成按钮

**测试目标:** 验证能正常点击开始生成进入模型生成环节

**前置条件:**
- TC-DES-001 已通过
- 预处理已完成

**测试步骤:**
1. 确认预处理完成（RGBA图片存在）
2. 点击「开始生成」按钮
3. 观察coarse阶段启动

**预期结果:**
- [ ] 按钮可点击
- [ ] 点击后进入coarse阶段
- [ ] 进度条显示
- [ ] 参数配置面板置灰禁用
- [ ] 生成状态正确显示

**测试代码位置:** `test_designer_workflow.py::TestDesignerWorkflow::test_start_generation`

---

#### TC-DES-003: Coarse → Refine 阶段切换

**测试目标:** 验证coarse完成后自动进入refine阶段

**前置条件:**
- TC-DES-002 已通过

**测试步骤:**
1. 等待coarse阶段完成
2. 观察自动进入refine阶段

**预期结果:**
- [ ] coarse完成后自动启动refine
- [ ] 使用coarse的checkpoint作为输入
- [ ] 阶段指示器更新为"refine"
- [ ] 渲染模式工具栏显示（refine阶段）

**测试代码位置:** `test_designer_workflow.py::TestDesignerWorkflow::test_coarse_to_refine_transition`

---

### 2.3 预览交互测试 (P0)

#### TC-PRE-001: 鼠标拖动预览

**测试目标:** 验证鼠标拖动能正确旋转模型视角

**前置条件:**
- 生成任务正在运行（有预览帧）

**测试步骤:**
1. 在预览区域按下鼠标右键
2. 拖动鼠标
3. 观察视角变化
4. 释放鼠标

**预期结果:**
- [ ] 鼠标按下时进入拖动模式
- [ ] 水平拖动改变azimuth角度
- [ ] 垂直拖动改变elevation角度
- [ ] 释放后保持最后视角
- [ ] 预览帧更新响应及时（<100ms）

**测试代码位置:** `test_preview.py::TestPreviewInteraction::test_mouse_drag_rotation`

---

#### TC-PRE-002: 滚轮缩放

**测试目标:** 验证滚轮能正确缩放模型

**测试步骤:**
1. 在预览区域使用鼠标滚轮
2. 向上滚动（放大）
3. 向下滚动（缩小）

**预期结果:**
- [ ] 滚轮向上增大distance（缩小模型）
- [ ] 滚轮向下减小distance（放大模型）
- [ ] distance限制在合理范围内
- [ ] 预览帧及时更新

**测试代码位置:** `test_preview.py::TestPreviewInteraction::test_scroll_zoom`

---

### 2.4 RGBA渲染→QImage流程测试 (P0)

#### TC-REN-001: 渲染图片接收

**测试目标:** 验证从渲染RGBA图片到转化为QImage的流程正常

**相关文档:** epics, vsd, ui-enhance

**测试步骤:**
1. 启动生成任务
2. 观察预览帧接收
3. 验证帧数据格式

**预期结果:**
- [ ] 后端发送JPEG格式的预览帧
- [ ] 前端正确解析JSONL协议
- [ ] `QImage.fromData()` 成功解析JPEG数据
- [ ] 图像不为null
- [ ] 图像尺寸符合请求（拖动时64x64，空闲时256x256）

**测试代码位置:** `test_render.py::TestRenderPipeline::test_rgba_to_qimage_conversion`

---

#### TC-REN-002: 帧去重逻辑

**测试目标:** 验证旧帧不会覆盖新帧

**测试步骤:**
1. 快速拖动产生多个预览请求
2. 验证帧按requestId排序

**预期结果:**
- [ ] 只显示最新的帧
- [ ] 旧帧（较小的requestId）被丢弃
- [ ] 帧显示顺序正确

**测试代码位置:** `test_render.py::TestRenderPipeline::test_frame_deduplication`

---

### 2.5 渲染模式切换测试 (P1)

#### TC-MOD-001: RGB模式

**测试目标:** 验证普通渲染模式正常工作

**测试步骤:**
1. 进入refine阶段
2. 点击「普通」按钮
3. 观察预览效果

**预期结果:**
- [ ] 工具栏显示在预览区底部
- [ ] RGB按钮高亮选中
- [ ] 预览显示普通彩色渲染
- [ ] JSONL协议包含 `renderMode: "rgb"`

**测试代码位置:** `test_render_mode.py::TestRenderMode::test_rgb_mode`

---

#### TC-MOD-002: 法线模式

**测试目标:** 验证法线渲染模式正常工作

**测试步骤:**
1. 点击「法线」按钮
2. 观察预览效果

**预期结果:**
- [ ] 法线按钮高亮选中
- [ ] 预览显示法线贴图渲染（彩色法线）
- [ ] JSONL协议包含 `renderMode: "normal"`

**测试代码位置:** `test_render_mode.py::TestRenderMode::test_normal_mode`

---

#### TC-MOD-003: 线框模式

**测试目标:** 验证线框渲染模式正常工作

**测试步骤:**
1. 点击「线框」按钮
2. 观察预览效果

**预期结果:**
- [ ] 线框按钮高亮选中
- [ ] 预览显示网格线框
- [ ] 线框颜色可见
- [ ] JSONL协议包含 `renderMode: "wireframe"`

**测试代码位置:** `test_render_mode.py::TestRenderMode::test_wireframe_mode`

---

#### TC-MOD-004: PBR模式

**测试目标:** 验证PBR渲染模式正常工作

**测试步骤:**
1. 点击「PBR」按钮
2. 观察预览效果

**预期结果:**
- [ ] PBR按钮高亮选中
- [ ] 预览显示物理材质渲染
- [ ] 包含金属度、粗糙度光照效果
- [ ] JSONL协议包含 `renderMode: "pbr"`

**测试代码位置:** `test_render_mode.py::TestRenderMode::test_pbr_mode`

---

### 2.6 历史记录测试 (P1)

#### TC-HIS-001: 生成完成记录到历史

**测试目标:** 验证生成完成后能正确记录到右侧历史记录窗口

**前置条件:**
- 完成一次模型生成

**测试步骤:**
1. 完成refine阶段
2. 查看右侧历史面板

**预期结果:**
- [ ] 新记录出现在历史面板
- [ ] 预览图正确显示
- [ ] 显示输入图片名称
- [ ] 显示生成时间
- [ ] 记录按时间倒序排列

**测试代码位置:** `test_history.py::TestHistory::test_generation_saved_to_history`

---

#### TC-HIS-002: 历史记录存储位置

**测试目标:** 验证历史记录保存到正确位置

**测试步骤:**
1. 检查 `trainingSaveDir` 目录
2. 验证文件夹结构

**预期结果:**
- [ ] 目录结构为 `{trainingSaveDir}/{input_image_name}_{timestamp}/`
- [ ] 包含 `preview.png` 预览图
- [ ] 包含 `metadata.json` 元数据
- [ ] 元数据包含训练参数

**测试代码位置:** `test_history.py::TestHistory::test_history_storage_location`

---

#### TC-HIS-003: 模型参数不会每100轮保存

**测试目标:** 验证模型参数不会每100轮保存导致文件过多

**测试步骤:**
1. 完成一次长时间生成
2. 检查保存目录

**预期结果:**
- [ ] 只保留最终模型参数文件
- [ ] 中间checkpoint数量有限
- [ ] 不会产生过多小文件

**测试代码位置:** `test_history.py::TestHistory::test_no_frequent_checkpoint_saves`

---

#### TC-HIS-004: 删除历史记录

**测试目标:** 验证能正确删除历史记录

**测试步骤:**
1. 悬停在历史卡片上
2. 点击删除按钮
3. 确认删除

**预期结果:**
- [ ] 悬停显示删除按钮
- [ ] 弹出确认对话框
- [ ] 确认后整个文件夹被删除
- [ ] UI列表更新

**测试代码位置:** `test_history.py::TestHistory::test_delete_history_record`

---

### 2.7 参数配置测试 (P1)

#### TC-PAR-001: 参数配置UI

**测试目标:** 验证参数配置面板正常显示

**测试步骤:**
1. 检查左侧面板参数配置区域
2. 验证所有控件可见

**预期结果:**
- [ ] 2D引导强度滑块可见
- [ ] 3D引导强度滑块可见
- [ ] 时间步范围滑块可见
- [ ] 分辨率选择器可见

**测试代码位置:** `test_params.py::TestParams::test_params_panel_ui`

---

#### TC-PAR-002: 参数保存到对应文件夹

**测试目标:** 验证参数正确保存到对应文件夹

**测试步骤:**
1. 修改参数值
2. 完成一次生成
3. 检查metadata.json

**预期结果:**
- [ ] metadata包含guidance_2d_scale
- [ ] metadata包含guidance_3d_scale
- [ ] metadata包含min_step_percent
- [ ] metadata包含max_step_percent
- [ ] metadata包含resolution

**测试代码位置:** `test_params.py::TestParams::test_params_saved_to_metadata`

---

### 2.8 导出功能测试 (P1)

#### TC-EXP-001: 切换到导出面板

**测试目标:** 验证左侧面板能切换到开始导出面板

**前置条件:**
- 模型生成完成

**测试步骤:**
1. 生成完成后
2. 观察左侧面板切换

**预期结果:**
- [ ] 左侧面板自动切换为导出面板
- [ ] 显示重网格化选项
- [ ] 显示参数控件
- [ ] 显示导出按钮

**测试代码位置:** `test_export.py::TestExport::test_switch_to_export_panel`

---

#### TC-EXP-002: 导出参数设置

**测试目标:** 验证能正确设置导出参数

**测试步骤:**
1. 在导出面板选择重网格化类型
2. 调整目标顶点数
3. 调整平滑参数
4. 切换四边面/三边面

**预期结果:**
- [ ] 重网格化类型选择正常
- [ ] 顶点数滑块工作正常
- [ ] 平滑迭代滑块工作正常
- [ ] 四边面/三边面切换正常

**测试代码位置:** `test_export.py::TestExport::test_export_params_setting`

---

#### TC-EXP-003: 执行导出

**测试目标:** 验证能正确执行导出

**测试步骤:**
1. 设置导出参数
2. 点击导出按钮
3. 等待导出完成

**预期结果:**
- [ ] 显示导出进度对话框
- [ ] 进度条更新
- [ ] 状态文本显示当前阶段
- [ ] 导出完成后显示成功提示
- [ ] 文件保存到正确位置

**测试代码位置:** `test_export.py::TestExport::test_execute_export`

---

## 3. 测试进度跟踪

### 3.1 测试状态汇总

| 模块 | 测试用例数 | 通过 | 失败 | 阻塞 | 未执行 | 完成率 |
|------|-----------|------|------|------|--------|--------|
| Settings Epic | 4 | 0 | 0 | 0 | 4 | 0% |
| Designer Workflow | 3 | 0 | 0 | 0 | 3 | 0% |
| Preview Interaction | 2 | 0 | 0 | 0 | 2 | 0% |
| Render Pipeline | 2 | 0 | 0 | 0 | 2 | 0% |
| Render Mode | 4 | 0 | 0 | 0 | 4 | 0% |
| History | 4 | 0 | 0 | 0 | 4 | 0% |
| Parameters | 2 | 0 | 0 | 0 | 2 | 0% |
| Export | 3 | 0 | 0 | 0 | 3 | 0% |
| **总计** | **24** | **0** | **0** | **0** | **24** | **0%** |

### 3.2 详细测试结果

```
更新此部分以记录每次测试执行的结果：

## 测试执行记录 - YYYY-MM-DD

### 执行环境
- Python环境: dynamicScale123
- pytest版本: x.x.x
- 操作系统: Windows 11

### 执行结果
| TC-ID | 状态 | 备注 |
|-------|------|------|
| TC-SET-001 | ⏳ | 待执行 |
| TC-SET-002 | ⏳ | 待执行 |
| ... | ... | ... |

### 问题列表
| 问题ID | 相关TC | 描述 | 严重程度 | 状态 |
|--------|--------|------|----------|------|
| BUG-001 | TC-XXX | 问题描述 | High/Medium/Low | Open/Fixed/Closed |
```

---

## 4. 自动化测试文件结构

```
application/Tests/
├── __init__.py
├── conftest.py                    # pytest配置和fixtures
├── test_settings.py               # Settings Epic测试
├── test_designer_workflow.py      # Designer工作流测试
├── test_preview.py                # 预览交互测试
├── test_render.py                 # RGBA渲染测试
├── test_render_mode.py            # 渲染模式切换测试
├── test_history.py                # 历史记录测试
├── test_params.py                 # 参数配置测试
├── test_export.py                 # 导出功能测试
└── fixtures/
    ├── test_image.png             # 测试用图片
    └── expected_outputs/          # 预期输出文件
```

---

## 5. 运行测试命令

```bash
# 激活环境
conda activate dynamicScale123

# 运行所有测试
pytest application/Tests/ -v --tb=short

# 运行P0优先级测试
pytest application/Tests/ -v -m "p0"

# 运行特定模块
pytest application/Tests/test_settings.py -v

# 生成覆盖率报告
pytest application/Tests/ --cov=application/Scripts --cov-report=html

# 运行并输出详细日志
pytest application/Tests/ -v --log-cli-level=DEBUG

# 并行执行（加速）
pytest application/Tests/ -n auto
```

---

## 6. 注意事项

1. **GUI测试需要显示器**: pytest-qt测试需要实际的显示环境，不能在无头服务器运行
2. **依赖检查**: 确保DS3D依赖模型已下载
3. **清理测试数据**: 每次测试后清理生成的临时文件
4. **超时设置**: 生成测试需要设置合理的超时时间（建议5-10分钟）

---

**文档维护者:** Claude
**最后更新:** 2026-03-22
