# 关键约束

本文档列出 3DDesigner 项目的**不可违反的架构约束**，确保系统稳定性和可维护性。

---

## 架构约束

### 1. 分层隔离

**约束**: View 层不得直接访问 Model/Storage/Services 层。

**原因**:
- 保持关注点分离
- 便于单元测试
- 避免循环依赖

**实施**:
```python
# ✅ 允许
from view_models import ModelDetailsVM

class ModelDetailsPanel(QWidget):
    def updateDetails(self, vm: ModelDetailsVM) -> None:
        self.titleLabel.setText(vm.title)

# ❌ 禁止
from models.model_catalog import ModelCatalog  # View 不得 import Model
from storage.state_store import StateStore     # View 不得 import Storage
from services.download_worker import DownloaderWorker  # View 不得 import Service

class ModelDetailsPanel(QWidget):
    def __init__(self):
        self.catalog = ModelCatalog.load(...)  # 违反约束！
```

**例外**: View 可以 import Controller（用于连接 signals）。

---

### 2. UI 线程隔离

**约束**: UI 主线程只做渲染，所有重任务必须离开主线程。

**原因**:
- 避免界面冻结
- 提升用户体验
- 防止 ANR (Application Not Responding)

**重任务定义**:
- I/O 操作（文件读写、网络请求）
- 计算密集任务（图像处理、算法运行）
- 阻塞等待（sleep、长时间循环）

**实施**:
```python
# ✅ 正确 - 使用 QThread
class DownloaderWorker(QThread):
    def run(self) -> None:
        # I/O 密集任务在后台线程
        download_file(url, path)

# ✅ 正确 - 使用 QProcess
class DS3DWorker(QObject):
    def start(self) -> None:
        # 算法运行在独立进程
        self.process.start("python", ["worker_main.py"])

# ❌ 禁止 - UI 线程阻塞
def onButtonClicked(self) -> None:
    for i in range(10000):
        time.sleep(0.01)  # 阻塞 UI 线程！
        self.progressBar.setValue(i)
```

---

### 3. 跨线程通信

**约束**: 跨线程通信必须使用 Qt signals，不得直接调用 UI 方法。

**原因**:
- Qt UI 对象不是线程安全的
- 直接调用会导致崩溃或未定义行为

**实施**:
```python
# ✅ 正确 - 使用 signal
class Worker(QThread):
    progressChanged = pyqtSignal(int)

    def run(self) -> None:
        for i in range(100):
            self.progressChanged.emit(i)  # 通过 signal 通知

class MainWindow(QWidget):
    def __init__(self):
        self.worker = Worker()
        self.worker.progressChanged.connect(self._updateProgress)

    def _updateProgress(self, value: int) -> None:
        self.progressBar.setValue(value)  # 主线程更新 UI

# ❌ 禁止 - 后台线程直接操作 UI
class Worker(QThread):
    def __init__(self, progressBar: QProgressBar):
        self.progressBar = progressBar

    def run(self) -> None:
        for i in range(100):
            self.progressBar.setValue(i)  # 崩溃风险！
```

---

### 4. 子进程隔离

**约束**: DS3D 算法必须运行在独立进程（QProcess），不得在主进程运行。

**原因**:
- 崩溃隔离（算法崩溃不影响 UI）
- 资源隔离（GPU 显存独立管理）
- 可取消性（可强制终止子进程）

**实施**:
```python
# ✅ 正确 - 使用 QProcess
class DS3DController(QObject):
    def startReconstruction(self, config: dict) -> None:
        self.process = QProcess()
        self.process.start("python", ["worker_main.py", "--config", "config.yaml"])

# ❌ 禁止 - 主进程直接调用
from algorithm.DS3D.run import DS3DAlgorithm

class DS3DController(QObject):
    def startReconstruction(self, config: dict) -> None:
        algo = DS3DAlgorithm()
        algo.run(config)  # 阻塞主进程，崩溃风险！
```

---

### 5. 配置管理

**约束**: 所有配置必须通过 `AppConfig` 单例访问，不得硬编码路径。

**原因**:
- 统一配置管理
- 便于部署和测试
- 支持用户自定义路径

**实施**:
```python
# ✅ 正确 - 使用 AppConfig
from shared.app_config import AppConfig

config = AppConfig.getInstance()
modelsDir = config.modelsDir
outputDir = config.outputDir

# ❌ 禁止 - 硬编码路径
modelsDir = Path("D:/3DGenStudio/models")  # 硬编码！
outputDir = Path("C:/Users/xxx/outputs")   # 不可移植！
```

**例外**: 测试代码可以使用临时路径。

---

### 6. 依赖完整性

**约束**: DS3D 算法启动前必须校验依赖完整性，缺失依赖时禁止启动。

**原因**:
- 避免运行时错误
- 提供明确的错误提示
- 引导用户下载缺失模型

**实施**:
```python
# ✅ 正确 - 启动前校验
from ds3d_api.paths import checkDependency

def startReconstruction(self) -> None:
    result = checkDependency(modelsDir, "sd15")
    if not result.isComplete:
        self.errorOccurred.emit(f"Missing models: {result.missingFiles}")
        return

    # 依赖完整，启动算法
    self.process.start(...)

# ❌ 禁止 - 直接启动
def startReconstruction(self) -> None:
    self.process.start(...)  # 可能因缺失依赖而崩溃
```

---

### 7. HuggingFace 本地模式

**约束**: 生产环境必须使用 `local_files_only=True`，不得在线下载。

**原因**:
- 避免网络依赖
- 确保离线可用
- 防止意外下载大文件

**实施**:
```python
# ✅ 正确 - 本地模式
from transformers import AutoModel

model = AutoModel.from_pretrained(
    modelPath,
    local_files_only=True  # 强制本地
)

# ❌ 禁止 - 在线模式（生产环境）
model = AutoModel.from_pretrained(
    "runwayml/stable-diffusion-v1-5"  # 可能触发在线下载
)
```

**例外**: Model Hub 下载器可以在线下载（用户明确触发）。

---

### 8. 状态持久化

**约束**: 下载状态必须持久化，支持断点续传。

**原因**:
- 避免重复下载
- 提升用户体验
- 应对网络中断

**实施**:
```python
# ✅ 正确 - 持久化状态
class StateStore:
    def saveState(self, modelId: str, state: DownloadState) -> None:
        self._state[modelId] = state
        self._requestSave()  # 节流保存

    def loadState(self, modelId: str) -> Optional[DownloadState]:
        return self._state.get(modelId)

# ❌ 禁止 - 仅内存状态
class DownloadManager:
    def __init__(self):
        self._downloads = {}  # 重启后丢失
```

---

### 9. 错误处理

**约束**: 配置缺失时使用默认值，不得崩溃。

**原因**:
- 提升鲁棒性
- 降低用户门槛
- 便于首次启动

**实施**:
```python
# ✅ 正确 - 默认值兜底
def loadConfig(configPath: Path) -> dict:
    try:
        with open(configPath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning(f"Config not found, using defaults")
        return {
            "modelsDir": "D:/3DGenStudio/models",
            "outputDir": "D:/3DGenStudio/outputs"
        }

# ❌ 禁止 - 直接崩溃
def loadConfig(configPath: Path) -> dict:
    with open(configPath, 'r') as f:  # FileNotFoundError 未处理
        return json.load(f)
```

---

### 10. JSONL 事件协议

**约束**: 子进程通信必须使用 JSONL 格式（一行一个 JSON）。

**原因**:
- 增量解析（无需等待完整输出）
- 实时刷新（逐行读取）
- 容错性（单行损坏不影响其他行）

**实施**:
```python
# ✅ 正确 - JSONL 输出
import json
import sys

def emitEvent(event: dict) -> None:
    line = json.dumps(event, ensure_ascii=False)
    print(line, flush=True)  # 一行一个 JSON

emitEvent({"type": "progress", "current": 10, "total": 100})
emitEvent({"type": "stage", "name": "coarse"})

# ❌ 禁止 - 多行 JSON
event = {"type": "progress", "current": 10, "total": 100}
print(json.dumps(event, indent=2))  # 多行输出，难以解析
```

---

### 11. 资源清理

**约束**: QThread/QProcess 使用后必须正确清理，避免资源泄漏。

**原因**:
- 避免内存泄漏
- 释放系统资源
- 防止僵尸进程

**实施**:
```python
# ✅ 正确 - 清理资源
class Controller(QObject):
    def __init__(self):
        self.worker: Optional[QThread] = None

    def startTask(self) -> None:
        if self.worker and self.worker.isRunning():
            self.worker.quit()
            self.worker.wait()

        self.worker = DownloaderWorker()
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.start()

    def cleanup(self) -> None:
        if self.worker:
            self.worker.quit()
            self.worker.wait()
            self.worker.deleteLater()

# ❌ 禁止 - 不清理
class Controller(QObject):
    def startTask(self) -> None:
        worker = DownloaderWorker()
        worker.start()  # 任务结束后未清理
```

---

### 12. 样式隔离

**约束**: 不得在代码中硬编码样式，必须使用外部 QSS 文件。

**原因**:
- 分离样式与逻辑
- 便于主题切换
- 提升可维护性

**实施**:
```python
# ✅ 正确 - 使用 QSS 文件
app = QApplication(sys.argv)
with open("RawAssets/QssStyle/demo.qss", 'r', encoding='utf-8') as f:
    app.setStyleSheet(f.read())

# ❌ 禁止 - 硬编码样式
button.setStyleSheet("background-color: #3498db; color: white;")
label.setStyleSheet("font-size: 14px; font-weight: bold;")
```

**例外**: 动态样式（如进度条颜色）可以在代码中设置。

---

### 13. 路径规范

**约束**: 所有路径操作必须使用 `pathlib.Path`，不得使用字符串拼接。

**原因**:
- 跨平台兼容性
- 避免路径分隔符错误
- 提供丰富的路径操作 API

**实施**:
```python
# ✅ 正确 - 使用 pathlib
from pathlib import Path

configPath = Path("RawAssets/config/app_config.json")
if configPath.exists():
    with open(configPath, 'r', encoding='utf-8') as f:
        config = json.load(f)

outputDir = Path(config["outputDir"])
outputDir.mkdir(parents=True, exist_ok=True)

# ❌ 禁止 - 字符串拼接
import os

configPath = "RawAssets/config/" + "app_config.json"  # 不推荐
if os.path.exists(configPath):
    pass
```

---

### 14. 类型注解

**约束**: 所有公共函数/方法必须有类型注解。

**原因**:
- 提升代码可读性
- 便于 IDE 自动补全
- 支持静态类型检查

**实施**:
```python
# ✅ 正确 - 完整类型注解
from typing import Optional, List
from pathlib import Path

def downloadModel(
    repoId: str,
    revision: str = "main",
    localDir: Optional[Path] = None
) -> tuple[bool, str]:
    """下载 HuggingFace 模型"""
    pass

# ❌ 禁止 - 缺少类型注解
def downloadModel(repoId, revision="main", localDir=None):
    pass
```

**例外**: 私有辅助函数可以省略类型注解（但推荐添加）。

---

### 15. Signal 命名

**约束**: Signal 必须使用过去式或请求式命名。

**原因**:
- 语义清晰
- 符合事件驱动习惯
- 便于理解数据流

**实施**:
```python
# ✅ 正确 - 过去式/请求式
class MyWidget(QWidget):
    dataChanged = pyqtSignal(str)        # 过去式
    downloadCompleted = pyqtSignal()     # 过去式
    errorOccurred = pyqtSignal(str)      # 过去式
    downloadRequested = pyqtSignal(str)  # 请求式
    cancelRequested = pyqtSignal()       # 请求式

# ❌ 禁止 - 动词原形
class MyWidget(QWidget):
    changeData = pyqtSignal(str)      # 不清晰
    download = pyqtSignal()           # 不清晰
    error = pyqtSignal(str)           # 不清晰
```

---

## 性能约束

### 16. 节流保存

**约束**: 高频状态更新必须节流保存，不得每次都写文件。

**原因**:
- 避免频繁 I/O
- 减少磁盘损耗
- 提升性能

**实施**:
```python
# ✅ 正确 - 节流保存（800ms）
class StateStore:
    def __init__(self):
        self._saveTimer = QTimer()
        self._saveTimer.setSingleShot(True)
        self._saveTimer.timeout.connect(self._doSave)

    def requestSave(self) -> None:
        self._saveTimer.start(800)  # 800ms 内只保存一次

# ❌ 禁止 - 每次都保存
class StateStore:
    def updateState(self, state: dict) -> None:
        self._state = state
        self._save()  # 高频调用时性能差
```

---

### 17. 大文件处理

**约束**: 大文件读写必须分块处理，不得一次性加载到内存。

**原因**:
- 避免内存溢出
- 支持超大文件
- 提供进度反馈

**实施**:
```python
# ✅ 正确 - 分块读写
def downloadFile(url: str, path: Path, chunkSize: int = 8192) -> None:
    with requests.get(url, stream=True) as r:
        with open(path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=chunkSize):
                f.write(chunk)

# ❌ 禁止 - 一次性加载
def downloadFile(url: str, path: Path) -> None:
    data = requests.get(url).content  # 大文件会 OOM
    with open(path, 'wb') as f:
        f.write(data)
```

---

## 安全约束

### 18. 路径注入防护

**约束**: 用户输入的路径必须校验，防止路径遍历攻击。

**原因**:
- 防止访问敏感文件
- 避免覆盖系统文件
- 提升安全性

**实施**:
```python
# ✅ 正确 - 路径校验
def saveFile(userPath: str, baseDir: Path) -> None:
    path = (baseDir / userPath).resolve()
    if not path.is_relative_to(baseDir):
        raise ValueError("Invalid path")
    with open(path, 'w') as f:
        f.write("data")

# ❌ 禁止 - 直接使用用户输入
def saveFile(userPath: str) -> None:
    with open(userPath, 'w') as f:  # 路径遍历风险
        f.write("data")
```

---

### 19. 命令注入防护

**约束**: 启动子进程必须使用参数列表，不得使用 shell 拼接。

**原因**:
- 防止命令注入
- 避免 shell 解析漏洞
- 提升安全性

**实施**:
```python
# ✅ 正确 - 参数列表
process = QProcess()
process.start("python", ["worker_main.py", "--config", configPath])

# ❌ 禁止 - shell 拼接
import subprocess
cmd = f"python worker_main.py --config {configPath}"
subprocess.run(cmd, shell=True)  # 命令注入风险
```

---

## 约束检查清单

提交代码前检查：

- [ ] View 未 import Model/Storage/Services
- [ ] 重任务在后台线程（QThread/QProcess）
- [ ] 跨线程通信使用 signals
- [ ] DS3D 算法在独立进程
- [ ] 配置通过 AppConfig 访问
- [ ] 依赖完整性校验
- [ ] HuggingFace 使用 local_files_only
- [ ] 下载状态持久化
- [ ] 配置缺失使用默认值
- [ ] 子进程使用 JSONL 协议
- [ ] QThread/QProcess 正确清理
- [ ] 样式使用外部 QSS
- [ ] 路径使用 pathlib.Path
- [ ] 公共函数有类型注解
- [ ] Signal 使用过去式/请求式命名
- [ ] 高频更新节流保存
- [ ] 大文件分块处理
- [ ] 用户路径校验
- [ ] 子进程使用参数列表

---

## 违反约束的后果

| 约束 | 违反后果 |
|------|---------|
| View 访问 Model | 循环依赖、难以测试 |
| UI 线程阻塞 | 界面冻结、用户体验差 |
| 跨线程直接调用 UI | 崩溃、未定义行为 |
| 主进程运行算法 | 崩溃影响 UI、无法取消 |
| 硬编码路径 | 不可移植、难以部署 |
| 缺失依赖校验 | 运行时错误、用户困惑 |
| 在线模式 | 意外下载、网络依赖 |
| 状态不持久化 | 重复下载、用户体验差 |
| 配置缺失崩溃 | 首次启动失败 |
| 非 JSONL 协议 | 难以解析、无法实时刷新 |
| 资源不清理 | 内存泄漏、僵尸进程 |
| 硬编码样式 | 难以维护、无法换肤 |
| 字符串拼接路径 | 跨平台问题、路径错误 |
| 缺少类型注解 | 可读性差、难以维护 |
| Signal 命名不规范 | 语义不清、难以理解 |
| 不节流保存 | 频繁 I/O、性能差 |
| 大文件一次性加载 | 内存溢出 |
| 路径不校验 | 路径遍历攻击 |
| shell 拼接命令 | 命令注入漏洞 |

---

## 参考

- [CLAUDE_CONTEXT.md](CLAUDE_CONTEXT.md) - 项目上下文
- [CODING_GUIDELINES.md](CODING_GUIDELINES.md) - 编码规范
- [GraduationDesign_SoftwareDesign.md](GraduationDesign_SoftwareDesign.md) - 详细设计
