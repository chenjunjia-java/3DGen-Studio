# 编码规范

本文档定义 3DDesigner 项目的编码规范，确保代码一致性和可维护性。

---

## Python 通用规范

### 代码风格
- 遵循 PEP 8
- 使用 4 空格缩进（不使用 Tab）
- 行宽限制 120 字符
- 使用 UTF-8 编码

### 命名约定

| 类型 | 规范 | 示例 |
|------|------|------|
| 类名 | PascalCase | `ModelHubWindow`, `DownloaderWorker` |
| 函数/方法 | camelCase | `loadConfig()`, `startDownload()` |
| 变量 | camelCase | `modelId`, `downloadProgress` |
| 常量 | UPPER_SNAKE_CASE | `MAX_RETRY_COUNT`, `DEFAULT_TIMEOUT` |
| 私有成员 | 前缀 `_` | `_internalState`, `_parseEvent()` |
| 文件名 | snake_case | `view_models.py`, `download_worker.py` |

### 类型注解

**强制使用类型注解**（Python 3.10+ 语法）:

```python
from typing import Optional, List
from pathlib import Path

def downloadModel(
    repoId: str,
    revision: str = "main",
    localDir: Optional[Path] = None
) -> bool:
    """下载 HuggingFace 模型"""
    pass

class ModelInfo:
    id: str
    title: str
    fileSize: int  # bytes
```

### Import 顺序

```python
# 1. 标准库
import sys
from pathlib import Path
from dataclasses import dataclass

# 2. 第三方库
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QWidget
import torch

# 3. 本地模块
from shared.app_config import AppConfig
from models.model_catalog import ModelCatalog
from view_models import ModelDetailsVM
```

---

## PyQt6 开发规范

### 1. 类结构

```python
class MyWidget(QWidget):
    # 1. Signals 定义（类级别）
    dataChanged = pyqtSignal(str)
    errorOccurred = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        # 2. 成员变量初始化
        self._data: Optional[str] = None

        # 3. UI 初始化
        self._initUI()

        # 4. Connections
        self._connectSignals()

    def _initUI(self) -> None:
        """初始化 UI 组件"""
        pass

    def _connectSignals(self) -> None:
        """连接信号槽"""
        pass

    # 5. Public methods
    def setData(self, data: str) -> None:
        """设置数据"""
        pass

    # 6. Slots
    def _onButtonClicked(self) -> None:
        """按钮点击处理"""
        pass

    # 7. Private helpers
    def _updateUI(self) -> None:
        """更新 UI"""
        pass
```

### 2. Signal/Slot 命名

**Signal 命名**:
- 过去式: `dataChanged`, `downloadCompleted`, `errorOccurred`
- 请求式: `downloadRequested`, `cancelRequested`

**Slot 命名**:
- 前缀 `_on`: `_onButtonClicked`, `_onDataChanged`
- 描述动作: `_handleDownloadProgress`, `_updateProgressBar`

### 3. ViewModel 消费

**View 只消费 ViewModel，不直接访问 Model**:

```python
# ✅ 正确
class ModelDetailsPanel(QWidget):
    def updateDetails(self, vm: ModelDetailsVM) -> None:
        self.titleLabel.setText(vm.title)
        self.sizeLabel.setText(vm.fileSizeText)
        self.downloadButton.setText(vm.downloadButtonText)
        self.downloadButton.setEnabled(vm.downloadEnabled)

# ❌ 错误 - View 不应该 import Model
from models.model_catalog import ModelInfo  # 禁止！

class ModelDetailsPanel(QWidget):
    def updateDetails(self, model: ModelInfo) -> None:
        self.titleLabel.setText(model.displayName)
        # 业务逻辑不应该在 View 中
        sizeGB = model.estimatedSize / (1024**3)
        self.sizeLabel.setText(f"{sizeGB:.2f} GB")
```

### 4. 线程安全

**UI 更新必须在主线程**:

```python
# ✅ 正确 - 使用 signal 跨线程通信
class DownloaderWorker(QThread):
    progressChanged = pyqtSignal(int, int)  # done, total

    def run(self) -> None:
        for i in range(100):
            # 后台线程工作
            time.sleep(0.1)
            self.progressChanged.emit(i, 100)  # 通过 signal 通知

class MyWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = DownloaderWorker()
        self.worker.progressChanged.connect(self._updateProgress)

    def _updateProgress(self, done: int, total: int) -> None:
        # 主线程更新 UI
        self.progressBar.setValue(done)

# ❌ 错误 - 后台线程直接操作 UI
class DownloaderWorker(QThread):
    def __init__(self, progressBar: QProgressBar):
        super().__init__()
        self.progressBar = progressBar

    def run(self) -> None:
        for i in range(100):
            self.progressBar.setValue(i)  # 崩溃风险！
```

### 5. QSS 样式

**使用外部 QSS 文件，不在代码中硬编码样式**:

```python
# ✅ 正确
def loadStyleSheet(qssPath: Path) -> str:
    with open(qssPath, 'r', encoding='utf-8') as f:
        return f.read()

app = QApplication(sys.argv)
qss = loadStyleSheet(Path("RawAssets/QssStyle/demo.qss"))
app.setStyleSheet(qss)

# ❌ 错误 - 硬编码样式
button.setStyleSheet("background-color: #3498db; color: white;")
```

---

## 数据类与 ViewModel

### 使用 dataclass

```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelDetailsVM:
    """模型详情 ViewModel"""
    id: str
    title: str
    tag: str
    description: str
    fileSizeText: str        # "4.50 GB"
    vramText: str            # "8 GB"
    estTimeText: str         # "~10 min"
    downloadButtonText: str  # "Download" / "Resume"
    downloadEnabled: bool
    errorText: Optional[str] = None
```

### ViewModel 设计原则

1. **只包含展示数据**（字符串、数值、布尔）
2. **不包含业务逻辑**
3. **不引用 Model 对象**
4. **字段名描述用途**（如 `fileSizeText` 而非 `fileSize`）

---

## 并发与异步

### QThread 使用

**用于 I/O 密集任务**（下载、文件读写）:

```python
class DownloaderWorker(QThread):
    progressChanged = pyqtSignal(int, int)
    finished = pyqtSignal(bool, str)  # success, message

    def __init__(self, repoId: str, localDir: Path):
        super().__init__()
        self.repoId = repoId
        self.localDir = localDir
        self._cancelled = False

    def run(self) -> None:
        try:
            # I/O 密集工作
            for i in range(100):
                if self._cancelled:
                    break
                time.sleep(0.1)
                self.progressChanged.emit(i, 100)

            self.finished.emit(True, "Download completed")
        except Exception as e:
            self.finished.emit(False, str(e))

    def cancel(self) -> None:
        self._cancelled = True
```

### QProcess 使用

**用于算法子进程**（DS3D 训练/推理）:

```python
class DS3DWorker(QObject):
    eventReceived = pyqtSignal(dict)  # JSONL 事件
    processFinished = pyqtSignal(int, str)  # exitCode, message

    def __init__(self):
        super().__init__()
        self.process = QProcess()
        self.process.readyReadStandardOutput.connect(self._onStdout)
        self.process.finished.connect(self._onFinished)

    def start(self, configPath: Path) -> None:
        args = ["python", "worker_main.py", "--config", str(configPath)]
        self.process.start(args[0], args[1:])

    def _onStdout(self) -> None:
        while self.process.canReadLine():
            line = self.process.readLine().data().decode('utf-8').strip()
            try:
                event = json.loads(line)
                self.eventReceived.emit(event)
            except json.JSONDecodeError:
                pass  # 忽略非 JSON 行

    def _onFinished(self, exitCode: int) -> None:
        msg = "Success" if exitCode == 0 else f"Failed (exit {exitCode})"
        self.processFinished.emit(exitCode, msg)
```

---

## 错误处理

### 原则

1. **配置缺失使用默认值**，不崩溃
2. **网络/IO 错误要有明确提示**
3. **用户可见错误使用友好文案**
4. **开发调试错误保留堆栈**

### 示例

```python
# ✅ 正确 - 配置缺失使用默认值
def loadConfig(configPath: Path) -> dict:
    try:
        with open(configPath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning(f"Config not found: {configPath}, using defaults")
        return {"modelsDir": "D:/3DGenStudio/models"}
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in {configPath}: {e}")
        return {}

# ✅ 正确 - 用户友好错误
def downloadModel(repoId: str) -> tuple[bool, str]:
    try:
        # 下载逻辑
        return True, "Download completed"
    except requests.ConnectionError:
        return False, "Network error. Please check your connection."
    except Exception as e:
        logger.exception("Download failed")
        return False, f"Download failed: {str(e)}"

# ❌ 错误 - 直接崩溃
def loadConfig(configPath: Path) -> dict:
    with open(configPath, 'r') as f:  # FileNotFoundError 未处理
        return json.load(f)
```

---

## 文件与路径

### 使用 pathlib.Path

```python
from pathlib import Path

# ✅ 正确
configPath = Path("RawAssets/config/app_config.json")
if configPath.exists():
    with open(configPath, 'r', encoding='utf-8') as f:
        config = json.load(f)

outputDir = Path(config["outputDir"])
outputDir.mkdir(parents=True, exist_ok=True)

# ❌ 错误 - 使用字符串拼接
import os
configPath = "RawAssets/config/app_config.json"
if os.path.exists(configPath):
    pass
```

### 路径规范

- **配置路径**: 相对于项目根目录
- **用户数据**: 使用 `%LOCALAPPDATA%/3DGenStudio/`
- **临时文件**: 使用 `tempfile.mkdtemp()`

---

## 日志

### 使用 logging 模块

```python
import logging

logger = logging.getLogger(__name__)

# 不同级别
logger.debug("Detailed debug info")
logger.info("Download started")
logger.warning("Config file missing, using defaults")
logger.error("Download failed", exc_info=True)
logger.critical("Fatal error")
```

### 日志配置

```python
import logging

def setupLogging(logFile: Optional[Path] = None) -> None:
    handlers = [logging.StreamHandler()]
    if logFile:
        handlers.append(logging.FileHandler(logFile, encoding='utf-8'))

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=handlers
    )
```

---

## 配置管理

### 统一配置入口

```python
# shared/app_config.py
from pathlib import Path
from typing import Optional
import json

class AppConfig:
    _instance: Optional['AppConfig'] = None

    def __init__(self, configPath: Path):
        with open(configPath, 'r', encoding='utf-8') as f:
            self._data = json.load(f)

    @classmethod
    def getInstance(cls) -> 'AppConfig':
        if cls._instance is None:
            raise RuntimeError("AppConfig not initialized")
        return cls._instance

    @classmethod
    def initialize(cls, configPath: Path) -> None:
        cls._instance = cls(configPath)

    @property
    def modelsDir(self) -> Path:
        return Path(self._data.get("modelsDir", "D:/3DGenStudio/models"))

    @property
    def outputDir(self) -> Path:
        return Path(self._data.get("outputDir", "D:/3DGenStudio/outputs"))
```

### 使用方式

```python
# main.py
from shared.app_config import AppConfig

AppConfig.initialize(Path("RawAssets/config/app_config.json"))

# 其他模块
from shared.app_config import AppConfig

config = AppConfig.getInstance()
modelsDir = config.modelsDir
```

---

## 测试

### 单元测试

```python
import unittest
from pathlib import Path
from models.model_catalog import ModelCatalog

class TestModelCatalog(unittest.TestCase):
    def setUp(self):
        self.catalogPath = Path("test_data/model_catalog.json")
        self.catalog = ModelCatalog.load(self.catalogPath)

    def test_load_catalog(self):
        self.assertIsNotNone(self.catalog)
        self.assertGreater(len(self.catalog.models), 0)

    def test_find_model(self):
        model = self.catalog.findById("ds3d_sd15")
        self.assertIsNotNone(model)
        self.assertEqual(model.displayName, "Stable Diffusion 1.5")
```

### Mock 测试

```python
from unittest.mock import Mock, patch

def test_download_with_mock():
    mockWorker = Mock()
    mockWorker.start.return_value = None

    controller = ModelHubController()
    controller._worker = mockWorker

    controller.startDownload("ds3d_sd15")
    mockWorker.start.assert_called_once()
```

---

## 性能优化

### 避免 UI 阻塞

```python
# ✅ 正确 - 重任务在后台线程
def onDownloadClicked(self):
    self.worker = DownloaderWorker(repoId, localDir)
    self.worker.progressChanged.connect(self._updateProgress)
    self.worker.start()

# ❌ 错误 - 阻塞 UI 线程
def onDownloadClicked(self):
    for i in range(1000):
        time.sleep(0.01)  # UI 冻结！
        self.progressBar.setValue(i)
```

### 节流保存

```python
from PyQt6.QtCore import QTimer

class StateStore:
    def __init__(self):
        self._saveTimer = QTimer()
        self._saveTimer.setSingleShot(True)
        self._saveTimer.timeout.connect(self._doSave)

    def requestSave(self) -> None:
        """节流保存（800ms 内只保存一次）"""
        self._saveTimer.start(800)

    def _doSave(self) -> None:
        # 实际保存逻辑
        with open(self.statePath, 'w', encoding='utf-8') as f:
            json.dump(self._state, f, indent=2)
```

---

## 代码审查清单

提交代码前检查：

- [ ] 所有函数有类型注解
- [ ] 使用 ViewModel 而非直接传递 Model
- [ ] 重任务在后台线程（QThread/QProcess）
- [ ] 错误处理完善（配置缺失、网络错误）
- [ ] 使用 `pathlib.Path` 处理路径
- [ ] 日志记录关键操作
- [ ] Signal/Slot 命名规范
- [ ] 无硬编码样式（使用 QSS）
- [ ] 无 UI 线程阻塞操作

---

## 参考

- [CLAUDE_CONTEXT.md](CLAUDE_CONTEXT.md) - 项目上下文
- [CONSTRAINTS.md](CONSTRAINTS.md) - 关键约束
- [PEP 8](https://peps.python.org/pep-0008/) - Python 代码风格
- [PyQt6 文档](https://www.riverbankcomputing.com/static/Docs/PyQt6/)
