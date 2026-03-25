"""Settings dialog for Model Hub configuration."""

from __future__ import annotations

import os
from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from shared.app_config import AppConfig, AppConfigStore


class PathConfigRow(QFrame):
    """A row widget for path configuration: label + input + browse button."""

    pathChanged = pyqtSignal(str)

    def __init__(
        self,
        label: str,
        path: Path,
        parent: QWidget | None = None,
        placeholder: str = "",
    ) -> None:
        super().__init__(parent)
        self.setObjectName("pathConfigRow")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(12)

        # Label
        self._label = QLabel(label)
        self._label.setObjectName("pathLabel")
        self._label.setFixedWidth(140)

        # Input (read-only)
        self._input = QLineEdit()
        self._input.setObjectName("pathInput")
        self._input.setText(str(path))
        self._input.setReadOnly(True)
        self._input.setPlaceholderText(placeholder)

        # Browse button
        self._browse_btn = QPushButton("浏览...")
        self._browse_btn.setObjectName("browseButton")
        self._browse_btn.setFixedWidth(80)
        self._browse_btn.clicked.connect(self._onBrowse)

        layout.addWidget(self._label)
        layout.addWidget(self._input, 1)
        layout.addWidget(self._browse_btn)

    def path(self) -> Path:
        return Path(self._input.text())

    def setPath(self, path: Path) -> None:
        self._input.setText(str(path))
        self.pathChanged.emit(str(path))

    def setValid(self, valid: bool) -> None:
        if valid:
            self._input.setStyleSheet("")
        else:
            self._input.setStyleSheet("border: 1px solid #ef4444;")

    def _onBrowse(self) -> None:
        current = self._input.text()
        start_dir = current if Path(current).exists() else str(Path.home())

        folder = QFileDialog.getExistingDirectory(
            self,
            "选择文件夹",
            start_dir,
            QFileDialog.Option.ShowDirsOnly,
        )
        if folder:
            self._input.setText(folder)
            self.pathChanged.emit(folder)


class SettingsDialog(QDialog):
    """Settings dialog for configuring application paths and preferences."""

    # Signal emitted when configuration is saved
    configSaved = pyqtSignal()

    def __init__(self, project_root: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._config_store = AppConfigStore()
        self._original_config = self._config_store.load()
        self._has_valid_paths = True

        self.setWindowTitle("设置")
        self.setMinimumSize(600, 400)
        self.setModal(True)

        # Load window icon
        icon_path = project_root / "application" / "RawAssets" / "Sprites" / "Icons" / "Icon_3DDesigner.png"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self._buildUi()
        self._loadConfig()

    def _buildUi(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(16)

        # Title
        title = QLabel("路径配置")
        title.setObjectName("dialogTitle")
        main_layout.addWidget(title)

        # Scroll area for path configs
        scroll = QScrollArea()
        scroll.setObjectName("settingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0, 0, 8, 0)
        scroll_layout.setSpacing(4)

        # Path configuration rows
        self._cache_dir_row = PathConfigRow(
            label="模型下载路径",
            path=Path(),
            placeholder="模型缓存目录",
        )
        self._cache_dir_row.pathChanged.connect(self._validatePaths)

        self._output_dir_row = PathConfigRow(
            label="3D 模型输出路径",
            path=Path(),
            placeholder="默认: <模型下载路径>/jobs",
        )
        self._output_dir_row.pathChanged.connect(self._validatePaths)

        self._training_dir_row = PathConfigRow(
            label="训练参数保存路径",
            path=Path(),
            placeholder="默认: <模型下载路径>/training",
        )
        self._training_dir_row.pathChanged.connect(self._validatePaths)

        scroll_layout.addWidget(self._cache_dir_row)
        scroll_layout.addWidget(self._output_dir_row)
        scroll_layout.addWidget(self._training_dir_row)
        scroll_layout.addStretch(1)

        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll, 1)

        # Validation message
        self._validation_label = QLabel("")
        self._validation_label.setObjectName("validationLabel")
        self._validation_label.setStyleSheet("color: #ef4444;")
        self._validation_label.setVisible(False)
        main_layout.addWidget(self._validation_label)

        # Bottom buttons
        button_row = QHBoxLayout()
        button_row.addStretch(1)
        button_row.setSpacing(12)

        self._cancel_btn = QPushButton("取消")
        self._cancel_btn.setObjectName("cancelButton")
        self._cancel_btn.setFixedWidth(100)
        self._cancel_btn.clicked.connect(self._onCancel)

        self._save_btn = QPushButton("保存")
        self._save_btn.setObjectName("saveButton")
        self._save_btn.setFixedWidth(100)
        self._save_btn.clicked.connect(self._onSave)

        button_row.addWidget(self._cancel_btn)
        button_row.addWidget(self._save_btn)

        main_layout.addLayout(button_row)

    def _loadConfig(self) -> None:
        """Load configuration into UI."""
        self._cache_dir_row.setPath(self._original_config.cacheDir)
        self._output_dir_row.setPath(self._original_config.effectiveOutputDir)
        self._training_dir_row.setPath(self._original_config.effectiveTrainingSaveDir)
        self._validatePaths()

    def _validatePaths(self) -> None:
        """Validate all path configurations."""
        cache_dir = self._cache_dir_row.path()
        output_dir = self._output_dir_row.path()
        training_dir = self._training_dir_row.path()

        self._has_valid_paths = True
        errors = []

        # Validate cache dir exists and is writable
        if not cache_dir.exists():
            # Will be created, check parent is writable
            parent = cache_dir.parent
            if parent.exists() and not os.access(parent, os.W_OK):
                self._cache_dir_row.setValid(False)
                errors.append("模型下载路径父目录无写入权限")
            else:
                self._cache_dir_row.setValid(True)
        elif not os.access(cache_dir, os.W_OK):
            self._cache_dir_row.setValid(False)
            errors.append("模型下载路径无写入权限")
        else:
            self._cache_dir_row.setValid(True)

        # Validate output dir parent is writable
        if output_dir.exists():
            if not os.access(output_dir, os.W_OK):
                self._output_dir_row.setValid(False)
                errors.append("3D 模型输出路径无写入权限")
            else:
                self._output_dir_row.setValid(True)
        else:
            parent = output_dir.parent
            if parent.exists() and not os.access(parent, os.W_OK):
                self._output_dir_row.setValid(False)
                errors.append("3D 模型输出路径父目录无写入权限")
            else:
                self._output_dir_row.setValid(True)

        # Validate training dir parent is writable
        if training_dir.exists():
            if not os.access(training_dir, os.W_OK):
                self._training_dir_row.setValid(False)
                errors.append("训练参数保存路径无写入权限")
            else:
                self._training_dir_row.setValid(True)
        else:
            parent = training_dir.parent
            if parent.exists() and not os.access(parent, os.W_OK):
                self._training_dir_row.setValid(False)
                errors.append("训练参数保存路径父目录无写入权限")
            else:
                self._training_dir_row.setValid(True)

        if errors:
            self._validation_label.setText(" • ".join(errors))
            self._validation_label.setVisible(True)
            self._has_valid_paths = False
        else:
            self._validation_label.setVisible(False)

        # Update save button state
        self._save_btn.setEnabled(self._has_valid_paths)

    def _onSave(self) -> None:
        """Handle save button click."""
        try:
            cache_dir = self._cache_dir_row.path()
            output_dir = self._output_dir_row.path()
            training_dir = self._training_dir_row.path()

            # Create directories if they don't exist
            cache_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            training_dir.mkdir(parents=True, exist_ok=True)

            # Build new config
            new_config = AppConfig(
                cacheDir=cache_dir,
                outputDir=output_dir if output_dir != cache_dir / "jobs" else None,
                trainingSaveDir=training_dir if training_dir != cache_dir / "training" else None,
            )

            self._config_store.save(new_config)
            self._config_store.applyHuggingFaceEnv(new_config)

            self.configSaved.emit()
            self.accept()

        except Exception as e:
            QMessageBox.warning(self, "保存失败", f"无法保存配置: {e}")

    def _onCancel(self) -> None:
        """Handle cancel button click."""
        self.reject()
