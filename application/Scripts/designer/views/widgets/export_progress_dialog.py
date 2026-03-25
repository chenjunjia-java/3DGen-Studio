from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class ExportProgressDialog(QDialog):
    """Progress dialog shown during mesh export.

    Displays progress bar with percentage and stage status text.
    Supports cancellation via cancel button.

    Signals:
        cancelled: Emitted when user clicks cancel button.
    """

    cancelled = pyqtSignal()

    # Export stages with display names
    STAGES = [
        ("preprocess", "预处理"),
        ("remesh", "重网格化"),
        ("uv_unwrap", "UV 展开"),
        ("texture_bake", "纹理烘焙"),
        ("write_file", "写入文件"),
    ]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._current_stage_index = 0
        self._buildUi()

    def _buildUi(self) -> None:
        self.setWindowTitle("正在导出模型…")
        self.setMinimumWidth(400)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.CustomizeWindowHint
        )
        # Remove close button from title bar
        self.setWindowModality(Qt.WindowModality.ApplicationModal)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.setSpacing(16)

        # Title label
        self._title_label = QLabel("正在导出模型…", self)
        title_font = QFont()
        title_font.setPointSize(12)
        title_font.setBold(True)
        self._title_label.setFont(title_font)
        layout.addWidget(self._title_label)

        # Stage label
        self._stage_label = QLabel("准备中…", self)
        self._stage_label.setStyleSheet("color: #888;")
        layout.addWidget(self._stage_label)

        # Progress bar
        self._progress_bar = QProgressBar(self)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("%p%")
        self._progress_bar.setMinimumHeight(24)
        layout.addWidget(self._progress_bar)

        # Status detail label
        self._status_label = QLabel("", self)
        self._status_label.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(self._status_label)

        # Button row
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)
        self._cancel_btn = QPushButton("取消", self)
        self._cancel_btn.setFixedWidth(80)
        btn_layout.addWidget(self._cancel_btn)
        layout.addLayout(btn_layout)

        # Connect signals
        self._cancel_btn.clicked.connect(self._onCancel)

    def _onCancel(self) -> None:
        """Handle cancel button click."""
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setText("取消中…")
        self._stage_label.setText("正在取消…")
        self.cancelled.emit()

    def setProgress(self, current: int, total: int) -> None:
        """Update progress bar.

        Args:
            current: Current progress value.
            total: Total progress value.
        """
        if total > 0:
            pct = max(0, min(100, int(current * 100 / total)))
            self._progress_bar.setValue(pct)

    def setStage(self, stage_id: str, message: str = "") -> None:
        """Set current export stage.

        Args:
            stage_id: Stage identifier (preprocess, remesh, uv_unwrap, texture_bake, write_file).
            message: Optional additional message to display.
        """
        # Find stage index
        stage_name = stage_id
        for i, (sid, sname) in enumerate(self.STAGES):
            if sid == stage_id:
                self._current_stage_index = i
                stage_name = sname
                break

        self._stage_label.setText(f"当前阶段：{stage_name}")
        if message:
            self._status_label.setText(message)
        else:
            self._status_label.setText("")

    def setMessage(self, message: str) -> None:
        """Set status detail message.

        Args:
            message: Status message to display.
        """
        self._status_label.setText(message)

    def setComplete(self) -> None:
        """Mark export as complete."""
        self._progress_bar.setValue(100)
        self._stage_label.setText("导出完成！")
        self._status_label.setText("")
        self._cancel_btn.setEnabled(False)

    def setError(self, error_message: str) -> None:
        """Mark export as failed with error.

        Args:
            error_message: Error message to display.
        """
        self._stage_label.setText("导出失败")
        self._stage_label.setStyleSheet("color: #f44336;")
        self._status_label.setText(error_message)
        self._cancel_btn.setText("关闭")
        self._cancel_btn.setEnabled(True)

    def setCancelled(self) -> None:
        """Mark export as cancelled."""
        self._stage_label.setText("已取消")
        self._stage_label.setStyleSheet("color: #ff9800;")
        self._status_label.setText("导出已取消")
        self._cancel_btn.setText("关闭")
        self._cancel_btn.setEnabled(True)
