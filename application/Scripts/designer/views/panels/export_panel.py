from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QPushButton,
)

from designer.views.widgets.preset_combo import PresetCombo


class ExportPanel(QWidget):
    """Export options panel for mesh remeshing and export configuration.

    This panel is displayed in the left panel after generation completes,
    replacing the input panel via QStackedWidget.

    Features:
    - Preset selection (Story 4.5)
    - Remesh type selection
    - Parameter controls
    - Export button
    - Completion status bar (Story 4.4)
    """

    # Signals
    exportRequested = pyqtSignal(dict)  # Export config dict
    regenerateRequested = pyqtSignal()  # Back to input panel
    openFolderRequested = pyqtSignal(Path)  # Open folder in file explorer

    # Preset definitions (shared with PresetCombo)
    PRESETS = PresetCombo.PRESETS

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._current_preset = "高质量四边面"
        self._is_custom = False
        self._last_export_path: Optional[Path] = None
        self._is_exporting: bool = False
        self._buildUi()

    def _buildUi(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # Title
        title = QLabel("导出选项", self)
        title_font = QFont()
        title_font.setPointSize(12)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        # Preset selector (Story 4.5)
        preset_frame = self._buildPresetFrame()
        layout.addWidget(preset_frame)

        # Remesh type selection
        remesh_group = self._buildRemeshTypeGroup()
        layout.addWidget(remesh_group)

        # Parameter controls
        params_frame = self._buildParamsFrame()
        layout.addWidget(params_frame)

        # Export button
        self._export_btn = QPushButton("导出模型", self)
        self._export_btn.setObjectName("exportButton")
        layout.addWidget(self._export_btn)

        # Regenerate button
        self._regen_btn = QPushButton("重新生成", self)
        self._regen_btn.setObjectName("regenerateButton")
        layout.addWidget(self._regen_btn)

        # Completion status (Story 4.4, hidden initially)
        self._completion_frame = self._buildCompletionFrame()
        self._completion_frame.setVisible(False)
        layout.addWidget(self._completion_frame)

        layout.addStretch(1)

        # Connect signals
        self._export_btn.clicked.connect(self._onExportClicked)
        self._regen_btn.clicked.connect(self._onRegenerateClicked)

    def setExporting(self, exporting: bool) -> None:
        """Set the exporting state to update UI accordingly.

        Args:
            exporting: True if export is in progress, False otherwise.
        """
        self._is_exporting = exporting
        self._export_btn.setEnabled(not exporting)
        self._export_btn.setText("导出中…" if exporting else "导出模型")
        # Also disable parameter controls during export
        self._vertex_spin.setEnabled(not exporting)
        self._smooth_spin.setEnabled(not exporting)
        self._smooth_slider.setEnabled(not exporting)
        self._crease_spin.setEnabled(not exporting)
        self._crease_slider.setEnabled(not exporting)
        self._remesh_none.setEnabled(not exporting)
        self._remesh_triangle.setEnabled(not exporting)
        self._remesh_quad.setEnabled(not exporting)
        self._preset_combo.setEnabled(not exporting)

    def _buildPresetFrame(self) -> QFrame:
        """Build preset selector frame (Story 4.5)."""
        frame = QFrame(self)
        frame.setObjectName("presetFrame")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        label = QLabel("预设：", frame)
        layout.addWidget(label)

        self._preset_combo = PresetCombo(frame)
        self._preset_combo.presetSelected.connect(self._onPresetSelected)
        layout.addWidget(self._preset_combo, 1)

        return frame

    def _onPresetSelected(self, preset_name: str, config: dict) -> None:
        """Handle preset selection (Story 4.5)."""
        self._current_preset = preset_name
        self._is_custom = False

        # Apply preset configuration to controls
        self._applyPresetConfig(config)

    def _applyPresetConfig(self, config: dict) -> None:
        """Apply preset configuration to UI controls.

        Args:
            config: Preset configuration dictionary.
        """
        # Block signals to prevent _markCustom from being triggered
        self._vertex_spin.blockSignals(True)
        self._smooth_spin.blockSignals(True)
        self._smooth_slider.blockSignals(True)
        self._crease_spin.blockSignals(True)
        self._crease_slider.blockSignals(True)
        self._remesh_group.blockSignals(True)

        try:
            # Set remesh type
            remesh_type = config.get("remesh_type", "quad")
            if remesh_type == "none":
                self._remesh_none.setChecked(True)
            elif remesh_type == "triangle":
                self._remesh_triangle.setChecked(True)
            else:
                self._remesh_quad.setChecked(True)

            # Set parameters
            self._vertex_spin.setValue(config.get("vertex_count", 5000))
            self._smooth_spin.setValue(config.get("smooth_iter", 2))
            self._smooth_slider.setValue(config.get("smooth_iter", 2))
            self._crease_spin.setValue(config.get("crease_angle", -1))
            self._crease_slider.setValue(config.get("crease_angle", -1))

            # Update crease angle enabled state
            self._onRemeshTypeChanged()
        finally:
            # Restore signals
            self._vertex_spin.blockSignals(False)
            self._smooth_spin.blockSignals(False)
            self._smooth_slider.blockSignals(False)
            self._crease_spin.blockSignals(False)
            self._crease_slider.blockSignals(False)
            self._remesh_group.blockSignals(False)

    def _buildRemeshTypeGroup(self) -> QFrame:
        frame = QFrame(self)
        frame.setObjectName("remeshTypeFrame")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        label = QLabel("重网格化类型", frame)
        layout.addWidget(label)

        self._remesh_group = QButtonGroup(frame)
        self._remesh_none = QRadioButton("不处理", frame)
        self._remesh_triangle = QRadioButton("三角面", frame)
        self._remesh_quad = QRadioButton("四边面", frame)

        self._remesh_group.addButton(self._remesh_none, 0)
        self._remesh_group.addButton(self._remesh_triangle, 1)
        self._remesh_group.addButton(self._remesh_quad, 2)

        # Default selection
        self._remesh_quad.setChecked(True)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self._remesh_none)
        btn_layout.addWidget(self._remesh_triangle)
        btn_layout.addWidget(self._remesh_quad)
        layout.addLayout(btn_layout)

        # Connect to update params state
        self._remesh_group.buttonClicked.connect(self._onRemeshTypeChanged)

        return frame

    def _buildParamsFrame(self) -> QFrame:
        frame = QFrame(self)
        frame.setObjectName("paramsFrame")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Vertex count
        vertex_row = QHBoxLayout()
        vertex_label = QLabel("目标顶点数", frame)
        vertex_label.setToolTip("-1 表示保持原始顶点数")
        self._vertex_spin = QSpinBox(frame)
        self._vertex_spin.setRange(-1, 100000)
        self._vertex_spin.setValue(5000)
        self._vertex_spin.setSingleStep(1000)
        self._vertex_spin.setToolTip("-1 表示保持原始顶点数")
        vertex_row.addWidget(vertex_label)
        vertex_row.addStretch(1)
        vertex_row.addWidget(self._vertex_spin)
        layout.addLayout(vertex_row)

        # Smooth iterations
        smooth_row = QHBoxLayout()
        smooth_label = QLabel("平滑迭代次数", frame)
        self._smooth_slider = QSlider(Qt.Orientation.Horizontal, frame)
        self._smooth_slider.setRange(0, 10)
        self._smooth_slider.setValue(2)
        self._smooth_spin = QSpinBox(frame)
        self._smooth_spin.setRange(0, 10)
        self._smooth_spin.setValue(2)
        self._smooth_slider.valueChanged.connect(self._smooth_spin.setValue)
        self._smooth_spin.valueChanged.connect(self._smooth_slider.setValue)
        smooth_row.addWidget(smooth_label)
        smooth_row.addWidget(self._smooth_slider, 1)
        smooth_row.addWidget(self._smooth_spin)
        layout.addLayout(smooth_row)

        # Crease angle (for quad remesh only)
        crease_row = QHBoxLayout()
        crease_label = QLabel("折痕角度", frame)
        crease_label.setToolTip("用于特征保留，-1 表示自动检测")
        self._crease_slider = QSlider(Qt.Orientation.Horizontal, frame)
        self._crease_slider.setRange(-1, 180)
        self._crease_slider.setValue(-1)
        self._crease_spin = QSpinBox(frame)
        self._crease_spin.setRange(-1, 180)
        self._crease_spin.setValue(-1)
        self._crease_spin.setToolTip("-1 表示自动检测")
        self._crease_slider.valueChanged.connect(self._crease_spin.setValue)
        self._crease_spin.valueChanged.connect(self._crease_slider.setValue)
        crease_row.addWidget(crease_label)
        crease_row.addWidget(self._crease_slider, 1)
        crease_row.addWidget(self._crease_spin)
        layout.addLayout(crease_row)

        # Connect parameter changes
        self._vertex_spin.valueChanged.connect(self._onParamChanged)
        self._smooth_spin.valueChanged.connect(self._onParamChanged)
        self._crease_spin.valueChanged.connect(self._onParamChanged)

        return frame

    def _buildCompletionFrame(self) -> QFrame:
        """Build completion status frame (Story 4.4)."""
        frame = QFrame(self)
        frame.setObjectName("completionFrame")
        frame.setStyleSheet("""
            #completionFrame {
                background-color: rgba(76, 175, 80, 30);
                border: 1px solid rgba(76, 175, 80, 100);
                border-radius: 6px;
                padding: 8px;
            }
        """)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        # Success header
        header_row = QHBoxLayout()
        self._success_label = QLabel("✓ 导出完成！", frame)
        self._success_label.setObjectName("successLabel")
        self._success_label.setStyleSheet("color: #4CAF50; font-weight: bold;")
        header_row.addWidget(self._success_label, 1)
        layout.addLayout(header_row)

        # File path
        self._path_label = QLabel("", frame)
        self._path_label.setWordWrap(True)
        self._path_label.setStyleSheet("color: #888; font-size: 11px;")
        self._path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self._path_label)

        # Action buttons row
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self._open_folder_btn = QPushButton("打开文件夹", frame)
        self._open_folder_btn.setToolTip("在文件资源管理器中打开导出目录")
        btn_row.addWidget(self._open_folder_btn)

        self._reexport_btn = QPushButton("调整参数重新导出", frame)
        self._reexport_btn.setToolTip("保持当前模型，修改参数后再次导出")
        btn_row.addWidget(self._reexport_btn, 1)

        layout.addLayout(btn_row)

        # Regenerate button (separate row, more prominent)
        self._regenerate_btn2 = QPushButton("重新生成", frame)
        self._regenerate_btn2.setToolTip("回到输入面板，重新开始整个流程")
        self._regenerate_btn2.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #f44336;
                border: 1px solid #f44336;
                padding: 6px 12px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: rgba(244, 67, 54, 30);
            }
        """)
        layout.addWidget(self._regenerate_btn2)

        # Connect buttons
        self._open_folder_btn.clicked.connect(self._onOpenFolder)
        self._reexport_btn.clicked.connect(self._onReexport)
        self._regenerate_btn2.clicked.connect(self._onRegenerateClicked)

        return frame

    def _onRemeshTypeChanged(self) -> None:
        """Handle remesh type change."""
        self._markCustom()
        # Enable/disable crease angle based on quad selection
        is_quad = self._remesh_quad.isChecked()
        self._crease_slider.setEnabled(is_quad)
        self._crease_spin.setEnabled(is_quad)

    def _onParamChanged(self) -> None:
        """Handle parameter change."""
        self._markCustom()

    def _markCustom(self) -> None:
        """Mark current settings as custom and update preset combo (Story 4.5)."""
        if not self._is_custom:
            self._is_custom = True
            self._current_preset = "自定义"
            # Update preset combo to show "自定义"
            self._preset_combo.setToCustom()

    def _onExportClicked(self) -> None:
        """Emit export request with current config."""
        config = self.getExportConfig()
        self.exportRequested.emit(config)

    def _onRegenerateClicked(self) -> None:
        """Request to go back to input panel."""
        self.regenerateRequested.emit()

    def _onOpenFolder(self) -> None:
        """Open the export folder in file explorer."""
        import subprocess
        import sys

        path = self._last_export_path
        if path and path.exists():
            if sys.platform == "win32":
                subprocess.run(["explorer", str(path.parent)], check=False)
            elif sys.platform == "darwin":
                subprocess.run(["open", str(path.parent)], check=False)
            else:
                subprocess.run(["xdg-open", str(path.parent)], check=False)

    def _onReexport(self) -> None:
        """Hide completion frame and allow re-export."""
        self._completion_frame.setVisible(False)

    def getExportConfig(self) -> dict:
        """Get current export configuration as a dictionary."""
        remesh_type = "none"
        if self._remesh_triangle.isChecked():
            remesh_type = "triangle"
        elif self._remesh_quad.isChecked():
            remesh_type = "quad"

        return {
            "remesh_type": remesh_type,
            "remesh_vertex_count": self._vertex_spin.value(),
            "remesh_smooth_iter": self._smooth_spin.value(),
            "remesh_crease_angle": float(self._crease_spin.value()),
            "remesh_align_to_boundaries": False,
        }

    def setExportConfig(self, config: dict) -> None:
        """Set export configuration from a dictionary."""
        remesh_type = config.get("remesh_type", "quad")
        if remesh_type == "none":
            self._remesh_none.setChecked(True)
        elif remesh_type == "triangle":
            self._remesh_triangle.setChecked(True)
        else:
            self._remesh_quad.setChecked(True)

        self._vertex_spin.setValue(config.get("remesh_vertex_count", 5000))
        self._smooth_spin.setValue(config.get("remesh_smooth_iter", 2))
        self._crease_spin.setValue(int(config.get("remesh_crease_angle", -1)))

        self._onRemeshTypeChanged()

    def showCompletion(self, export_path: Optional[Path]) -> None:
        """Show completion status after successful export."""
        self._last_export_path = export_path
        if export_path:
            self._path_label.setText(f"文件保存至：{export_path}")
        else:
            self._path_label.setText("")
        self._completion_frame.setVisible(True)

    def reset(self) -> None:
        """Reset panel to default state."""
        default_preset = self.PRESETS.get("高质量四边面", {})
        if default_preset:
            self._applyPresetConfig(default_preset)
        self._is_custom = False
        self._current_preset = "高质量四边面"
        self._preset_combo.setPresetByName("高质量四边面")
        self._completion_frame.setVisible(False)
        self._last_export_path = None
