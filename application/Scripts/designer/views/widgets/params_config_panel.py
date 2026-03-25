from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


class ParamsConfigPanel(QWidget):
    """Parameter configuration panel for model generation settings.

    This panel provides UI controls for adjusting guidance scales, timestep ranges,
    and resolution settings for the DS3D generation process.
    """

    # Signals
    guidance2dScaleChanged = pyqtSignal(float)
    guidance3dScaleChanged = pyqtSignal(float)
    minStepPercentChanged = pyqtSignal(float)
    maxStepPercentChanged = pyqtSignal(float)
    resolutionChanged = pyqtSignal(int, int)  # height, width
    guidanceTypeChanged = pyqtSignal(str)  # "sds" or "vsd"
    maxStepChanged = pyqtSignal(int)  # training iterations

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._buildUi()

    def _buildUi(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Guidance type selection (SDS/VSD)
        group_type = self._buildGuidanceTypeGroup()
        layout.addWidget(group_type)

        # 2D Guidance group
        group_2d = self._buildGuidance2dGroup()
        layout.addWidget(group_2d)

        # 3D Guidance group
        group_3d = self._buildGuidance3dGroup()
        layout.addWidget(group_3d)

        # Resolution group
        group_res = self._buildResolutionGroup()
        layout.addWidget(group_res)

        # Training iterations group
        group_step = self._buildMaxStepGroup()
        layout.addWidget(group_step)

    def _buildGuidanceTypeGroup(self) -> QGroupBox:
        """Build guidance type selection group (SDS/VSD)."""
        group = QGroupBox("引导类型", self)
        layout = QHBoxLayout(group)
        layout.setSpacing(10)

        label = QLabel("算法模式", group)
        self._guidance_type_combo = QComboBox(group)
        self._guidance_type_combo.addItem("SDS (标准)", "sds")
        self._guidance_type_combo.addItem("VSD (高质量)", "vsd")
        self._guidance_type_combo.setCurrentIndex(0)  # Default: SDS
        self._guidance_type_combo.currentIndexChanged.connect(self._onGuidanceTypeChanged)

        layout.addWidget(label)
        layout.addWidget(self._guidance_type_combo, 1)

        return group

    def _buildGuidance2dGroup(self) -> QGroupBox:
        group = QGroupBox("2D 引导参数", self)
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        # Guidance scale (0.1 - 10.0)
        scale_row = QHBoxLayout()
        scale_label = QLabel("引导强度", group)
        self._guidance2d_slider = QSlider(Qt.Orientation.Horizontal, group)
        self._guidance2d_slider.setRange(1, 100)  # 0.1 * 10 to 10.0 * 10
        self._guidance2d_slider.setValue(10)  # Default 1.0
        self._guidance2d_spin = QSpinBox(group)
        self._guidance2d_spin.setRange(1, 100)
        self._guidance2d_spin.setValue(10)
        self._guidance2d_spin.setSingleStep(1)
        self._guidance2d_spin.setSuffix(" (×0.1)")

        self._guidance2d_slider.valueChanged.connect(
            lambda v: self._onGuidance2dChanged(v)
        )
        self._guidance2d_spin.valueChanged.connect(
            lambda v: self._onGuidance2dChanged(v)
        )

        scale_row.addWidget(scale_label)
        scale_row.addWidget(self._guidance2d_slider, 1)
        scale_row.addWidget(self._guidance2d_spin)
        layout.addLayout(scale_row)

        # Min step percent (0.0 - 1.0)
        min_row = QHBoxLayout()
        min_label = QLabel("最小时间步", group)
        self._min_step_slider = QSlider(Qt.Orientation.Horizontal, group)
        self._min_step_slider.setRange(0, 100)  # 0.0 to 1.0
        self._min_step_slider.setValue(20)  # Default 0.2
        self._min_step_spin = QSpinBox(group)
        self._min_step_spin.setRange(0, 100)
        self._min_step_spin.setValue(20)
        self._min_step_spin.setSingleStep(5)
        self._min_step_spin.setSuffix("%")

        self._min_step_slider.valueChanged.connect(
            lambda v: self._onMinStepChanged(v)
        )
        self._min_step_spin.valueChanged.connect(
            lambda v: self._onMinStepChanged(v)
        )

        min_row.addWidget(min_label)
        min_row.addWidget(self._min_step_slider, 1)
        min_row.addWidget(self._min_step_spin)
        layout.addLayout(min_row)

        # Max step percent (0.0 - 1.0)
        max_row = QHBoxLayout()
        max_label = QLabel("最大时间步", group)
        self._max_step_slider = QSlider(Qt.Orientation.Horizontal, group)
        self._max_step_slider.setRange(0, 100)  # 0.0 to 1.0
        self._max_step_slider.setValue(60)  # Default 0.6
        self._max_step_spin = QSpinBox(group)
        self._max_step_spin.setRange(0, 100)
        self._max_step_spin.setValue(60)
        self._max_step_spin.setSingleStep(5)
        self._max_step_spin.setSuffix("%")

        self._max_step_slider.valueChanged.connect(
            lambda v: self._onMaxStepChanged(v)
        )
        self._max_step_spin.valueChanged.connect(
            lambda v: self._onMaxStepChanged(v)
        )

        max_row.addWidget(max_label)
        max_row.addWidget(self._max_step_slider, 1)
        max_row.addWidget(self._max_step_spin)
        layout.addLayout(max_row)

        return group

    def _buildGuidance3dGroup(self) -> QGroupBox:
        group = QGroupBox("3D 引导参数", self)
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        # 3D Guidance scale (0.1 - 5.0)
        scale_row = QHBoxLayout()
        scale_label = QLabel("引导强度", group)
        self._guidance3d_slider = QSlider(Qt.Orientation.Horizontal, group)
        self._guidance3d_slider.setRange(1, 50)  # 0.1 * 10 to 5.0 * 10
        self._guidance3d_slider.setValue(5)  # Default 0.5
        self._guidance3d_spin = QSpinBox(group)
        self._guidance3d_spin.setRange(1, 50)
        self._guidance3d_spin.setValue(5)
        self._guidance3d_spin.setSingleStep(1)
        self._guidance3d_spin.setSuffix(" (×0.1)")

        self._guidance3d_slider.valueChanged.connect(
            lambda v: self._onGuidance3dChanged(v)
        )
        self._guidance3d_spin.valueChanged.connect(
            lambda v: self._onGuidance3dChanged(v)
        )

        scale_row.addWidget(scale_label)
        scale_row.addWidget(self._guidance3d_slider, 1)
        scale_row.addWidget(self._guidance3d_spin)
        layout.addLayout(scale_row)

        return group

    def _buildResolutionGroup(self) -> QGroupBox:
        group = QGroupBox("分辨率设置", self)
        layout = QHBoxLayout(group)
        layout.setSpacing(10)

        label = QLabel("分辨率", group)
        self._resolution_combo = QComboBox(group)
        self._resolution_combo.addItems(["64", "128", "256"])
        self._resolution_combo.setCurrentText("64")
        self._resolution_combo.currentTextChanged.connect(self._onResolutionChanged)

        layout.addWidget(label)
        layout.addWidget(self._resolution_combo, 1)

        return group

    def _buildMaxStepGroup(self) -> QGroupBox:
        """Build training iterations configuration group."""
        group = QGroupBox("训练轮次", self)
        layout = QHBoxLayout(group)
        layout.setSpacing(10)

        label = QLabel("迭代次数", group)
        self._training_step_spin = QSpinBox(group)
        self._training_step_spin.setRange(100, 10000)
        self._training_step_spin.setValue(1000)
        self._training_step_spin.setSingleStep(100)
        self._training_step_spin.setSuffix(" 步")
        self._training_step_spin.valueChanged.connect(self._onTrainingStepChanged)

        layout.addWidget(label)
        layout.addWidget(self._training_step_spin, 1)

        return group

    # ---------- Signal handlers ----------
    def _onGuidanceTypeChanged(self, index: int) -> None:
        """Handle guidance type change."""
        guidance_type = self._guidance_type_combo.currentData()
        if guidance_type:
            self.guidanceTypeChanged.emit(str(guidance_type))

    def _onGuidance2dChanged(self, value: int) -> None:
        """Handle 2D guidance scale change."""
        self._guidance2d_slider.blockSignals(True)
        self._guidance2d_spin.blockSignals(True)
        self._guidance2d_slider.setValue(value)
        self._guidance2d_spin.setValue(value)
        self._guidance2d_slider.blockSignals(False)
        self._guidance2d_spin.blockSignals(False)
        self.guidance2dScaleChanged.emit(float(value) * 0.1)

    def _onGuidance3dChanged(self, value: int) -> None:
        """Handle 3D guidance scale change."""
        self._guidance3d_slider.blockSignals(True)
        self._guidance3d_spin.blockSignals(True)
        self._guidance3d_slider.setValue(value)
        self._guidance3d_spin.setValue(value)
        self._guidance3d_slider.blockSignals(False)
        self._guidance3d_spin.blockSignals(False)
        self.guidance3dScaleChanged.emit(float(value) * 0.1)

    def _onMinStepChanged(self, value: int) -> None:
        """Handle min step percent change."""
        self._min_step_slider.blockSignals(True)
        self._min_step_spin.blockSignals(True)
        self._min_step_slider.setValue(value)
        self._min_step_spin.setValue(value)
        self._min_step_slider.blockSignals(False)
        self._min_step_spin.blockSignals(False)
        self.minStepPercentChanged.emit(float(value) / 100.0)

    def _onMaxStepChanged(self, value: int) -> None:
        """Handle max step percent change."""
        self._max_step_slider.blockSignals(True)
        self._max_step_spin.blockSignals(True)
        self._max_step_slider.setValue(value)
        self._max_step_spin.setValue(value)
        self._max_step_slider.blockSignals(False)
        self._max_step_spin.blockSignals(False)
        self.maxStepPercentChanged.emit(float(value) / 100.0)

    def _onResolutionChanged(self, text: str) -> None:
        """Handle resolution change."""
        try:
            res = int(text)
            self.resolutionChanged.emit(res, res)
        except ValueError:
            pass

    def _onTrainingStepChanged(self, value: int) -> None:
        """Handle training step change."""
        self.maxStepChanged.emit(int(value))

    # ---------- Public API ----------
    def setGuidanceType(self, guidance_type: str) -> None:
        """Set guidance type programmatically."""
        index = self._guidance_type_combo.findData(guidance_type)
        if index >= 0:
            self._guidance_type_combo.blockSignals(True)
            self._guidance_type_combo.setCurrentIndex(index)
            self._guidance_type_combo.blockSignals(False)

    def guidanceType(self) -> str:
        """Get current guidance type."""
        return str(self._guidance_type_combo.currentData() or "sds")

    def setMaxStep(self, max_step: int) -> None:
        """Set max step programmatically."""
        self._training_step_spin.blockSignals(True)
        self._training_step_spin.setValue(int(max_step))
        self._training_step_spin.blockSignals(False)

    def maxStep(self) -> int:
        """Get current max step value."""
        return int(self._training_step_spin.value())

    def setValues(
        self,
        guidance2d_scale: float,
        guidance3d_scale: float,
        min_step_percent: float,
        max_step_percent: float,
        resolution: int,
        max_step: int = 1000,
    ) -> None:
        """Set all parameter values programmatically."""
        self._guidance2d_slider.blockSignals(True)
        self._guidance2d_spin.blockSignals(True)
        self._guidance2d_slider.setValue(int(guidance2d_scale * 10))
        self._guidance2d_spin.setValue(int(guidance2d_scale * 10))
        self._guidance2d_slider.blockSignals(False)
        self._guidance2d_spin.blockSignals(False)

        self._guidance3d_slider.blockSignals(True)
        self._guidance3d_spin.blockSignals(True)
        self._guidance3d_slider.setValue(int(guidance3d_scale * 10))
        self._guidance3d_spin.setValue(int(guidance3d_scale * 10))
        self._guidance3d_slider.blockSignals(False)
        self._guidance3d_spin.blockSignals(False)

        self._min_step_slider.blockSignals(True)
        self._min_step_spin.blockSignals(True)
        self._min_step_slider.setValue(int(min_step_percent * 100))
        self._min_step_spin.setValue(int(min_step_percent * 100))
        self._min_step_slider.blockSignals(False)
        self._min_step_spin.blockSignals(False)

        self._max_step_slider.blockSignals(True)
        self._max_step_spin.blockSignals(True)
        self._max_step_slider.setValue(int(max_step_percent * 100))
        self._max_step_spin.setValue(int(max_step_percent * 100))
        self._max_step_slider.blockSignals(False)
        self._max_step_spin.blockSignals(False)

        self._resolution_combo.blockSignals(True)
        self._resolution_combo.setCurrentText(str(resolution))
        self._resolution_combo.blockSignals(False)

        self._training_step_spin.blockSignals(True)
        self._training_step_spin.setValue(int(max_step))
        self._training_step_spin.blockSignals(False)

        # setValues 全程 block 了子控件信号，需一次性同步到 Controller
        self._emitProgrammaticParamSync()

    def _emitProgrammaticParamSync(self) -> None:
        """Emit param signals from current widget values (after programmatic setValues)."""
        self.guidance2dScaleChanged.emit(float(self._guidance2d_slider.value()) * 0.1)
        self.guidance3dScaleChanged.emit(float(self._guidance3d_slider.value()) * 0.1)
        self.minStepPercentChanged.emit(float(self._min_step_slider.value()) / 100.0)
        self.maxStepPercentChanged.emit(float(self._max_step_slider.value()) / 100.0)
        self._onResolutionChanged(self._resolution_combo.currentText())
        self.maxStepChanged.emit(int(self._training_step_spin.value()))
        gt = self._guidance_type_combo.currentData()
        if gt:
            self.guidanceTypeChanged.emit(str(gt))

    def setEnabled(self, enabled: bool) -> None:
        """Enable or disable all controls in the panel."""
        super().setEnabled(enabled)
        self._guidance_type_combo.setEnabled(enabled)
        self._guidance2d_slider.setEnabled(enabled)
        self._guidance2d_spin.setEnabled(enabled)
        self._min_step_slider.setEnabled(enabled)
        self._min_step_spin.setEnabled(enabled)
        self._max_step_slider.setEnabled(enabled)
        self._max_step_spin.setEnabled(enabled)
        self._guidance3d_slider.setEnabled(enabled)
        self._guidance3d_spin.setEnabled(enabled)
        self._resolution_combo.setEnabled(enabled)
        self._training_step_spin.setEnabled(enabled)
