from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
    QPushButton,
)

from designer.views.widgets.image_preview_card import ImagePreviewCard
from designer.views.widgets.params_config_panel import ParamsConfigPanel


class InputPanel(QWidget):
    """Input panel for image selection, prompt input, and generation control.
    This panel is displayed in the left panel before generation completes.
    After generation, it is replaced by ExportPanel via QStackedWidget.
    """
    # Signals
    pickImageRequested = pyqtSignal()
    startGenerationRequested = pyqtSignal()
    stopRequested = pyqtSignal()
    removeBgChanged = pyqtSignal(bool)
    promptEdited = pyqtSignal(str)
    # Parameter configuration signals (ui-enhancement Epic 1)
    guidance2dScaleChanged = pyqtSignal(float)
    guidance3dScaleChanged = pyqtSignal(float)
    minStepPercentChanged = pyqtSignal(float)
    maxStepPercentChanged = pyqtSignal(float)
    resolutionChanged = pyqtSignal(int, int)
    guidanceTypeChanged = pyqtSignal(str)  # "sds" or "vsd"
    maxStepChanged = pyqtSignal(int)  # training iterations
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._buildUi()
    def _buildUi(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        # Title
        title = QLabel("输入", self)
        title_font = QFont()
        title_font.setPointSize(12)
        title_font.setBold(True)
        title.setFont(title_font)
        # Image input card
        self._input_card = ImagePreviewCard(title="输入图片", parent=self)
        self._input_card.setPlaceholderText("拖入图片或点击选择…")
        # Remove background checkbox
        self._remove_bg = QCheckBox("去除背景（仅影响 RGBA/Mask 预览）", self)
        self._remove_bg.setChecked(True)
        # Prompt input
        prompt_label = QLabel("Prompt（可编辑）", self)
        self._prompt = QLineEdit(self)
        self._prompt.setPlaceholderText("预处理完成后自动填入，可手动修改…")
        # Parameter configuration panel (ui-enhancement Epic 1)
        self._params_panel = ParamsConfigPanel(self)
        # Action buttons
        self._start_btn = QPushButton("开始生成", self)
        self._start_btn.setObjectName("startButton")
        self._stop_btn = QPushButton("停止", self)
        self._stop_btn.setObjectName("stopButton")
        self._stop_btn.setEnabled(False)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self._start_btn, 1)
        btn_row.addWidget(self._stop_btn, 0)
        # Artifacts section
        self._art_label = QLabel("预处理产物", self)
        self._card_rgba = ImagePreviewCard(title="RGBA（预处理）", parent=self)
        self._card_mask = ImagePreviewCard(title="Mask", parent=self)
        self._card_depth = ImagePreviewCard(title="深度图", parent=self)
        art_container = QWidget(self)
        art_container.setObjectName("artifactContainer")
        art_lay = QVBoxLayout(art_container)
        art_lay.setContentsMargins(0, 0, 0, 0)
        art_lay.setSpacing(10)
        art_lay.addWidget(self._card_rgba)
        art_lay.addWidget(self._card_mask)
        art_lay.addWidget(self._card_depth)
        art_lay.addStretch(1)
        self._art_scroll = QScrollArea(self)
        self._art_scroll.setObjectName("artifactScroll")
        self._art_scroll.setWidgetResizable(True)
        self._art_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._art_scroll.setWidget(art_container)
        # Hide artifacts section initially
        self._art_label.setVisible(False)
        self._art_scroll.setVisible(False)
        # Add all widgets to layout
        layout.addWidget(title)
        layout.addWidget(self._input_card)
        layout.addWidget(self._remove_bg)
        layout.addWidget(prompt_label)
        layout.addWidget(self._prompt)
        layout.addWidget(self._params_panel)  # Parameter configuration panel
        layout.addLayout(btn_row)
        layout.addWidget(self._art_label)
        layout.addWidget(self._art_scroll, 1)
        # Connect internal signals
        self._input_card.clicked.connect(self.pickImageRequested.emit)
        self._input_card.fileDropped.connect(lambda p: self.pickImageRequested.emit())
        self._start_btn.clicked.connect(self.startGenerationRequested.emit)
        self._stop_btn.clicked.connect(self.stopRequested.emit)
        self._remove_bg.stateChanged.connect(
            lambda s: self.removeBgChanged.emit(
                int(getattr(s, "value", s)) == int(Qt.CheckState.Checked.value)
            )
        )
        self._prompt.textEdited.connect(self.promptEdited.emit)
        # Connect parameter panel signals (ui-enhancement Epic 1)
        self._params_panel.guidance2dScaleChanged.connect(self.guidance2dScaleChanged.emit)
        self._params_panel.guidance3dScaleChanged.connect(self.guidance3dScaleChanged.emit)
        self._params_panel.minStepPercentChanged.connect(self.minStepPercentChanged.emit)
        self._params_panel.maxStepPercentChanged.connect(self.maxStepPercentChanged.emit)
        self._params_panel.resolutionChanged.connect(self.resolutionChanged.emit)
        self._params_panel.guidanceTypeChanged.connect(self.guidanceTypeChanged.emit)
        self._params_panel.maxStepChanged.connect(self.maxStepChanged.emit)
    # Properties for external access
    @property
    def inputCard(self) -> ImagePreviewCard:
        return self._input_card
    @property
    def promptEdit(self) -> QLineEdit:
        return self._prompt
    @property
    def startButton(self) -> QPushButton:
        return self._start_btn
    @property
    def stopButton(self) -> QPushButton:
        return self._stop_btn
    @property
    def removeBgCheckbox(self) -> QCheckBox:
        return self._remove_bg
    @property
    def cardRgba(self) -> ImagePreviewCard:
        return self._card_rgba
    @property
    def cardMask(self) -> ImagePreviewCard:
        return self._card_mask
    @property
    def cardDepth(self) -> ImagePreviewCard:
        return self._card_depth
    @property
    def artifactsLabel(self) -> QLabel:
        return self._art_label
    @property
    def artifactsScroll(self) -> QScrollArea:
        return self._art_scroll
    @property
    def paramsPanel(self) -> ParamsConfigPanel:
        """Parameter configuration panel (ui-enhancement Epic 1)."""
        return self._params_panel
    def setArtifactsVisible(self, visible: bool) -> None:
        """Show or hide the artifacts section."""
        self._art_label.setVisible(visible)
        self._art_scroll.setVisible(visible)
    def setPromptText(self, text: str) -> None:
        """Set prompt text without triggering textEdited signal."""
        if self._prompt.text() != text:
            self._prompt.blockSignals(True)
            self._prompt.setText(text)
            self._prompt.blockSignals(False)
    def setParamsEnabled(self, enabled: bool) -> None:
        """Enable or disable parameter configuration panel (ui-enhancement Epic 1 Story 1.4)."""
        self._params_panel.setEnabled(enabled)

    def loadStageDefaults(self, stage: str, *, config_path: Optional[Path] = None) -> None:
        """Load default parameter values for the specified stage.

        Prefer ``config_path`` (ui_coarse.yaml / ui_refine.yaml) so UI matches training config.

        Args:
            stage: "coarse" or "refine"
            config_path: Resolved DS3D yaml path, or None for legacy hardcoded fallbacks
        """
        if config_path is not None and config_path.is_file():
            from designer.services.ds3d_ui_defaults import stage_panel_defaults

            st = "refine" if stage == "refine" else "coarse"
            defaults = stage_panel_defaults(st, config_path)
            if defaults is not None:
                self._params_panel.setValues(
                    guidance2d_scale=defaults.guidance2d_scale,
                    guidance3d_scale=defaults.guidance3d_scale,
                    min_step_percent=defaults.min_step_percent,
                    max_step_percent=defaults.max_step_percent,
                    resolution=defaults.resolution,
                    max_step=defaults.max_step,
                )
                return

        if stage == "refine":
            self._params_panel.setValues(
                guidance2d_scale=1.0,
                guidance3d_scale=0.5,
                min_step_percent=0.2,
                max_step_percent=0.6,
                resolution=64,
                max_step=1200,
            )
        else:
            self._params_panel.setValues(
                guidance2d_scale=1.0,
                guidance3d_scale=0.5,
                min_step_percent=0.2,
                max_step_percent=0.5,
                resolution=64,
                max_step=1000,
            )
