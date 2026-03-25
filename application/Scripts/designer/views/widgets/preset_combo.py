from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QWidget


class PresetCombo(QComboBox):
    """Preset selector combo box for export configurations.

    Provides quick selection of commonly used export parameter presets.
    Automatically switches to "自定义" when parameters are manually changed.

    Signals:
        presetSelected: Emitted when a preset is selected, with preset name and config dict.
    """

    presetSelected = pyqtSignal(str, dict)  # preset_name, config_dict

    # Preset definitions matching ExportPanel.PRESETS
    PRESETS = {
        "快速导出": {"remesh_type": "none", "vertex_count": -1, "smooth_iter": 0, "crease_angle": -1},
        "高质量四边面": {"remesh_type": "quad", "vertex_count": 5000, "smooth_iter": 2, "crease_angle": -1},
        "游戏优化": {"remesh_type": "triangle", "vertex_count": 3000, "smooth_iter": 1, "crease_angle": -1},
        "自定义": None,  # User-defined values
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._is_programmatic_change = False
        self._buildUi()

    def _buildUi(self) -> None:
        self.setObjectName("presetCombo")
        self.setToolTip("选择导出参数预设")

        # Add preset items
        for preset_name in self.PRESETS.keys():
            self.addItem(preset_name)

        # Set default to "高质量四边面"
        default_index = self.findText("高质量四边面")
        if default_index >= 0:
            self.setCurrentIndex(default_index)

        # Connect signal
        self.currentTextChanged.connect(self._onTextChanged)

    def _onTextChanged(self, text: str) -> None:
        """Handle preset selection change."""
        if self._is_programmatic_change:
            return

        preset_name = text
        config = self.PRESETS.get(preset_name)

        if config is not None:
            # Emit preset selected signal with config
            self.presetSelected.emit(preset_name, config)
        # For "自定义", don't emit - user will manually set parameters

    def setToCustom(self) -> None:
        """Switch to custom preset (called when parameters are manually changed)."""
        if self.currentText() != "自定义":
            self._is_programmatic_change = True
            custom_index = self.findText("自定义")
            if custom_index >= 0:
                self.setCurrentIndex(custom_index)
            self._is_programmatic_change = False

    def setPresetByName(self, preset_name: str) -> None:
        """Set current preset by name.

        Args:
            preset_name: Name of the preset to select.
        """
        if preset_name not in self.PRESETS:
            return

        self._is_programmatic_change = True
        index = self.findText(preset_name)
        if index >= 0:
            self.setCurrentIndex(index)
        self._is_programmatic_change = False

    def currentPresetName(self) -> str:
        """Get current preset name."""
        return self.currentText()

    def currentPresetConfig(self) -> Optional[dict]:
        """Get current preset configuration, or None if custom."""
        return self.PRESETS.get(self.currentText())

    @classmethod
    def getPresetConfig(cls, preset_name: str) -> Optional[dict]:
        """Get preset configuration by name.

        Args:
            preset_name: Name of the preset.

        Returns:
            Preset configuration dict, or None if not found or custom.
        """
        return cls.PRESETS.get(preset_name)
