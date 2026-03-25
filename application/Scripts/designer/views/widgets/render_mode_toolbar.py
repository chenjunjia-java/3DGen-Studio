from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QWidget,
)


class RenderModeToolbar(QWidget):
    """Toolbar for switching between render modes in the preview area.

    This toolbar is overlaid on top of the PreviewWidget and provides buttons
    for switching between RGB, Normal, Wireframe, and PBR render modes.
    It is only visible during the refine stage.
    """

    # Signals
    renderModeChanged = pyqtSignal(str)  # rgb|normal|wireframe|pbr

    # Render mode definitions
    MODES = [
        ("rgb", "普通", "RGB 渲染"),
        ("normal", "法线", "法线渲染"),
        ("wireframe", "线框", "线框渲染"),
        ("pbr", "PBR", "PBR 渲染"),
    ]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._current_mode = "rgb"
        self._buttons: dict[str, QPushButton] = {}
        self._buildUi()

    def _buildUi(self) -> None:
        # Set up toolbar appearance
        self.setObjectName("renderModeToolbar")
        self.setStyleSheet("""
            #renderModeToolbar {
                background-color: rgba(30, 30, 30, 180);
                border-radius: 6px;
                padding: 4px;
            }
            #renderModeToolbar QPushButton {
                background-color: transparent;
                color: #aaa;
                border: none;
                padding: 6px 12px;
                border-radius: 4px;
                font-size: 12px;
            }
            #renderModeToolbar QPushButton:hover {
                background-color: rgba(255, 255, 255, 30);
                color: #fff;
            }
            #renderModeToolbar QPushButton:checked {
                background-color: rgba(100, 150, 255, 100);
                color: #fff;
            }
        """)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)

        for mode_id, mode_name, mode_tooltip in self.MODES:
            btn = QPushButton(mode_name, self)
            btn.setToolTip(mode_tooltip)
            btn.setCheckable(True)
            btn.setAutoExclusive(True)
            btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Minimum)
            btn.clicked.connect(lambda checked, m=mode_id: self._onModeClicked(m))
            layout.addWidget(btn)
            self._buttons[mode_id] = btn

        # Set default selection
        self._buttons["rgb"].setChecked(True)

        # Hide by default (shown only in refine stage)
        self.setVisible(False)

    def _onModeClicked(self, mode: str) -> None:
        """Handle mode button click."""
        if mode != self._current_mode:
            self._current_mode = mode
            self.renderModeChanged.emit(mode)

    def setCurrentMode(self, mode: str) -> None:
        """Set current render mode programmatically."""
        if mode in self._buttons and mode != self._current_mode:
            self._current_mode = mode
            self._buttons[mode].setChecked(True)

    def currentMode(self) -> str:
        """Get current render mode."""
        return self._current_mode
