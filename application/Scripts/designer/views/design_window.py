from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from designer.controllers.design_controller import DesignController
from designer.views.panels.export_panel import ExportPanel
from designer.views.panels.history_panel import HistoryPanel
from designer.views.panels.input_panel import InputPanel
from designer.views.preview_widget import PreviewWidget
from designer.views.widgets.export_progress_dialog import ExportProgressDialog
from designer.views.widgets.render_mode_toolbar import RenderModeToolbar


class DesignWindow(QMainWindow):
    def __init__(
        self,
        *,
        project_root: Path,
        model_hub_controller=None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self.setWindowTitle("3DGen Studio - 3D 设计")
        self.resize(1365, 768)
        self.setWindowState(Qt.WindowState.WindowMaximized)

        # Set window icon
        icon_path = project_root / "application" / "RawAssets" / "Sprites" / "Icons" / "Icon_3DDesigner.png"
        if icon_path.exists():
            from PyQt6.QtGui import QIcon
            self.setWindowIcon(QIcon(str(icon_path)))

        self._controller = DesignController(project_root=project_root, parent=self)
        self._controller.toastRequested.connect(self._onToast)
        self._controller.stageUiChanged.connect(self._onStageChanged)
        self._controller.progressUiChanged.connect(self._onProgressChanged)
        self._controller.promptChanged.connect(self._onPromptChanged)
        self._controller.artifactsChanged.connect(self._onArtifactsChanged)
        self._controller.frameReady.connect(self._onFrameReady)
        self._controller.preprocessRunningChanged.connect(self._onPreprocessRunningChanged)
        self._controller.logLineEmitted.connect(self._onLogLineEmitted)
        self._controller.generationRunningChanged.connect(self._onGenerationRunningChanged)
        self._controller.generationCompleted.connect(self._onGenerationCompleted)
        self._controller.historyUpdated.connect(self._onHistoryUpdated)  # history-epic-2
        self._controller.exportRunningChanged.connect(self._onExportRunningChanged)
        self._controller.exportProgressChanged.connect(self._onExportProgressChanged)
        self._controller.exportCompleted.connect(self._onExportCompleted)

        self._model_hub_controller = model_hub_controller
        if self._model_hub_controller is not None:
            self._model_hub_controller.downloadStateChanged.connect(self._onDownloadStateChanged)

        # Export progress dialog (Story 4.3)
        self._export_progress_dialog: Optional[ExportProgressDialog] = None

        root = QWidget(self)
        root.setObjectName("designerRoot")
        self.setCentralWidget(root)
        self._buildUi(root)

    def _buildUi(self, root: QWidget) -> None:
        main = QVBoxLayout(root)
        main.setContentsMargins(14, 14, 14, 14)
        main.setSpacing(12)

        v_splitter = QSplitter(Qt.Orientation.Vertical, root)
        v_splitter.setObjectName("designerVSplitter")

        splitter = QSplitter(Qt.Orientation.Horizontal, v_splitter)
        splitter.setObjectName("designerHSplitter")

        # Left panel with QStackedWidget for InputPanel/ExportPanel
        left = QFrame(splitter)
        left.setObjectName("designerLeft")
        left.setMinimumWidth(300)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        # QStackedWidget for dual-state panel switching
        self._left_stack = QStackedWidget(left)
        self._left_stack.setObjectName("leftPanelStack")

        # InputPanel (index 0)
        self._input_panel = InputPanel(self._left_stack)
        self._left_stack.addWidget(self._input_panel)

        # ExportPanel (index 1)
        self._export_panel = ExportPanel(self._left_stack)
        self._left_stack.addWidget(self._export_panel)

        left_layout.addWidget(self._left_stack)

        # Connect InputPanel signals
        self._input_panel.pickImageRequested.connect(self._onPickImage)
        self._input_panel.startGenerationRequested.connect(self._controller.startGeneration)
        self._input_panel.stopRequested.connect(self._controller.stop)
        self._input_panel.removeBgChanged.connect(self._controller.setRemoveBg)
        self._input_panel.promptEdited.connect(self._controller.setPrompt)

        # Connect parameter configuration signals (ui-enhancement Epic 1)
        self._input_panel.guidance2dScaleChanged.connect(self._controller.setGuidance2dScale)
        self._input_panel.guidance3dScaleChanged.connect(self._controller.setGuidance3dScale)
        self._input_panel.minStepPercentChanged.connect(self._controller.setMinStepPercent)
        self._input_panel.maxStepPercentChanged.connect(self._controller.setMaxStepPercent)
        self._input_panel.resolutionChanged.connect(
            lambda h, w: self._controller.setResolution(h, w)
        )
        self._input_panel.guidanceTypeChanged.connect(self._controller.setGuidanceType)
        self._input_panel.maxStepChanged.connect(self._controller.setMaxStep)

        ds3d_cfgs = (
            self._project_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "configs"
        )
        self._input_panel.loadStageDefaults("coarse", config_path=ds3d_cfgs / "ui_coarse.yaml")

        # Connect ExportPanel signals
        self._export_panel.exportRequested.connect(self._onExportRequested)
        self._export_panel.regenerateRequested.connect(self._onRegenerateRequested)

        # Track state
        self._current_input_path: Optional[Path] = None
        self._current_rgba_path: Optional[Path] = None
        self._generation_running: bool = False
        self._preprocess_running: bool = False

        # Center panel (preview + status/progress)
        center = QFrame(splitter)
        center.setObjectName("designerCenter")
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(12, 12, 12, 12)
        center_layout.setSpacing(10)

        header_row = QHBoxLayout()
        self._stage_badge = QLabel("阶段：—", center)
        self._stage_badge.setObjectName("stageBadge")
        self._status = QLabel("", center)
        self._status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header_row.addWidget(self._stage_badge, 0)
        header_row.addWidget(self._status, 1)

        # Preview area: stacked with loading overlay during model load
        self._preview_stack = QStackedWidget(center)
        self._preview_stack.setObjectName("previewStack")

        # Preview container with overlay toolbar
        self._preview_container = QWidget(center)
        self._preview_container.setObjectName("previewContainer")
        preview_layout = QVBoxLayout(self._preview_container)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(0)

        self._preview = PreviewWidget(self._preview_container)
        self._preview.setObjectName("previewWidget")
        self._preview.cameraChanged.connect(self._controller.setCamera)
        self._preview.interactionStateChanged.connect(self._controller.setDragging)
        self._preview.sizeChanged.connect(self._controller.setPreviewSize)
        preview_layout.addWidget(self._preview, 1)

        # Render mode toolbar (overlaid at bottom) - ui-enhancement Epic 2
        self._render_toolbar = RenderModeToolbar(self._preview_container)
        self._render_toolbar.renderModeChanged.connect(self._controller.setRenderMode)
        preview_layout.addWidget(self._render_toolbar, 0, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)

        self._preview_stack.addWidget(self._preview_container)

        # Loading overlay: shown from "开始生成" until first preview frame
        self._loading_overlay = QFrame(center)
        self._loading_overlay.setObjectName("previewLoadingOverlay")
        self._loading_overlay.setStyleSheet(
            "QFrame#previewLoadingOverlay { background-color: rgba(30, 30, 30, 220); }"
        )
        loading_lay = QVBoxLayout(self._loading_overlay)
        loading_lay.setContentsMargins(24, 24, 24, 24)
        loading_lay.setSpacing(16)
        self._loading_label = QLabel("模型加载中…", self._loading_overlay)
        self._loading_label.setObjectName("loadingLabel")
        self._loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        loading_font = QFont()
        loading_font.setPointSize(14)
        self._loading_label.setFont(loading_font)
        self._loading_bar = QProgressBar(self._loading_overlay)
        self._loading_bar.setObjectName("loadingBar")
        self._loading_bar.setRange(0, 0)  # indeterminate
        self._loading_bar.setFixedWidth(200)
        loading_lay.addStretch(1)
        loading_lay.addWidget(self._loading_label, 0, Qt.AlignmentFlag.AlignCenter)
        loading_lay.addWidget(self._loading_bar, 0, Qt.AlignmentFlag.AlignCenter)
        loading_lay.addStretch(1)
        self._preview_stack.addWidget(self._loading_overlay)

        self._generation_loading_preview: bool = False

        self._progress = QProgressBar(center)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFormat("进度：%p%")

        self._progress_text = QLabel("0/0", center)
        self._progress_text.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        prog_row = QHBoxLayout()
        prog_row.addWidget(self._progress, 1)
        prog_row.addWidget(self._progress_text, 0)

        center_layout.addLayout(header_row)
        center_layout.addWidget(self._preview_stack, 1)
        center_layout.addLayout(prog_row)

        # Right panel (history resources)
        right = QFrame(splitter)
        right.setObjectName("designerRight")
        right.setMinimumWidth(260)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # HistoryPanel (Story 1.1)
        self._history_panel = HistoryPanel(right)
        self._history_panel.historySelected.connect(self._onHistorySelected)
        self._history_panel.historyDeleted.connect(self._onHistoryDeleted)
        self._history_panel.clearAllRequested.connect(self._onClearAllHistory)
        right_layout.addWidget(self._history_panel, 1)

        splitter.addWidget(left)
        splitter.addWidget(center)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)

        # Bottom debug console
        debug = QFrame(v_splitter)
        debug.setObjectName("designerDebug")
        debug_lay = QVBoxLayout(debug)
        debug_lay.setContentsMargins(12, 10, 12, 10)
        debug_lay.setSpacing(8)

        debug_header = QHBoxLayout()
        debug_header.setSpacing(10)
        debug_title = QLabel("Debug 控制台", debug)
        debug_title.setObjectName("debugTitle")
        debug_header.addWidget(debug_title, 1)
        self._debug_clear_btn = QPushButton("清空", debug)
        self._debug_clear_btn.setObjectName("debugClearButton")
        self._debug_clear_btn.clicked.connect(self._onClearDebug)
        debug_header.addWidget(self._debug_clear_btn, 0)

        self._debug_console = QPlainTextEdit(debug)
        self._debug_console.setObjectName("debugConsole")
        self._debug_console.setReadOnly(True)
        self._debug_console.setMinimumHeight(180)
        # Prevent unbounded memory growth when subprocess is chatty.
        self._debug_console.setMaximumBlockCount(2000)
        self._pending_debug_lines: list[str] = []
        self._debug_flush_timer = QTimer(self)
        self._debug_flush_timer.setInterval(100)
        self._debug_flush_timer.timeout.connect(self._flushPendingDebugLines)
        self._debug_flush_timer.start()

        debug_lay.addLayout(debug_header)
        debug_lay.addWidget(self._debug_console, 1)

        v_splitter.addWidget(splitter)
        v_splitter.addWidget(debug)
        v_splitter.setStretchFactor(0, 1)
        v_splitter.setStretchFactor(1, 0)
        v_splitter.setSizes([560, 220])

        main.addWidget(v_splitter, 1)
        # Ensure initial state is consistent (no image -> cannot start).
        self._refreshStartEnabled()

        # Load history records on startup (history-epic-2)
        self._loadHistory()

    # ---------- Panel switching ----------
    def _switchToInputPanel(self) -> None:
        """Switch left panel to InputPanel."""
        self._left_stack.setCurrentIndex(0)

    def _switchToExportPanel(self) -> None:
        """Switch left panel to ExportPanel."""
        self._left_stack.setCurrentIndex(1)

    # ---------- Export/Regenerate handlers ----------
    def _onExportRequested(self, config: dict) -> None:
        """Handle export request from ExportPanel (Stories 4.3, 4.4)."""
        # Check if model is available for export
        if not self._controller.hasGeneratedModel():
            self._controller.toastRequested.emit("warning", "没有可导出的模型，请先生成模型。")
            return

        # Log export config
        self._appendDebugLine("info", f"Export requested with config: {config}")

        # Show export progress dialog
        self._showExportProgressDialog()

        # Start actual export via controller
        self._controller.startExport(config)

    def _showExportProgressDialog(self) -> None:
        """Show the export progress dialog (Story 4.3)."""
        if self._export_progress_dialog is not None:
            self._export_progress_dialog.close()

        self._export_progress_dialog = ExportProgressDialog(self)
        self._export_progress_dialog.cancelled.connect(self._onExportCancelled)
        self._export_progress_dialog.show()

    def _onExportCancelled(self) -> None:
        """Handle export cancellation."""
        self._appendDebugLine("info", "Export cancelled by user")
        if self._export_progress_dialog:
            self._export_progress_dialog.setCancelled()
        # Stop the export process
        self._controller.stop()

    def _onExportRunningChanged(self, running: bool) -> None:
        """Handle export running state change."""
        # Update export panel state
        self._export_panel.setExporting(running)
        if not running and self._export_progress_dialog:
            # Export finished (either success or failure)
            pass

    def _onExportProgressChanged(self, message: str) -> None:
        """Handle export progress message."""
        if self._export_progress_dialog:
            # Parse message for progress percentage
            if "%" in message:
                try:
                    pct = int(message.split("%")[0].split()[-1])
                    self._export_progress_dialog.setProgress(pct, 100)
                except (ValueError, IndexError):
                    pass
            # Update stage message
            self._export_progress_dialog.setStage("preprocess", message)

    def _onExportCompleted(self, success: bool, export_path) -> None:
        """Handle export completion from controller."""
        if success:
            if self._export_progress_dialog:
                self._export_progress_dialog.setComplete()

            # Show completion in export panel
            if export_path:
                self._export_panel.showCompletion(export_path)
            else:
                # Use default export directory if no path returned
                export_dir = self._controller.getExportOutputDir()
                default_path = export_dir / "model.obj"
                self._export_panel.showCompletion(default_path)

            # Close progress dialog after a short delay
            QTimer.singleShot(500, self._closeExportProgressDialog)

            self._appendDebugLine("info", f"Export completed: {export_path}")
        else:
            self._closeExportProgressDialog()
            self._controller.toastRequested.emit("error", "导出失败，请查看日志。")
            self._appendDebugLine("error", "Export failed")

    def _closeExportProgressDialog(self) -> None:
        """Close the export progress dialog."""
        if self._export_progress_dialog:
            self._export_progress_dialog.close()
            self._export_progress_dialog = None

    def _onRegenerateRequested(self) -> None:
        """Handle regenerate request from ExportPanel."""
        self._export_panel.reset()
        self._switchToInputPanel()
        # Reset state for new generation
        self._current_input_path = None
        self._current_rgba_path = None
        self._input_panel.inputCard.setImagePath(None)
        self._input_panel.setArtifactsVisible(False)
        self._input_panel.setPromptText("")
        self._input_panel.startButton.setEnabled(False)

    def _onPickImage(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp);;All Files (*.*)",
        )
        if not path:
            return
        self._setNewInputImage(Path(path))

    def _setNewInputImage(self, p: Path) -> None:
        self._current_input_path = Path(p)
        # UX: immediately show waiting state, do NOT show preview yet.
        self._input_panel.inputCard.setBusy(True, "预处理中…")
        self._input_panel.inputCard.setInteractionEnabled(False)
        self._refreshStartEnabled()
        self._controller.setImage(Path(p))

    # ---------- controller callbacks ----------
    def _onToast(self, level: str, message: str) -> None:
        self.statusBar().showMessage(f"[{level}] {message}", 5000)
        self._appendDebugLine(str(level or ""), str(message or ""))

    def _onStageChanged(self, stage: str) -> None:
        stage = stage or "—"
        self._stage_badge.setText(f"阶段：{stage}")

        # Show render toolbar only in refine stage (ui-enhancement Epic 2 Story 2.3)
        self._render_toolbar.setVisible(stage == "refine")

        if stage == "refine":
            self._render_toolbar.setCurrentMode("rgb")
            self._controller.setRenderMode("rgb")
            cfg = (
                self._project_root
                / "application"
                / "Scripts"
                / "algorithm"
                / "DS3D"
                / "configs"
                / "ui_refine.yaml"
            )
            self._input_panel.loadStageDefaults("refine", config_path=cfg)
        else:
            self._render_toolbar.setCurrentMode("rgb")
            self._controller.setRenderMode("rgb")

    def _onProgressChanged(self, current: int, total: int, message: str) -> None:
        cur = int(current)
        tot = int(total)
        if tot > 0:
            # Switch to determinate when we get real progress
            if self._progress.minimum() == 0 and self._progress.maximum() == 0:
                self._progress.setRange(0, 100)
            pct = max(0, min(100, int(cur * 100 / tot)))
            self._progress.setValue(pct)
        self._progress_text.setText(f"{cur}/{tot}" if tot > 0 else f"{cur}/?")
        if message:
            self._status.setText(str(message))

    def _onPromptChanged(self, prompt: str) -> None:
        # Avoid feedback loops: update only if different.
        self._input_panel.setPromptText(prompt)

    def _onArtifactsChanged(self, payload_obj: object) -> None:
        try:
            payload: dict[str, str] = dict(payload_obj)  # type: ignore[arg-type]
        except Exception:
            payload = {}

        img = payload.get("image", "") or ""
        self._current_input_path = Path(img) if img else self._current_input_path
        rgba = payload.get("rgba", "") or ""
        mask = payload.get("mask", "") or ""
        depth = payload.get("depth", "") or ""

        self._input_panel.cardRgba.setImagePath(Path(rgba) if rgba else None)
        self._input_panel.cardMask.setImagePath(Path(mask) if mask else None)
        self._input_panel.cardDepth.setImagePath(Path(depth) if depth else None)

        self._current_rgba_path = Path(rgba) if rgba else None

        # Show artifacts section when any artifact is available
        if rgba or mask or depth:
            self._input_panel.setArtifactsVisible(True)

        self._refreshStartEnabled()

    def _onFrameReady(self, frame_obj: object) -> None:
        # frame_obj is QImage
        print(f"[DesignWindow] _onFrameReady called, type={type(frame_obj)}")
        try:
            self._preview.setFrame(frame_obj)  # type: ignore[arg-type]
            # First frame: hide loading overlay
            if self._generation_loading_preview:
                print(f"[DesignWindow] _onFrameReady: hiding loading overlay, showing preview")
                self._generation_loading_preview = False
                self._preview_stack.setCurrentWidget(self._preview_container)  # Fixed: use _preview_container
        except Exception as e:
            print(f"[DesignWindow] _onFrameReady exception: {e}")
            import traceback
            traceback.print_exc()

    def _onPreprocessRunningChanged(self, running: bool) -> None:
        is_running = bool(running)
        self._preprocess_running = is_running
        if is_running:
            self._input_panel.inputCard.setBusy(True, "预处理中…")
            self._input_panel.inputCard.setInteractionEnabled(False)
            self._refreshStartEnabled()
            self._refreshStopEnabled()
            # Make RGBA/Mask show waiting if they are the ones being refreshed.
            self._input_panel.cardRgba.setBusy(True, "等待 RGBA…")
            self._input_panel.cardMask.setBusy(True, "等待 Mask…")
            return

        # Finished: restore interactions; show original input preview.
        self._input_panel.inputCard.setBusy(False)
        self._input_panel.inputCard.setInteractionEnabled(True)
        if self._current_input_path and self._current_input_path.exists():
            self._input_panel.inputCard.setImagePath(self._current_input_path)
        self._input_panel.cardRgba.setBusy(False)
        self._input_panel.cardMask.setBusy(False)
        self._refreshStartEnabled()
        self._refreshStopEnabled()

    def _refreshStartEnabled(self) -> None:
        can_start = (
            (not self._input_panel.inputCard.isBusy())
            and (not self._generation_running)
            and (self._current_rgba_path is not None)
            and self._controller.areDependenciesReady()
        )
        self._input_panel.startButton.setEnabled(bool(can_start))

    def _refreshStopEnabled(self) -> None:
        can_stop = bool(self._preprocess_running or self._generation_running)
        self._input_panel.stopButton.setEnabled(can_stop)

    def _onGenerationRunningChanged(self, running: bool) -> None:
        self._generation_running = bool(running)
        if self._generation_running:
            self._input_panel.startButton.setText("生成中…")
            self._input_panel.startButton.setEnabled(False)
            # Disable parameter configuration panel during generation (ui-enhancement Epic 1 Story 1.4)
            self._input_panel.setParamsEnabled(False)
            self._refreshStopEnabled()
            # Show loading overlay until first preview frame
            self._generation_loading_preview = True
            self._preview_stack.setCurrentWidget(self._loading_overlay)
            self._status.setText("模型加载中…")
            self._progress.setRange(0, 0)  # indeterminate
        else:
            self._input_panel.startButton.setText("开始生成")
            # Re-enable parameter configuration panel after generation (ui-enhancement Epic 1 Story 1.4)
            self._input_panel.setParamsEnabled(True)
            self._refreshStartEnabled()
            self._refreshStopEnabled()
            self._generation_loading_preview = False
            self._preview_stack.setCurrentWidget(self._preview_container)  # Fixed: use _preview_container
            self._progress.setRange(0, 100)
            self._progress.setValue(0)

    def _onGenerationCompleted(self, success: bool) -> None:
        """Handle generation completion - switch to ExportPanel on success."""
        if success:
            self._switchToExportPanel()
            self._appendDebugLine("info", "Generation completed, switched to export panel")

    def _onLogLineEmitted(self, level: str, message: str) -> None:
        self._appendDebugLine(str(level or ""), str(message or ""))

    def _appendDebugLine(self, level: str, message: str) -> None:
        try:
            if not message:
                return
            lvl = level.strip() or "log"
            line = f"[{lvl}] {message}"
            # Buffer logs and flush in batches to avoid UI freeze.
            self._pending_debug_lines.append(line)
        except Exception:
            pass

    def _flushPendingDebugLines(self) -> None:
        try:
            if not self._pending_debug_lines:
                return
            # Bound flush size per tick to keep UI responsive.
            chunk = self._pending_debug_lines[:200]
            del self._pending_debug_lines[:200]
            self._debug_console.appendPlainText("\n".join(chunk))
            sb = self._debug_console.verticalScrollBar()
            if sb is not None:
                sb.setValue(sb.maximum())
        except Exception:
            pass

    def _onClearDebug(self) -> None:
        try:
            self._pending_debug_lines.clear()
            self._debug_console.clear()
        except Exception:
            pass

    def _onDownloadStateChanged(self, model_id: str, state: object) -> None:
        """Handle download state changes for dependency models.

        When any dependency model's download state changes, refresh the start button
        to ensure it's only enabled when all dependencies are ready.
        """
        # Only refresh if it's a DS3D dependency model
        if model_id in {"ds3d_sd15", "ds3d_zero123", "ds3d_blip"}:
            self._refreshStartEnabled()

    # ---------- history methods (history-epic-1, history-epic-2) ----------
    def _loadHistory(self) -> None:
        """Load history records and update the panel."""
        try:
            records = self._controller.getHistoryRecords()
            self._history_panel.setHistoryRecords(records)
        except Exception:
            pass

    def _onHistoryUpdated(self) -> None:
        """Handle history update signal."""
        self._loadHistory()

    def _onHistorySelected(self, record_path: Path) -> None:
        """Handle history record selection (history-epic-3)."""
        try:
            metadata = self._controller.loadHistoryMetadata(record_path)
            if metadata and "config" in metadata:
                config = metadata["config"]
                # Apply configuration to export panel
                # TODO: Implement full restore flow in Epic 3
                self._appendDebugLine("info", f"Selected history: {record_path.name}")
                self._switchToExportPanel()
        except Exception as exc:
            self._appendDebugLine("warning", f"Failed to load history: {exc}")

    def _onHistoryDeleted(self, record_path: Path) -> None:
        """Handle history record deletion (history-epic-4)."""
        from PyQt6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self,
            "确认删除",
            "确定要删除此历史记录吗？相关模型参数将被永久删除。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._controller.deleteHistoryRecord(record_path)

    def _onClearAllHistory(self) -> None:
        """Handle clear all history request (history-epic-4)."""
        from PyQt6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self,
            "确认清空",
            "确定要清空所有历史记录吗？此操作不可恢复。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            count = self._controller.clearAllHistory()
            self._appendDebugLine("info", f"Cleared {count} history records")

