from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSplitter,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from designer.controllers.design_controller import DesignController
from designer.views.preview_widget import PreviewWidget
from designer.views.widgets.image_preview_card import ImagePreviewCard


class DesignWindow(QMainWindow):
    def __init__(
        self,
        *,
        project_root: Path,
        model_hub_controller=None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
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

        self._model_hub_controller = model_hub_controller
        if self._model_hub_controller is not None:
            self._model_hub_controller.downloadStateChanged.connect(self._onDownloadStateChanged)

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

        # Left panel
        left = QFrame(splitter)
        left.setObjectName("designerLeft")
        left.setMinimumWidth(300)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(10)

        title = QLabel("输入", left)
        title_font = QFont()
        title_font.setPointSize(12)
        title_font.setBold(True)
        title.setFont(title_font)

        self._input_card = ImagePreviewCard(title="输入图片", parent=left, actionText="选择图片")
        self._input_card.setPlaceholderText("拖入图片或点击选择…")
        self._input_card.clicked.connect(self._onPickImage)
        self._input_card.fileDropped.connect(self._onDropImage)
        self._current_input_path: Optional[Path] = None
        self._current_rgba_path: Optional[Path] = None
        self._generation_running: bool = False
        self._preprocess_running: bool = False

        self._remove_bg = QCheckBox("去除背景（仅影响 RGBA/Mask 预览）", left)
        self._remove_bg.setChecked(True)
        self._remove_bg.stateChanged.connect(
            lambda s: self._controller.setRemoveBg(
                int(getattr(s, "value", s)) == int(Qt.CheckState.Checked.value)
            )
        )

        prompt_label = QLabel("Prompt（可编辑）", left)
        self._prompt = QLineEdit(left)
        self._prompt.setPlaceholderText("预处理完成后自动填入，可手动修改…")
        # Only treat user edits as intent; programmatic updates should not overwrite state.
        self._prompt.textEdited.connect(self._controller.setPrompt)

        self._start_btn = QPushButton("开始生成", left)
        self._start_btn.setObjectName("startButton")
        self._start_btn.clicked.connect(self._controller.startGeneration)
        # Default: disabled until preprocess RGBA is ready.
        self._start_btn.setEnabled(False)

        self._stop_btn = QPushButton("停止", left)
        self._stop_btn.setObjectName("stopButton")
        self._stop_btn.clicked.connect(self._controller.stop)
        self._stop_btn.setEnabled(False)

        btn_row = QHBoxLayout()
        btn_row.addWidget(self._start_btn, 1)
        btn_row.addWidget(self._stop_btn, 0)

        self._art_label = QLabel("预处理产物", left)
        self._card_rgba = ImagePreviewCard(title="RGBA（预处理）", parent=left)
        self._card_mask = ImagePreviewCard(title="Mask", parent=left)
        self._card_depth = ImagePreviewCard(title="深度图", parent=left)

        art_container = QWidget(left)
        art_container.setObjectName("artifactContainer")
        art_lay = QVBoxLayout(art_container)
        art_lay.setContentsMargins(0, 0, 0, 0)
        art_lay.setSpacing(10)
        art_lay.addWidget(self._card_rgba)
        art_lay.addWidget(self._card_mask)
        art_lay.addWidget(self._card_depth)
        art_lay.addStretch(1)

        self._art_scroll = QScrollArea(left)
        self._art_scroll.setObjectName("artifactScroll")
        self._art_scroll.setWidgetResizable(True)
        self._art_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._art_scroll.setWidget(art_container)

        left_layout.addWidget(title)
        left_layout.addWidget(self._input_card)
        left_layout.addWidget(self._remove_bg)
        left_layout.addWidget(prompt_label)
        left_layout.addWidget(self._prompt)
        left_layout.addLayout(btn_row)
        left_layout.addWidget(self._art_label)
        left_layout.addWidget(self._art_scroll, 1)

        # Hide artifacts section initially until preprocessing completes
        self._art_label.setVisible(False)
        self._art_scroll.setVisible(False)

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

        self._preview = PreviewWidget(center)
        self._preview.setObjectName("previewWidget")
        self._preview.cameraChanged.connect(self._controller.setCamera)
        self._preview.interactionStateChanged.connect(self._controller.setDragging)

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
        center_layout.addWidget(self._preview, 1)
        center_layout.addLayout(prog_row)

        # Right panel (history resources placeholder)
        right = QFrame(splitter)
        right.setObjectName("designerRight")
        right.setMinimumWidth(260)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(12, 12, 12, 12)
        right_layout.setSpacing(10)
        right_layout.addWidget(QLabel("历史资源（占位）", right))
        self._history = QListWidget(right)
        right_layout.addWidget(self._history, 1)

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

    def _onDropImage(self, path_obj: object) -> None:
        try:
            p = Path(path_obj)  # type: ignore[arg-type]
        except Exception:
            return
        if not str(p):
            return
        self._setNewInputImage(p)

    def _setNewInputImage(self, p: Path) -> None:
        self._current_input_path = Path(p)
        # UX: immediately show waiting state, do NOT show preview yet.
        self._input_card.setBusy(True, "预处理中…")
        self._input_card.setInteractionEnabled(False)
        self._refreshStartEnabled()
        self._controller.setImage(Path(p))

    # ---------- controller callbacks ----------
    def _onToast(self, level: str, message: str) -> None:
        self.statusBar().showMessage(f"[{level}] {message}", 5000)
        self._appendDebugLine(str(level or ""), str(message or ""))

    def _onStageChanged(self, stage: str) -> None:
        stage = stage or "—"
        self._stage_badge.setText(f"阶段：{stage}")

    def _onProgressChanged(self, current: int, total: int, message: str) -> None:
        cur = int(current)
        tot = int(total)
        if tot > 0:
            pct = max(0, min(100, int(cur * 100 / tot)))
            self._progress.setValue(pct)
        self._progress_text.setText(f"{cur}/{tot}" if tot > 0 else f"{cur}/?")
        if message:
            self._status.setText(str(message))

    def _onPromptChanged(self, prompt: str) -> None:
        # Avoid feedback loops: update only if different.
        if self._prompt.text() != prompt:
            self._prompt.setText(prompt)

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

        self._card_rgba.setImagePath(Path(rgba) if rgba else None)
        self._card_mask.setImagePath(Path(mask) if mask else None)
        self._card_depth.setImagePath(Path(depth) if depth else None)

        self._current_rgba_path = Path(rgba) if rgba else None

        # Show artifacts section when any artifact is available
        if rgba or mask or depth:
            self._art_label.setVisible(True)
            self._art_scroll.setVisible(True)

        self._refreshStartEnabled()

    def _onFrameReady(self, frame_obj: object) -> None:
        # frame_obj is QImage
        try:
            self._preview.setFrame(frame_obj)  # type: ignore[arg-type]
        except Exception:
            pass

    def _onPreprocessRunningChanged(self, running: bool) -> None:
        is_running = bool(running)
        self._preprocess_running = is_running
        if is_running:
            self._input_card.setBusy(True, "预处理中…")
            self._input_card.setInteractionEnabled(False)
            self._refreshStartEnabled()
            self._refreshStopEnabled()
            # Make RGBA/Mask show waiting if they are the ones being refreshed.
            self._card_rgba.setBusy(True, "等待 RGBA…")
            self._card_mask.setBusy(True, "等待 Mask…")
            return

        # Finished: restore interactions; show original input preview.
        self._input_card.setBusy(False)
        self._input_card.setInteractionEnabled(True)
        if self._current_input_path and self._current_input_path.exists():
            self._input_card.setImagePath(self._current_input_path)
        self._card_rgba.setBusy(False)
        self._card_mask.setBusy(False)
        self._refreshStartEnabled()
        self._refreshStopEnabled()

    def _refreshStartEnabled(self) -> None:
        can_start = (
            (not self._input_card.isBusy())
            and (not self._generation_running)
            and (self._current_rgba_path is not None)
            and self._controller.areDependenciesReady()
        )
        self._start_btn.setEnabled(bool(can_start))

    def _refreshStopEnabled(self) -> None:
        can_stop = bool(self._preprocess_running or self._generation_running)
        self._stop_btn.setEnabled(can_stop)

    def _onGenerationRunningChanged(self, running: bool) -> None:
        self._generation_running = bool(running)
        if self._generation_running:
            self._start_btn.setText("生成中…")
            self._start_btn.setEnabled(False)
            self._refreshStopEnabled()
        else:
            self._start_btn.setText("开始生成")
            self._refreshStartEnabled()
            self._refreshStopEnabled()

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

