from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from PyQt6.QtCore import QByteArray, QBuffer, QIODevice, QObject, QTimer, pyqtSignal
from PyQt6.QtGui import QImage

from designer.services.history_storage import HistoryStorageService
from designer.views.preview_widget import CameraOrbitState
from model_hub.services.ds3d_job_runner import DS3DJobRunner, DS3DJobSpec
from model_hub.storage.app_paths import AppPaths


ENABLE_DS3D_GENERATION = True
ENABLE_DS3D_EXPORT = True  # Enable actual DS3D export


@dataclass(slots=True)
class DesignSessionState:
    jobRootDir: Path
    imagePath: Optional[Path] = None
    imageRgbaPath: Optional[Path] = None
    maskPath: Optional[Path] = None
    depthPath: Optional[Path] = None
    prompt: str = ""
    removeBg: bool = True

    stageName: str = ""  # coarse/refine
    stageSaveDir: Optional[Path] = None  # trial_dir/save
    nValViews: int = 24

    # Generation parameters
    guidance2dScale: float = 1.0
    guidance3dScale: float = 1.0
    minStepPercent: float = 0.02
    maxStepPercent: float = 0.5
    resolution: tuple[int, int] = (64, 64)
    guidanceType: str = "sds"  # "sds" or "vsd"
    maxStep: int = 1000  # training iterations


class DesignController(QObject):
    """Controller for the 3D design workflow (MVP)."""

    toastRequested = pyqtSignal(str, str)  # level, message
    stageUiChanged = pyqtSignal(str)  # coarse/refine/idle
    progressUiChanged = pyqtSignal(int, int, str)  # current, total, message
    promptChanged = pyqtSignal(str)
    artifactsChanged = pyqtSignal(object)  # dict[str, str]
    frameReady = pyqtSignal(object)  # QImage | None
    preprocessRunningChanged = pyqtSignal(bool)
    logLineEmitted = pyqtSignal(str, str)  # level, message
    generationRunningChanged = pyqtSignal(bool)
    generationCompleted = pyqtSignal(bool)  # success
    historyUpdated = pyqtSignal()
    exportCompleted = pyqtSignal(bool, object)  # success, export_path (Path or None)
    exportRunningChanged = pyqtSignal(bool)  # export is running
    exportProgressChanged = pyqtSignal(str)  # export stage message

    def __init__(self, *, project_root: Path, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._project_root = project_root
        self._paths = AppPaths.default()
        self._paths.ensure()

        self._runner = DS3DJobRunner(project_root=project_root, parent=self)
        self._runner.stageChanged.connect(self._onStageChanged)
        self._runner.progressChanged.connect(self._onProgressChanged)
        self._runner.artifactEmitted.connect(self._onArtifact)
        self._runner.previewFrameEmitted.connect(self._onPreviewFrame)
        self._runner.logEmitted.connect(self._onLog)
        self._runner.errorEmitted.connect(self._onError)
        self._runner.finished.connect(self._onFinished)

        jobs_dir = self._paths.baseDir / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        self._state = DesignSessionState(jobRootDir=jobs_dir / uuid4().hex)
        self._state.jobRootDir.mkdir(parents=True, exist_ok=True)
        self._applyCoarseYamlToState()

        self._pending_action: str = ""  # preprocess|coarse|refine
        self._queued_preprocess: str = ""  # full|bg
        self._coarse_job_id: Optional[str] = None
        self._refine_job_id: Optional[str] = None
        self._coarse_trial_dir: Optional[Path] = None
        self._refine_trial_dir: Optional[Path] = None
        self._generation_running: bool = False

        # Export state
        self._export_job_id: Optional[str] = None
        self._export_running: bool = False
        self._export_output_path: Optional[Path] = None
        self._export_trial_dir: Optional[Path] = None
        self._latest_export_config: dict[str, Any] = {}

        self._history_service = HistoryStorageService()
        self._current_history_record: Optional[Path] = None
        self._latest_preview_png: Optional[bytes] = None

        self._camera = CameraOrbitState()
        self._is_dragging = False
        self._render_mode: str = "rgb"
        self._preview_size: tuple[int, int] = (256, 256)  # Default, will be updated by DesignWindow

        self._preview_request_id: int = 0
        self._preview_last_frame_id: int = -1
        self._preview_dirty: bool = False
        self._preview_send_timer = QTimer(self)
        self._preview_send_timer.setInterval(33)
        self._preview_send_timer.timeout.connect(self._flushPreviewRequest)
        self._preview_send_timer.start()

    def state(self) -> DesignSessionState:
        return self._state

    def setPreviewSize(self, width: int, height: int) -> None:
        """Set the preview widget size for rendering."""
        self._preview_size = (max(16, width), max(16, height))

    def setRemoveBg(self, enabled: bool) -> None:
        self._state.removeBg = bool(enabled)
        # Requirement: toggling bg removal should ONLY update RGBA + mask.
        if self._state.imagePath is None:
            return
        self._requestPreprocess(mode="bg")

    def setGuidance2dScale(self, value: float) -> None:
        self._state.guidance2dScale = float(value)

    def setGuidance3dScale(self, value: float) -> None:
        self._state.guidance3dScale = float(value)

    def setMinStepPercent(self, value: float) -> None:
        self._state.minStepPercent = float(value)

    def setMaxStepPercent(self, value: float) -> None:
        self._state.maxStepPercent = float(value)

    def setResolution(self, width: int, height: int) -> None:
        self._state.resolution = (int(width), int(height))

    def setGuidanceType(self, guidance_type: str) -> None:
        self._state.guidanceType = str(guidance_type)

    def setMaxStep(self, max_step: int) -> None:
        self._state.maxStep = int(max_step)

    def setPrompt(self, prompt: str) -> None:
        self._state.prompt = str(prompt or "")

    def setImage(self, image_path: Path) -> None:
        self._state.imagePath = Path(image_path)
        self._state.imageRgbaPath = None
        self._state.maskPath = None
        self._state.depthPath = None
        self._state.stageName = ""
        self._state.stageSaveDir = None
        self._state.prompt = ""
        self.promptChanged.emit("")
        self._coarse_trial_dir = None
        self._refine_trial_dir = None
        self._export_trial_dir = None
        self._export_output_path = None
        self._current_history_record = None
        self._latest_preview_png = None
        self._latest_export_config = {}
        self._emitArtifacts()

        self._requestPreprocess(mode="full")

    def startGeneration(self) -> None:
        if not ENABLE_DS3D_GENERATION:
            self.toastRequested.emit("warning", "生成算法暂时停用（待修复），已阻止启动。")
            return
        if not self._ensureDependenciesReady():
            return
        if self._runner.isRunning():
            self.toastRequested.emit("warning", "已有任务运行中，请稍候或先停止。")
            return
        if not self._state.imagePath:
            self.toastRequested.emit("warning", "请先选择一张图片。")
            return
        if not self._state.imageRgbaPath:
            self.toastRequested.emit("warning", "预处理尚未完成，请稍等。")
            return

        self._startCoarse()

    def stop(self) -> None:
        try:
            self._runner.stop()
        except Exception:
            pass

    def setCamera(self, cam: CameraOrbitState) -> None:
        self._camera = cam
        self._preview_dirty = True
        self.logLineEmitted.emit("debug", f"[Preview] 相机更新 az={cam.azimuthDeg:.1f}, el={cam.elevationDeg:.1f}")

    def setDragging(self, dragging: bool) -> None:
        is_dragging = bool(dragging)
        if self._is_dragging != is_dragging:
            self._is_dragging = is_dragging
            self._preview_dirty = True
            self.logLineEmitted.emit("debug", f"[Preview] 拖动状态: {is_dragging}")

    def setRenderMode(self, mode: str) -> None:
        """Set the preview render mode (rgb/normal/wireframe/pbr)."""
        normalized = str(mode or "rgb").strip().lower() or "rgb"
        if normalized not in {"rgb", "normal", "wireframe", "pbr"}:
            normalized = "rgb"
        self._render_mode = normalized
        self._preview_dirty = True

    def hasGeneratedModel(self) -> bool:
        """Check if a generated model exists."""
        if self._refine_trial_dir is not None:
            refine_ckpt = self._refine_trial_dir / "ckpts" / "last.ckpt"
            if refine_ckpt.exists():
                return True
        if self._state.stageSaveDir is None:
            return False
        model_dir = self._state.stageSaveDir
        return (
            (model_dir / "mesh.ply").exists()
            or (model_dir / "model.ply").exists()
            or any(model_dir.rglob("*.obj"))
        )

    def getExportOutputDir(self) -> Path:
        """Get the default export output directory."""
        export_dir = self._paths.baseDir / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        return export_dir

    # ---------- history methods ----------
    def getHistoryRecords(self) -> list[dict[str, Any]]:
        """Get list of history records for the history panel."""
        return self._history_service.get_history_records()

    def loadHistoryMetadata(self, record_path: Path) -> Optional[dict]:
        """Load metadata from a history record."""
        return self._history_service.load_metadata(Path(record_path))

    def deleteHistoryRecord(self, record_path: Path) -> bool:
        """Delete a history record directory."""
        try:
            deleted = self._history_service.delete_history_folder(Path(record_path))
            if deleted:
                if self._current_history_record == Path(record_path):
                    self._current_history_record = None
                self.historyUpdated.emit()
            return deleted
        except Exception:
            return False

    def clearAllHistory(self) -> int:
        """Clear all history records. Returns count of deleted records."""
        count = self._history_service.clear_all_history()
        self._current_history_record = None
        self.historyUpdated.emit()
        return count

    def _imageToPngBytes(self, image: QImage) -> Optional[bytes]:
        if image.isNull():
            return None
        byte_array = QByteArray()
        buffer = QBuffer(byte_array)
        if not buffer.open(QIODevice.OpenModeFlag.WriteOnly):
            return None
        try:
            if not image.save(buffer, "PNG"):
                return None
        finally:
            buffer.close()
        return bytes(byte_array)

    def _loadImageAsPngBytes(self, path: Optional[Path]) -> Optional[bytes]:
        if path is None or not path.exists():
            return None
        image = QImage(str(path))
        return self._imageToPngBytes(image)

    def _buildHistoryMetadata(self, *, export_path: Optional[Path] = None) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "prompt": self._state.prompt,
            "remove_bg": self._state.removeBg,
            "generation": {
                "guidance_2d_scale": self._state.guidance2dScale,
                "guidance_3d_scale": self._state.guidance3dScale,
                "min_step_percent": self._state.minStepPercent,
                "max_step_percent": self._state.maxStepPercent,
                "resolution": list(self._state.resolution),
                "guidance_type": self._state.guidanceType,
                "max_step": self._state.maxStep,
            },
            "paths": {
                "image": str(self._state.imagePath) if self._state.imagePath else "",
                "rgba": str(self._state.imageRgbaPath) if self._state.imageRgbaPath else "",
                "mask": str(self._state.maskPath) if self._state.maskPath else "",
                "depth": str(self._state.depthPath) if self._state.depthPath else "",
                "coarse_trial_dir": str(self._coarse_trial_dir) if self._coarse_trial_dir else "",
                "refine_trial_dir": str(self._refine_trial_dir) if self._refine_trial_dir else "",
                "export_trial_dir": str(self._export_trial_dir) if self._export_trial_dir else "",
                "export_output_path": str(export_path) if export_path else "",
            },
            "config": dict(self._latest_export_config),
        }
        return metadata

    def _persistHistoryRecord(self, *, export_path: Optional[Path] = None) -> None:
        preview_png = self._latest_preview_png or self._loadImageAsPngBytes(self._state.imagePath)
        if preview_png is None:
            return

        input_thumbnail = self._loadImageAsPngBytes(self._state.imagePath)
        input_name = self._state.imagePath.stem if self._state.imagePath else "untitled"
        metadata = self._buildHistoryMetadata(export_path=export_path)

        if self._current_history_record is None or not self._current_history_record.exists():
            self._current_history_record = self._history_service.create_history_record(
                input_image_name=input_name,
                preview_image_data=preview_png,
                input_thumbnail_data=input_thumbnail,
                metadata=metadata,
            )
        else:
            self._history_service.save_preview_image(self._current_history_record, preview_png)
            if input_thumbnail is not None:
                self._history_service.save_input_thumbnail(self._current_history_record, input_thumbnail)
            self._history_service.save_metadata(self._current_history_record, metadata)

        self.historyUpdated.emit()

    def _findLatestExportPath(self) -> Optional[Path]:
        search_roots = [p for p in [self._export_trial_dir, self._refine_trial_dir] if p is not None]
        matches: list[Path] = []
        for root in search_roots:
            save_dir = root / "save"
            if not save_dir.exists():
                continue
            matches.extend(save_dir.rglob("model.obj"))
            matches.extend(save_dir.rglob("*.obj"))
        if not matches:
            return None
        matches = sorted(
            {p.resolve() for p in matches if p.exists()},
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return matches[0] if matches else None

    # ---------- subprocess flows ----------
    def _modelRoot(self) -> Path:
        # DS3D deps are expected directly under: <cachedir>/{stable-diffusion-v1-5, stable-zero123, blip-image-captioning-large}
        # (where <cachedir> is AppConfig.cacheDir and Model Hub downloads to the same root)
        return self._paths.modelsDir.resolve()

    def _ensureDependenciesReady(self) -> bool:
        root = self._modelRoot()
        hf_cache = self._paths.hfCacheDir.resolve()

        def _find_latest_snapshot(repo_id: str) -> Optional[Path]:
            try:
                models_dir = (hf_cache / "hub" / f"models--{repo_id.replace('/', '--')}").resolve()
                snapshots = models_dir / "snapshots"
                if not snapshots.exists():
                    return None
                candidates = []
                for p in snapshots.iterdir():
                    try:
                        if p.is_dir():
                            candidates.append(p)
                    except OSError:
                        continue
                if not candidates:
                    return None
                # newest mtime first
                candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
                return candidates[0]
            except Exception:
                return None

        def _missing_files(base: Path, key: str) -> list[str]:
            if key in {"sd15", "zero123"}:
                req = [
                    "model_index.json",
                    "unet/config.json",
                    "vae/config.json",
                    "scheduler/scheduler_config.json",
                ]
                return [r for r in req if not (base / r).exists()]
            if key == "blip":
                miss: list[str] = []
                if not any((base / f).exists() for f in ["pytorch_model.bin", "model.safetensors"]):
                    miss.append("pytorch_model.bin|model.safetensors")
                for r in ["config.json", "preprocessor_config.json"]:
                    if not (base / r).exists():
                        miss.append(r)
                return miss
            return ["<unknown_key>"]

        repo_by_key = {
            "sd15": "runwayml/stable-diffusion-v1-5",
            "zero123": "ashawkey/stable-zero123-diffusers",
            "blip": "Salesforce/blip-image-captioning-large",
        }
        local_dir_by_key = {
            "sd15": root / "stable-diffusion-v1-5",
            "zero123": root / "stable-zero123",
            "blip": root / "blip-image-captioning-large",
        }

        missing_keys: list[str] = []
        details: list[str] = []
        for key in ["sd15", "zero123", "blip"]:
            local_dir = local_dir_by_key[key]
            local_missing = _missing_files(local_dir, key) if local_dir.exists() else ["<dir>"]
            if not local_missing:
                continue

            snap = _find_latest_snapshot(repo_by_key[key])
            if snap is not None and snap.exists():
                snap_missing = _missing_files(snap, key)
                if not snap_missing:
                    continue
                missing_keys.append(key)
                details.append(f"{key}@hf:缺{';'.join(snap_missing)}")
            else:
                missing_keys.append(key)
                details.append(f"{key}@local:缺{';'.join(local_missing)}")

        if missing_keys:
            more = ("；" + " ".join(details)) if details else ""
            self.toastRequested.emit(
                "error",
                "DS3D 依赖未就绪（请先在 Model Hub 下载）："
                + ", ".join(missing_keys)
                + f"；当前 model_root={root}{more}",
            )
            return False
        return True

    def areDependenciesReady(self) -> bool:
        """Public method to check if dependencies are ready without showing toast messages.

        Returns True if all dependencies are ready, False otherwise.
        """
        root = self._modelRoot()
        hf_cache = self._paths.hfCacheDir.resolve()

        def _find_latest_snapshot(repo_id: str) -> Optional[Path]:
            try:
                models_dir = (hf_cache / "hub" / f"models--{repo_id.replace('/', '--')}").resolve()
                snapshots = models_dir / "snapshots"
                if not snapshots.exists():
                    return None
                candidates = []
                for p in snapshots.iterdir():
                    try:
                        if p.is_dir():
                            candidates.append(p)
                    except OSError:
                        continue
                if not candidates:
                    return None
                candidates.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
                return candidates[0]
            except Exception:
                return None

        def _missing_files(base: Path, key: str) -> list[str]:
            if key in {"sd15", "zero123"}:
                req = [
                    "model_index.json",
                    "unet/config.json",
                    "vae/config.json",
                    "scheduler/scheduler_config.json",
                ]
                return [r for r in req if not (base / r).exists()]
            if key == "blip":
                miss: list[str] = []
                if not any((base / f).exists() for f in ["pytorch_model.bin", "model.safetensors"]):
                    miss.append("pytorch_model.bin|model.safetensors")
                for r in ["config.json", "preprocessor_config.json"]:
                    if not (base / r).exists():
                        miss.append(r)
                return miss
            return ["<unknown_key>"]

        repo_by_key = {
            "sd15": "runwayml/stable-diffusion-v1-5",
            "zero123": "ashawkey/stable-zero123-diffusers",
            "blip": "Salesforce/blip-image-captioning-large",
        }
        local_dir_by_key = {
            "sd15": root / "stable-diffusion-v1-5",
            "zero123": root / "stable-zero123",
            "blip": root / "blip-image-captioning-large",
        }

        for key in ["sd15", "zero123", "blip"]:
            local_dir = local_dir_by_key[key]
            local_missing = _missing_files(local_dir, key) if local_dir.exists() else ["<dir>"]
            if not local_missing:
                continue

            snap = _find_latest_snapshot(repo_by_key[key])
            if snap is not None and snap.exists():
                snap_missing = _missing_files(snap, key)
                if not snap_missing:
                    continue
                return False
            else:
                return False

        return True

    def _cfgPath(self, name: str) -> Path:
        return (
            self._project_root
            / "application"
            / "Scripts"
            / "algorithm"
            / "DS3D"
            / "configs"
            / name
        )

    def _applyCoarseYamlToState(self) -> None:
        """Align session defaults with ui_coarse.yaml (single source of truth)."""
        try:
            from designer.services.ds3d_ui_defaults import stage_panel_defaults

            defaults = stage_panel_defaults("coarse", self._cfgPath("ui_coarse.yaml"))
            if defaults is None:
                return
            self._state.guidance2dScale = defaults.guidance2d_scale
            self._state.guidance3dScale = defaults.guidance3d_scale
            self._state.minStepPercent = defaults.min_step_percent
            self._state.maxStepPercent = defaults.max_step_percent
            self._state.resolution = (defaults.resolution, defaults.resolution)
            self._state.maxStep = defaults.max_step
        except Exception:
            pass

    def _startPreprocessOnly(self) -> None:
        assert self._state.imagePath is not None
        if not self._ensureDependenciesReady():
            return
        self._pending_action = "preprocess_full"
        self.preprocessRunningChanged.emit(True)

        spec = DS3DJobSpec(
            jobId=f"pp_{uuid4().hex[:8]}",
            imagePath=self._state.imagePath,
            configPath=self._cfgPath("ui_coarse.yaml"),
            modelRoot=self._modelRoot(),
            outputDir=(self._state.jobRootDir / "preprocess"),
            gpu="0",
            mode="train",
            preprocessOnly=True,
            enableDepth=True,
            enableNormal=False,
            enableBlip=True,
            overrides=[],
            enableBgRemove=bool(self._state.removeBg),
        )
        try:
            self._runner.start(spec)
            self.toastRequested.emit("info", "开始预处理：生成 prompt / 深度")
        except Exception as exc:  # noqa: BLE001
            self.preprocessRunningChanged.emit(False)
            self.toastRequested.emit("error", f"预处理启动失败：{exc}")

    def _startBgOnlyPreprocess(self) -> None:
        assert self._state.imagePath is not None
        if not self._ensureDependenciesReady():
            return
        self._pending_action = "preprocess_bg"
        self.preprocessRunningChanged.emit(True)

        spec = DS3DJobSpec(
            jobId=f"ppbg_{uuid4().hex[:8]}",
            imagePath=self._state.imagePath,
            configPath=self._cfgPath("ui_coarse.yaml"),
            modelRoot=self._modelRoot(),
            outputDir=(self._state.jobRootDir / "preprocess"),
            gpu="0",
            mode="train",
            preprocessOnly=True,
            # Requirement: do NOT regenerate depth/normal/prompt on bg toggle.
            enableDepth=False,
            enableNormal=False,
            enableBlip=False,
            overrides=[],
            enableBgRemove=bool(self._state.removeBg),
        )
        try:
            self._runner.start(spec)
            self.toastRequested.emit("info", "开始预处理：更新 RGBA / Mask")
        except Exception as exc:  # noqa: BLE001
            self.preprocessRunningChanged.emit(False)
            self.toastRequested.emit("error", f"预处理启动失败：{exc}")

    def _requestPreprocess(self, *, mode: str) -> None:
        """Request preprocess. mode=full|bg."""
        mode = str(mode or "")
        if mode not in {"full", "bg"}:
            mode = "full"
        if self._state.imagePath is None:
            return
        # If a preprocess is running, stop first and queue the latest request.
        if self._runner.isRunning() and self._pending_action.startswith("preprocess"):
            self._queued_preprocess = mode
            try:
                self._runner.stop()
            except Exception:
                pass
            return
        if mode == "bg":
            self._startBgOnlyPreprocess()
        else:
            self._startPreprocessOnly()

    def _startCoarse(self) -> None:
        self._pending_action = "coarse"
        self._setGenerationRunning(True)
        self._preview_dirty = True
        self._render_mode = "rgb"
        job_id = f"coarse_{uuid4().hex[:8]}"
        self._coarse_job_id = job_id
        self._state.stageName = "coarse"
        self.stageUiChanged.emit("coarse")

        overrides: list[str] = []
        if self._state.prompt.strip():
            overrides.append(f"prompt={self._state.prompt.strip()}")
        overrides.append(f"max_step={self._state.maxStep}")

        spec = DS3DJobSpec(
            jobId=job_id,
            imagePath=self._state.imagePath,
            configPath=self._cfgPath("ui_coarse.yaml"),
            modelRoot=self._modelRoot(),
            outputDir=(self._state.jobRootDir / "runs"),
            gpu="0",
            mode="train",
            preprocessOnly=False,
            overrides=overrides,
            enableBgRemove=bool(self._state.removeBg),
        )

        # We know trial_dir = outputDir / tag(jobId)
        self._coarse_trial_dir = spec.outputDir / job_id
        self._state.stageSaveDir = self._coarse_trial_dir / "save"

        try:
            self._runner.start(spec)
            self.toastRequested.emit("info", "开始 coarse 优化")
        except Exception as exc:  # noqa: BLE001
            self._setGenerationRunning(False)
            self.toastRequested.emit("error", f"coarse 启动失败：{exc}")

    def _startRefine(self) -> None:
        if not self._coarse_trial_dir:
            self.toastRequested.emit("error", "未找到 coarse 输出目录，无法进入 refine。")
            return
        coarse_ckpt = self._coarse_trial_dir / "ckpts" / "last.ckpt"
        if not coarse_ckpt.exists():
            self.toastRequested.emit("error", f"未找到 coarse checkpoint：{coarse_ckpt}")
            return

        self._pending_action = "refine"
        self._setGenerationRunning(True)
        self._preview_dirty = True
        self._render_mode = "rgb"
        job_id = f"refine_{uuid4().hex[:8]}"
        self._refine_job_id = job_id
        self._state.stageName = "refine"
        self.stageUiChanged.emit("refine")

        overrides: list[str] = [
            f"system.geometry_convert_from={coarse_ckpt.as_posix()}",
        ]
        if self._state.prompt.strip():
            overrides.append(f"prompt={self._state.prompt.strip()}")
        overrides.append(f"max_step={self._state.maxStep}")

        spec = DS3DJobSpec(
            jobId=job_id,
            imagePath=self._state.imagePath,
            configPath=self._cfgPath("ui_refine.yaml"),
            modelRoot=self._modelRoot(),
            outputDir=(self._state.jobRootDir / "runs"),
            gpu="0",
            mode="train",
            preprocessOnly=False,
            overrides=overrides,
            enableBgRemove=bool(self._state.removeBg),
        )
        self._refine_trial_dir = spec.outputDir / job_id
        self._state.stageSaveDir = self._refine_trial_dir / "save"

        try:
            self._runner.start(spec)
            self.toastRequested.emit("info", "开始 refine 优化")
        except Exception as exc:  # noqa: BLE001
            self._setGenerationRunning(False)
            self.toastRequested.emit("error", f"refine 启动失败：{exc}")

    # ---------- realtime preview ----------
    def _flushPreviewRequest(self) -> None:
        if not self._preview_dirty:
            return
        if not self._runner.isRunning():
            return
        self._preview_request_id += 1
        payload = self._buildPreviewPayload(self._preview_request_id)
        ok = self._runner.sendPreviewRequest(payload)
        if ok:
            self._preview_dirty = False
            self.logLineEmitted.emit("debug", f"[Preview] 发送预览请求 id={self._preview_request_id}, az={self._camera.azimuthDeg:.1f}")

    def _buildPreviewPayload(self, request_id: int) -> dict[str, object]:
        # Use actual preview widget size
        width, height = self._preview_size

        # Dragging mode aims for responsiveness; idle mode restores quality.
        if self._is_dragging:
            # Scale down for dragging performance
            scale = min(64 / max(width, height), 1.0)
            render_width = max(16, int(width * scale))
            render_height = max(16, int(height * scale))
            samples, ray_batch = 24, 12000
        else:
            render_width, render_height = width, height
            samples, ray_batch = 96, 80000

        return {
            "type": "preview_request",
            "requestId": int(request_id),
            "azimuthDeg": float(self._camera.azimuthDeg),
            "elevationDeg": float(self._camera.elevationDeg),
            "distance": float(self._camera.distance),
            "fovyDeg": float(self._camera.fovyDeg),
            "isDragging": bool(self._is_dragging),
            "width": int(render_width),
            "height": int(render_height),
            "numSamplesPerRay": int(samples),
            "maxRayBatch": int(ray_batch),
            "renderMode": self._render_mode,
        }

    def _onPreviewFrame(self, _job_id: str, payload_obj: object) -> None:
        try:
            payload = dict(payload_obj)  # type: ignore[arg-type]
            meta = payload.get("meta")
            if isinstance(meta, dict):
                frame_id = int(meta.get("requestId", -1))
                if frame_id < self._preview_last_frame_id:
                    self.logLineEmitted.emit("debug", f"[Preview] 丢弃旧帧 id={frame_id}, last={self._preview_last_frame_id}")
                    return
                self._preview_last_frame_id = frame_id
            jpeg = payload.get("jpeg")
            if not isinstance(jpeg, (bytes, bytearray)):
                return
            img = QImage.fromData(bytes(jpeg), "JPG")
            if img.isNull():
                return
            png_bytes = self._imageToPngBytes(img)
            if png_bytes is not None:
                self._latest_preview_png = png_bytes
            self.logLineEmitted.emit("debug", f"[Preview] 收到帧 id={frame_id}, size={img.width()}x{img.height()}")
            self.frameReady.emit(img)
        except Exception:
            return

    # ---------- DS3D job runner events ----------
    def _onStageChanged(self, _job_id: str, stage_name: str) -> None:  # noqa: ARG002
        # Forward as progress text only; UI stage (coarse/refine) is handled by controller state.
        if stage_name:
            self.progressUiChanged.emit(0, 0, stage_name)

    def _onProgressChanged(self, _job_id: str, stage: str, current: int, total: int, message: str) -> None:  # noqa: ARG002
        msg = message or stage
        self.progressUiChanged.emit(int(current), int(total), str(msg))

    def _onArtifact(self, job_id: str, kind: str, path_or_value: str) -> None:
        kind = str(kind or "")
        val = str(path_or_value or "")
        if kind == "prompt":
            self._state.prompt = val
            self.promptChanged.emit(val)
        elif kind == "image_rgba":
            self._state.imageRgbaPath = Path(val)
        elif kind == "image_input":
            self._state.imagePath = Path(val)
        elif kind == "mask":
            self._state.maskPath = Path(val)
        elif kind == "depth":
            self._state.depthPath = Path(val)
        elif kind == "trial_dir":
            trial_dir = Path(val)
            if job_id == self._coarse_job_id:
                self._coarse_trial_dir = trial_dir
            elif job_id == self._refine_job_id:
                self._refine_trial_dir = trial_dir
                self._state.stageSaveDir = trial_dir / "save"
            elif job_id == self._export_job_id:
                self._export_trial_dir = trial_dir
        self._emitArtifacts()

    def _emitArtifacts(self) -> None:
        payload = {
            "image": str(self._state.imagePath or ""),
            "rgba": str(self._state.imageRgbaPath or ""),
            "mask": str(self._state.maskPath or ""),
            "depth": str(self._state.depthPath or ""),
        }
        self.artifactsChanged.emit(payload)

    def _onLog(self, _job_id: str, level: str, message: str) -> None:  # noqa: ARG002
        lvl = str(level or "")
        msg = str(message or "")
        self.logLineEmitted.emit(lvl, msg)
        if lvl in {"stderr"}:
            self.toastRequested.emit("debug", msg)

    def _onError(self, _job_id: str, message: str, details: str) -> None:  # noqa: ARG002
        if self._pending_action.startswith("preprocess"):
            self.preprocessRunningChanged.emit(False)
            self._pending_action = ""
        if self._pending_action in {"coarse", "refine"}:
            self._setGenerationRunning(False)
            self._pending_action = ""
            self._state.stageName = ""
            self.stageUiChanged.emit("idle")
        if details:
            self.toastRequested.emit("error", f"{message}：{details}")
        else:
            self.toastRequested.emit("error", message)
        if self._pending_action == "export":
            self._pending_action = ""
            self._setExportRunning(False)
            self.exportCompleted.emit(False, None)

    def _onFinished(self, job_id: str, exit_code: int) -> None:
        if exit_code != 0:
            self.toastRequested.emit("error", f"任务失败：{job_id} (exit={exit_code})")
            if self._pending_action.startswith("preprocess"):
                self.preprocessRunningChanged.emit(False)
                self._pending_action = ""
                if self._queued_preprocess:
                    mode = self._queued_preprocess
                    self._queued_preprocess = ""
                    self._requestPreprocess(mode=mode)
            if self._pending_action in {"coarse", "refine"}:
                self._setGenerationRunning(False)
                self._pending_action = ""
                self._state.stageName = ""
                self.stageUiChanged.emit("idle")
                self.generationCompleted.emit(False)
            if self._pending_action == "export":
                self._pending_action = ""
                self._setExportRunning(False)
                self.exportCompleted.emit(False, None)
            return

        if self._pending_action in {"preprocess_full", "preprocess_bg"}:
            self.toastRequested.emit("info", "预处理完成")
            self.preprocessRunningChanged.emit(False)
            self._pending_action = ""
            if self._queued_preprocess:
                mode = self._queued_preprocess
                self._queued_preprocess = ""
                self._requestPreprocess(mode=mode)
            return

        if self._pending_action == "coarse" and job_id == self._coarse_job_id:
            self.toastRequested.emit("info", "coarse 完成，进入 refine")
            self._pending_action = ""
            self._startRefine()
            return

        if self._pending_action == "refine" and job_id == self._refine_job_id:
            self.toastRequested.emit("info", "refine 完成")
            self._pending_action = ""
            self._state.stageName = "done"
            self.stageUiChanged.emit("done")
            self._setGenerationRunning(False)
            try:
                self._persistHistoryRecord()
            except Exception as exc:
                self.logLineEmitted.emit("warning", f"保存历史记录失败：{exc}")
            self.generationCompleted.emit(True)
            return

        # Handle export completion
        if self._pending_action == "export" and job_id == self._export_job_id:
            self.toastRequested.emit("info", "导出完成")
            self._pending_action = ""
            self._setExportRunning(False)
            export_path = self._findLatestExportPath()
            if export_path is not None and export_path.exists():
                self._export_output_path = export_path
                try:
                    self._persistHistoryRecord(export_path=export_path)
                except Exception as exc:
                    self.logLineEmitted.emit("warning", f"更新历史记录失败：{exc}")
                self.exportCompleted.emit(True, export_path)
            else:
                self.exportCompleted.emit(False, None)
            return

    def _setGenerationRunning(self, running: bool) -> None:
        r = bool(running)
        if self._generation_running == r:
            return
        self._generation_running = r
        self.generationRunningChanged.emit(r)

    # ---------- export methods ----------
    def startExport(self, config: dict) -> None:
        """Start the export process with the given configuration.

        Args:
            config: Export configuration dictionary with keys:
                - remesh_type: str (none/triangle/quad)
                - remesh_vertex_count: int (-1 for original)
                - remesh_smooth_iter: int
                - remesh_crease_angle: float (-1 for auto)
                - remesh_align_to_boundaries: bool
        """
        if not ENABLE_DS3D_EXPORT:
            # Fallback to simulated export
            self._startSimulatedExport(config)
            return

        if self._runner.isRunning():
            self.toastRequested.emit("warning", "已有任务运行中，请稍候或先停止。")
            return

        if not self._refine_trial_dir:
            self.toastRequested.emit("error", "未找到 refine 输出目录，无法导出。")
            return

        refine_ckpt = self._refine_trial_dir / "ckpts" / "last.ckpt"
        if not refine_ckpt.exists():
            self.toastRequested.emit("error", f"未找到 refine checkpoint：{refine_ckpt}")
            return

        self._pending_action = "export"
        self._setExportRunning(True)

        job_id = f"export_{uuid4().hex[:8]}"
        self._export_job_id = job_id
        self._latest_export_config = dict(config)

        # Create export output directory
        export_output_dir = self._refine_trial_dir / "export"
        export_output_dir.mkdir(parents=True, exist_ok=True)
        self._export_trial_dir = export_output_dir / job_id

        # Map UI config to exporter config
        remesh_type = config.get("remesh_type", "none")
        vertex_count = config.get("remesh_vertex_count", -1)
        smooth_iter = config.get("remesh_smooth_iter", 2)
        crease_angle = config.get("remesh_crease_angle", -1.0)
        align_to_boundaries = config.get("remesh_align_to_boundaries", False)

        # Build overrides to resume from refine checkpoint
        overrides = [
            f"system.geometry_convert_from={refine_ckpt.as_posix()}",
            f"resume={refine_ckpt.as_posix()}",
        ]

        # Add prompt if available
        if self._state.prompt.strip():
            overrides.append(f"prompt={self._state.prompt.strip()}")

        spec = DS3DJobSpec(
            jobId=job_id,
            imagePath=self._state.imagePath,
            configPath=self._cfgPath("ui_refine.yaml"),
            modelRoot=self._modelRoot(),
            outputDir=export_output_dir,
            gpu="0",
            mode="export",
            preprocessOnly=False,
            overrides=overrides,
            enableBgRemove=False,
            enableDepth=False,
            enableNormal=False,
            enableBlip=False,
            # Export configuration
            exportRemeshType=remesh_type,
            exportVertexCount=vertex_count,
            exportSmoothIter=smooth_iter,
            exportCreaseAngle=crease_angle,
            exportAlignToBoundaries=align_to_boundaries,
            exportFormat="obj-mtl",
            exportTextureSize=1024,
            exportSaveName="model",
            resumeCheckpoint=refine_ckpt,
        )

        try:
            self._runner.start(spec)
            self.toastRequested.emit("info", "开始导出模型")
            self.exportProgressChanged.emit("正在导出…")
        except Exception as exc:  # noqa: BLE001
            self._setExportRunning(False)
            self.toastRequested.emit("error", f"导出启动失败：{exc}")

    def _startSimulatedExport(self, config: dict) -> None:
        """Fallback simulated export when DS3D export is disabled."""
        # Use QTimer to simulate export progress
        self._export_progress = 0
        self._export_timer = QTimer(self)
        self._export_timer.timeout.connect(self._updateSimulatedExportProgress)
        self._export_timer.start(100)  # Update every 100ms
        self._setExportRunning(True)
        self.exportProgressChanged.emit("正在导出…")

    def _updateSimulatedExportProgress(self) -> None:
        self._export_progress += 5
        if self._export_progress >= 100:
            self._export_timer.stop()
            self._setExportRunning(False)
            # Get export output path
            export_dir = self.getExportOutputDir()
            export_path = export_dir / "model.obj"
            self._export_output_path = export_path
            self.exportCompleted.emit(True, export_path)
        else:
            self.exportProgressChanged.emit(f"正在导出… {self._export_progress}%")

    def _setExportRunning(self, running: bool) -> None:
        r = bool(running)
        if self._export_running == r:
            return
        self._export_running = r
        self.exportRunningChanged.emit(r)

    def isExportRunning(self) -> bool:
        """Check if an export is currently running."""
        return self._export_running

    def getExportOutputPath(self) -> Optional[Path]:
        """Get the path to the last exported model."""
        return self._export_output_path
