from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from uuid import uuid4

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtGui import QImage

from designer.views.preview_widget import CameraOrbitState
from model_hub.services.ds3d_job_runner import DS3DJobRunner, DS3DJobSpec
from model_hub.storage.app_paths import AppPaths


ENABLE_DS3D_GENERATION = True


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

        self._pending_action: str = ""  # preprocess|coarse|refine
        self._queued_preprocess: str = ""  # full|bg
        self._coarse_job_id: Optional[str] = None
        self._refine_job_id: Optional[str] = None
        self._coarse_trial_dir: Optional[Path] = None
        self._refine_trial_dir: Optional[Path] = None
        self._generation_running: bool = False

        self._camera = CameraOrbitState()
        self._is_dragging = False

        self._preview_request_id: int = 0
        self._preview_last_frame_id: int = -1
        self._preview_dirty: bool = False
        self._preview_send_timer = QTimer(self)
        self._preview_send_timer.setInterval(33)
        self._preview_send_timer.timeout.connect(self._flushPreviewRequest)
        self._preview_send_timer.start()

    def state(self) -> DesignSessionState:
        return self._state

    def setRemoveBg(self, enabled: bool) -> None:
        self._state.removeBg = bool(enabled)
        # Requirement: toggling bg removal should ONLY update RGBA + mask.
        if self._state.imagePath is None:
            return
        self._requestPreprocess(mode="bg")

    def setPrompt(self, prompt: str) -> None:
        self._state.prompt = str(prompt or "")

    def setImage(self, image_path: Path) -> None:
        self._state.imagePath = Path(image_path)
        self._state.imageRgbaPath = None
        self._state.maskPath = None
        self._state.depthPath = None
        self._state.prompt = ""
        self.promptChanged.emit("")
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

    def setDragging(self, dragging: bool) -> None:
        is_dragging = bool(dragging)
        if self._is_dragging != is_dragging:
            self._is_dragging = is_dragging
            self._preview_dirty = True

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
        job_id = f"coarse_{uuid4().hex[:8]}"
        self._coarse_job_id = job_id
        self._state.stageName = "coarse"
        self.stageUiChanged.emit("coarse")

        overrides: list[str] = []
        if self._state.prompt.strip():
            overrides.append(f"prompt={self._state.prompt.strip()}")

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
        job_id = f"refine_{uuid4().hex[:8]}"
        self._refine_job_id = job_id
        self._state.stageName = "refine"
        self.stageUiChanged.emit("refine")

        overrides: list[str] = [
            f"system.geometry_convert_from={coarse_ckpt.as_posix()}",
        ]
        if self._state.prompt.strip():
            overrides.append(f"prompt={self._state.prompt.strip()}")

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

    def _buildPreviewPayload(self, request_id: int) -> dict[str, object]:
        # Dragging mode aims for responsiveness; idle mode restores quality.
        if self._is_dragging:
            width, height, samples, ray_batch = 64, 64, 24, 12000
        else:
            width, height, samples, ray_batch = 256, 256, 96, 80000
        return {
            "type": "preview_request",
            "requestId": int(request_id),
            "azimuthDeg": float(self._camera.azimuthDeg),
            "elevationDeg": float(self._camera.elevationDeg),
            "distance": float(self._camera.distance),
            "fovyDeg": float(self._camera.fovyDeg),
            "isDragging": bool(self._is_dragging),
            "width": int(width),
            "height": int(height),
            "numSamplesPerRay": int(samples),
            "maxRayBatch": int(ray_batch),
        }

    def _onPreviewFrame(self, _job_id: str, payload_obj: object) -> None:
        try:
            payload = dict(payload_obj)  # type: ignore[arg-type]
            meta = payload.get("meta")
            if isinstance(meta, dict):
                frame_id = int(meta.get("requestId", -1))
                if frame_id < self._preview_last_frame_id:
                    return
                self._preview_last_frame_id = frame_id
            jpeg = payload.get("jpeg")
            if not isinstance(jpeg, (bytes, bytearray)):
                return
            img = QImage.fromData(bytes(jpeg), "JPG")
            if img.isNull():
                return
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

    def _onArtifact(self, _job_id: str, kind: str, path_or_value: str) -> None:  # noqa: ARG002
        kind = str(kind or "")
        val = str(path_or_value or "")
        if kind == "prompt":
            self._state.prompt = val
            self.promptChanged.emit(val)
        elif kind in {"image_rgba", "image_input"}:
            self._state.imageRgbaPath = Path(val)
        elif kind == "mask":
            self._state.maskPath = Path(val)
        elif kind == "depth":
            self._state.depthPath = Path(val)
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
            return

    def _setGenerationRunning(self, running: bool) -> None:
        r = bool(running)
        if self._generation_running == r:
            return
        self._generation_running = r
        self.generationRunningChanged.emit(r)
