from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import os

from ds3d_api.events import EventEmitter
from ds3d_api.paths import ModelPaths, resolveDependencyDir, resolveModelPaths
from ds3d_api.pl_callbacks import JsonlTrainProgressCallback, PreviewRenderCallback
from ds3d_api.preview_socket import PreviewSocketServer
from ds3d_api.preprocess.pipeline import PreprocessResult, runPreprocess


@dataclass(frozen=True, slots=True)
class JobRequest:
    jobId: str
    imagePath: Path
    configPath: Path
    modelRoot: Path
    outputDir: Path
    gpu: str
    mode: str  # train/test/export
    overrides: Sequence[str]
    preprocessOnly: bool = False
    enableBgRemove: bool = True
    enableDepth: bool = True
    enableNormal: bool = True
    enableBlip: bool = True


@dataclass(frozen=True, slots=True)
class JobResult:
    outputDir: Path
    preprocess: PreprocessResult


def runJob(req: JobRequest) -> JobResult:
    emitter = EventEmitter(jobId=req.jobId)
    emitter.stage("resolve_models")
    # Use app config as the single source of Hugging Face cache dir.
    try:
        from shared.app_config import AppConfigStore  # type: ignore
    except Exception:
        AppConfigStore = None  # type: ignore[misc,assignment]

    hf_cache_dir: Path | None = None
    if AppConfigStore is not None:
        cfg = AppConfigStore().load()
        hf_cache_dir = cfg.huggingfaceCacheDir

    model_paths: ModelPaths = resolveModelPaths(req.modelRoot, hf_cache_dir=hf_cache_dir)
    model_paths.hfCacheDir.mkdir(parents=True, exist_ok=True)

    # Preprocess
    preprocess_dir = req.outputDir / "preprocess"
    pp = runPreprocess(
        emitter=emitter,
        model_paths=model_paths,
        input_image=req.imagePath,
        work_dir=preprocess_dir,
        enable_bg_remove=bool(req.enableBgRemove),
        enable_depth=bool(req.enableDepth),
        enable_blip=bool(req.enableBlip),
    )

    if req.preprocessOnly:
        emitter.log("info", "preprocess_only:done")
        return JobResult(outputDir=req.outputDir, preprocess=pp)

    emitter.stage("run_ds3d")
    preview_server = PreviewSocketServer(emitter)
    preview_server.start()
    try:
        # Ensure CUDA env (worker sets GPU string).
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(req.gpu)
        n_gpus = len(str(req.gpu).split(","))

        # Make local-only model overrides (root + conventions).
        overrides = list(req.overrides)
        sd_dir = resolveDependencyDir(req.modelRoot, "sd15", hf_cache_dir=model_paths.hfCacheDir)
        z123_dir = resolveDependencyDir(
            req.modelRoot, "zero123", hf_cache_dir=model_paths.hfCacheDir
        )
        sd_path = sd_dir.as_posix()
        z123_path = z123_dir.as_posix()
        overrides += [
            f"system.prompt_processor.pretrained_model_name_or_path={sd_path}",
            f"system.guidance.pretrained_model_name_or_path={sd_path}",
            f"system.guidance_3d.pretrained_model_name_or_path={z123_path}",
            f"image_path={pp.imageRgbaPath.as_posix()}",
            f"exp_root_dir={req.outputDir.as_posix()}",
            f"tag={req.jobId}",
        ]
        if pp.prompt and not any(x.startswith("prompt=") for x in overrides):
            overrides.append(f"prompt={pp.prompt}")

        # Import DS3D facade locally to avoid import side effects during worker bootstrap.
        import run as ds3d_run  # type: ignore

        algo = ds3d_run.DS3DAlgorithm(verbose=False, typecheck=False)
        cfg = algo.build_cfg(str(req.configPath), overrides, n_gpus=n_gpus)

        # Adapter: make our callback a Lightning Callback instance without importing PL at module import time.
        from pytorch_lightning.callbacks import Callback

        class _Adapter(Callback):
            def __init__(self, inner) -> None:
                super().__init__()
                self._inner = inner

            def on_train_start(self, trainer, pl_module) -> None:  # noqa: ANN001
                return self._inner.on_train_start(trainer, pl_module)

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: ANN001
                return self._inner.on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)

            def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:  # noqa: ANN001
                fn = getattr(self._inner, "on_train_batch_start", None)
                if callable(fn):
                    return fn(trainer, pl_module, batch, batch_idx)
                return None

        progress_cb = _Adapter(JsonlTrainProgressCallback(emitter))
        preview_cb = _Adapter(PreviewRenderCallback(preview_server))

        trial_dir = algo.run_from_cfg(
            cfg,
            config_path=str(req.configPath),
            mode=req.mode,
            extra_callbacks=[progress_cb, preview_cb],
        )
        emitter.artifact("trial_dir", trial_dir)
        emitter.log("info", "job:done")
        return JobResult(outputDir=req.outputDir, preprocess=pp)
    except Exception as exc:  # noqa: BLE001
        emitter.error("DS3D 运行失败", details=str(exc))
        raise
    finally:
        preview_server.stop()

