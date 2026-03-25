from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import os

from ds3d_api.events import EventEmitter
from ds3d_api.paths import ModelPaths, resolveDependencyDir, resolveModelPaths
from ds3d_api.pl_callbacks import JsonlTrainProgressCallback, PreviewRenderCallback
from ds3d_api.preview_socket import PreviewSocketServer
from ds3d_api.preprocess.pad_utils import PaddingMeta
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
    preprocessDir: Path | None = None  # 复用已有的预处理目录

    # Export configuration (used when mode="export")
    exportRemeshType: str = "none"  # none/triangle/quad
    exportVertexCount: int = -1  # -1 means keep original
    exportSmoothIter: int = 2
    exportCreaseAngle: float = -1.0  # -1 means auto
    exportAlignToBoundaries: bool = False
    exportFormat: str = "obj-mtl"  # obj-mtl or obj
    exportTextureSize: int = 1024
    exportSaveName: str = "model"
    # Resume from checkpoint for export mode
    resumeCheckpoint: Path | None = None


@dataclass(frozen=True, slots=True)
class JobResult:
    outputDir: Path
    preprocess: PreprocessResult


_DEP_ID_TO_KEY: dict[str, str] = {
    "ds3d_sd15": "sd15",
    "ds3d_zero123": "zero123",
    # VSD 复用 Zero123 模型：teacher 和 phi 都从 ds3d_zero123 加载
    # phi 模型通过 LoRA 在线训练，无需独立预训练权重
}

# Known dependency IDs for validation warning
_KNOWN_DEP_IDS: set[str] = set(_DEP_ID_TO_KEY.keys())


def _parseOverrideMap(overrides: Sequence[str]) -> dict[str, str]:
    """Parse override strings into a key-value map.

    Skips malformed entries (no '=', empty key). Warns on duplicates.
    """
    import warnings

    result: dict[str, str] = {}
    seen_keys: set[str] = set()

    for item in overrides:
        text = str(item)
        if "=" not in text:
            warnings.warn(f"跳过无 '=' 的覆盖项: {text[:50]!r}", stacklevel=2)
            continue
        key, value = text.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            warnings.warn(f"跳过空键的覆盖项: {text[:50]!r}", stacklevel=2)
            continue
        if key in seen_keys:
            warnings.warn(f"覆盖键重复，后者覆盖前者: {key}", stacklevel=2)
        seen_keys.add(key)
        result[key] = value

    return result


def _pickOverride(values: dict[str, str], *keys: str) -> str | None:
    for key in keys:
        if key in values:
            return values[key]
    return None


def _isVsdEnabled(values: dict[str, str]) -> bool:
    """VSD 模式仅通过 guidance_type='vsd' 显式启用。"""
    guidance_type = _pickOverride(
        values,
        "system.guidance_3d.guidance_type",
        "guidance_3d.guidance_type",
    )
    return str(guidance_type or "").strip().lower() == "vsd"


def _resolveDependencyKey(dep_id: str, fallback: str) -> str:
    """解析依赖 ID 到目录键。未知 ID 将触发警告并使用回退值。"""
    import warnings

    clean_id = str(dep_id).strip()
    if clean_id in _DEP_ID_TO_KEY:
        return _DEP_ID_TO_KEY[clean_id]
    if clean_id:
        warnings.warn(
            f"未知依赖 ID '{clean_id}'，使用默认 '{fallback}'",
            stacklevel=2,
        )
    return fallback


def _resolveLocalPath(raw: str, model_root: Path, *, allowed_roots: list[Path] | None = None) -> Path:
    """解析用户提供的路径，确保在允许的根目录范围内。

    Args:
        raw: 用户提供的路径字符串
        model_root: 模型根目录
        allowed_roots: 允许的根目录列表（用于安全边界检查）

    Returns:
        解析后的绝对路径

    Raises:
        ValueError: 如果路径超出允许的根目录范围
    """
    path = Path(str(raw).strip()).expanduser()
    if path.is_absolute():
        resolved = path.resolve()
    else:
        resolved = (model_root / path).resolve()

    # 安全检查：确保路径在允许的根目录范围内
    if allowed_roots:
        resolved_normalized = resolved.resolve()
        for root in allowed_roots:
            try:
                resolved_normalized.relative_to(root.resolve())
                return resolved
            except ValueError:
                continue
        raise ValueError(
            f"路径 '{raw}' 解析后 '{resolved}' 超出允许的目录范围。"
            f" 允许的根目录: {[str(r) for r in allowed_roots]}"
        )

    return resolved


def _ensureExists(*, dep_id: str, model_root: Path, path: Path) -> None:
    if path.exists():
        return
    raise FileNotFoundError(
        "本地依赖缺失，无法继续训练："
        f" dependency_id={dep_id},"
        f" modelRoot={model_root.resolve().as_posix()},"
        f" expected_path={path.resolve().as_posix()}"
    )


def _dedupeOverrides(overrides: list[str]) -> list[str]:
    """去重覆盖项，后者覆盖前者。"""
    seen: dict[str, str] = {}
    for item in overrides:
        if "=" in item:
            key, value = item.split("=", 1)
            seen[key.strip()] = value.strip()
        else:
            seen[item] = ""
    return [f"{k}={v}" if v else k for k, v in seen.items()]


def resolveGuidanceModelOverrides(
    *, model_root: Path, hf_cache_dir: Path, user_overrides: Sequence[str]
) -> list[str]:
    values = _parseOverrideMap(user_overrides)
    overrides: list[str] = []

    sd_dep_id = _pickOverride(
        values,
        "system.guidance.sd_dependency_id",
        "guidance.sd_dependency_id",
    ) or "ds3d_sd15"
    sd_key = _resolveDependencyKey(sd_dep_id, "sd15")
    sd_dir = resolveDependencyDir(model_root, sd_key, hf_cache_dir=hf_cache_dir)
    _ensureExists(dep_id=sd_dep_id, model_root=model_root, path=sd_dir)
    sd_path = sd_dir.as_posix()
    overrides += [
        f"system.prompt_processor.pretrained_model_name_or_path={sd_path}",
        f"system.guidance.pretrained_model_name_or_path={sd_path}",
    ]

    is_vsd = _isVsdEnabled(values)
    # VSD 模式复用 Zero123 模型：teacher 和 phi 都从同一个模型加载
    # phi 通过 LoRA 在线训练，无需独立预训练权重
    teacher_dep_id = _pickOverride(
        values,
        "system.guidance_3d.teacher_dependency_id",
        "guidance_3d.teacher_dependency_id",
    ) or "ds3d_zero123"
    teacher_key = _resolveDependencyKey(teacher_dep_id, "zero123")
    teacher_dir = resolveDependencyDir(model_root, teacher_key, hf_cache_dir=hf_cache_dir)
    _ensureExists(dep_id=teacher_dep_id, model_root=model_root, path=teacher_dir)
    overrides.append(
        f"system.guidance_3d.pretrained_model_name_or_path={teacher_dir.as_posix()}"
    )

    if is_vsd:
        # VSD phi 复用 teacher (Zero123) 路径，无需独立模型下载
        # phi 模型会在训练时通过 LoRA 在线学习
        phi_override = _pickOverride(
            values,
            "system.guidance_3d.vsd_phi_model_name_or_path",
            "guidance_3d.vsd_phi_model_name_or_path",
        )
        if phi_override and str(phi_override).strip():
            phi_path = _resolveLocalPath(
                phi_override, model_root, allowed_roots=[model_root, hf_cache_dir]
            )
            _ensureExists(dep_id="user_override", model_root=model_root, path=phi_path)
            overrides.append(
                f"system.guidance_3d.vsd_phi_model_name_or_path={phi_path.as_posix()}"
            )
        # 否则不设置 vsd_phi_model_name_or_path，让 guidance 层使用默认行为（复用 teacher）

    # 去重：自动生成的覆盖项覆盖用户提供的同名项
    return _dedupeOverrides(overrides)


def runJob(req: JobRequest) -> JobResult:
    emitter = EventEmitter(jobId=req.jobId)
    emitter.stage("resolve_models")
    emitter.log("info", f"[DEBUG] 开始解析模型路径: modelRoot={req.modelRoot}")

    # Use app config as the single source of Hugging Face cache dir.
    try:
        from shared.app_config import AppConfigStore  # type: ignore
        emitter.log("info", "[DEBUG] AppConfigStore 加载成功")
    except Exception as e:
        emitter.log("warning", f"[DEBUG] AppConfigStore 加载失败(将使用默认值): {e}")
        AppConfigStore = None  # type: ignore[misc,assignment]

    hf_cache_dir: Path | None = None
    if AppConfigStore is not None:
        try:
            cfg = AppConfigStore().load()
            hf_cache_dir = cfg.huggingfaceCacheDir
            emitter.log("info", f"[DEBUG] HF缓存目录: {hf_cache_dir}")
        except Exception as e:
            emitter.log("warning", f"[DEBUG] 加载AppConfig失败: {e}")

    try:
        model_paths: ModelPaths = resolveModelPaths(req.modelRoot, hf_cache_dir=hf_cache_dir)
        model_paths.hfCacheDir.mkdir(parents=True, exist_ok=True)
        emitter.log("info", f"[DEBUG] 模型路径解析完成: modelRoot={model_paths.modelRoot}, hfCacheDir={model_paths.hfCacheDir}")
    except Exception as e:
        emitter.error("模型路径解析失败", details=str(e))
        raise

    # Preprocess
    preprocess_dir = req.preprocessDir if req.preprocessDir else req.outputDir / "preprocess"

    # 检查是否已有预处理结果
    existing_rgba = preprocess_dir / "image_rgba.png"
    existing_rgba_padded = preprocess_dir / "image_rgba_padded.png"
    existing_depth = preprocess_dir / "depth.png"
    existing_prompt_file = preprocess_dir / "prompt.txt"
    existing_padding_meta = preprocess_dir / "padding_meta.json"

    def _load_existing_preprocess() -> PreprocessResult | None:
        """加载已有的预处理结果"""
        # Prefer padded image if it exists (for images that needed padding)
        rgba_path = existing_rgba_padded if existing_rgba_padded.exists() else existing_rgba
        if not rgba_path.exists():
            return None

        depth_path = existing_depth if existing_depth.exists() else None
        prompt = None
        if existing_prompt_file.exists():
            try:
                prompt = existing_prompt_file.read_text(encoding="utf-8").strip()
            except Exception:
                pass

        # Load padding metadata if available
        padding_meta = PaddingMeta.load(existing_padding_meta) if existing_padding_meta.exists() else None
        if padding_meta:
            emitter.log("info", f"[DEBUG] 加载填充元数据: original={padding_meta.originalWidth}x{padding_meta.originalHeight}")
            original_width = padding_meta.originalWidth
            original_height = padding_meta.originalHeight
        else:
            # No padding metadata means image was already square or was processed before padding feature
            original_width = 0
            original_height = 0

        emitter.log("info", f"[DEBUG] 复用已有预处理结果: rgba={rgba_path}, depth={depth_path}")
        return PreprocessResult(
            imageRgbaPath=rgba_path,
            depthPath=depth_path,
            prompt=prompt,
            originalWidth=original_width,
            originalHeight=original_height,
            paddingMeta=padding_meta,
        )

    # 尝试复用已有预处理结果
    pp = _load_existing_preprocess()

    if pp is None:
        # 没有已有结果，执行预处理
        emitter.log("info", f"[DEBUG] 开始预处理: input={req.imagePath}, bgRemove={req.enableBgRemove}, depth={req.enableDepth}, blip={req.enableBlip}")
        try:
            pp = runPreprocess(
                emitter=emitter,
                model_paths=model_paths,
                input_image=req.imagePath,
                work_dir=preprocess_dir,
                enable_bg_remove=bool(req.enableBgRemove),
                enable_depth=bool(req.enableDepth),
                enable_blip=bool(req.enableBlip),
            )
            # 保存 prompt 到文件以便后续复用
            if pp.prompt:
                try:
                    existing_prompt_file.write_text(pp.prompt, encoding="utf-8")
                except Exception:
                    pass
            emitter.log("info", f"[DEBUG] 预处理完成: rgba={pp.imageRgbaPath}, depth={pp.depthPath}, prompt={pp.prompt[:50] if pp.prompt else 'None'}..., originalSize={pp.originalWidth}x{pp.originalHeight}")
        except Exception as e:
            import traceback
            emitter.error("预处理失败", details=f"{e}\n{traceback.format_exc()}")
            raise
    else:
        emitter.log("info", f"[DEBUG] 跳过预处理，使用已有结果")

    if req.preprocessOnly:
        emitter.log("info", "preprocess_only:done")
        return JobResult(outputDir=req.outputDir, preprocess=pp)

    emitter.stage("run_ds3d")
    emitter.log("info", "[DEBUG] 启动DS3D算法...")

    preview_server = PreviewSocketServer(emitter)
    preview_server.start()
    emitter.log("info", f"[DEBUG] 预览服务器已启动, port={preview_server.port}")

    try:
        # Ensure CUDA env (worker sets GPU string).
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(req.gpu)
        n_gpus = len(str(req.gpu).split(","))
        emitter.log("info", f"[DEBUG] CUDA环境设置: GPU={req.gpu}, n_gpus={n_gpus}")

        # Check CUDA availability
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else "unknown"
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.device_count() > 0 else 0
                emitter.log("info", f"[DEBUG] CUDA可用: device={gpu_name}, memory={gpu_memory:.1f}GB")
            else:
                emitter.log("warning", "[DEBUG] CUDA不可用，将使用CPU（速度会很慢）")
        except Exception as e:
            emitter.log("warning", f"[DEBUG] 检查CUDA状态失败: {e}")

        # Make local-only model overrides (root + conventions).
        emitter.log("info", "[DEBUG] 解析模型覆盖配置...")
        overrides = list(req.overrides)
        try:
            overrides += resolveGuidanceModelOverrides(
                model_root=req.modelRoot,
                hf_cache_dir=model_paths.hfCacheDir,
                user_overrides=overrides,
            )
            emitter.log("info", f"[DEBUG] 模型覆盖配置完成, 共{len(overrides)}项")
        except FileNotFoundError as e:
            emitter.error("模型文件缺失", details=str(e))
            raise
        except Exception as e:
            emitter.error("解析模型配置失败", details=str(e))
            raise

        overrides += [
            f"image_path={pp.imageRgbaPath.as_posix()}",
            f"exp_root_dir={req.outputDir.as_posix()}",
            f"tag={req.jobId}",
        ]
        if pp.prompt and not any(x.startswith("prompt=") for x in overrides):
            overrides.append(f"prompt={pp.prompt}")

        # Add export configuration overrides when mode is export
        if req.mode == "export":
            emitter.log("info", f"[DEBUG] 配置导出参数: remesh_type={req.exportRemeshType}")
            overrides += [
                f"system.exporter_type=mesh-exporter",
                f"system.exporter.fmt={req.exportFormat}",
                f"system.exporter.save_name={req.exportSaveName}",
                f"system.exporter.remesh_type={req.exportRemeshType}",
                f"system.exporter.remesh_vertex_count={req.exportVertexCount}",
                f"system.exporter.remesh_smooth_iter={req.exportSmoothIter}",
                f"system.exporter.remesh_crease_angle={req.exportCreaseAngle}",
                f"system.exporter.remesh_align_to_boundaries={req.exportAlignToBoundaries}",
                f"system.exporter.texture_size={req.exportTextureSize}",
                f"system.exporter.save_uv=true",
                f"system.exporter.save_texture=true",
            ]
            # Resume from checkpoint if provided
            if req.resumeCheckpoint:
                emitter.log("info", f"[DEBUG] 从checkpoint恢复: {req.resumeCheckpoint}")
                overrides.append(f"resume={req.resumeCheckpoint.as_posix()}")

        emitter.log("info", f"[DEBUG] 配置覆盖项: {overrides[:5]}..." if len(overrides) > 5 else f"[DEBUG] 配置覆盖项: {overrides}")

        # Import DS3D facade locally to avoid import side effects during worker bootstrap.
        emitter.log("info", "[DEBUG] 加载DS3D算法模块...")
        try:
            import run as ds3d_run  # type: ignore
            emitter.log("info", "[DEBUG] DS3D模块加载成功")
        except Exception as e:
            emitter.error("加载DS3D模块失败", details=str(e))
            raise

        algo = ds3d_run.DS3DAlgorithm(verbose=False, typecheck=False)
        emitter.log("info", f"[DEBUG] 构建配置: config={req.configPath}")
        try:
            cfg = algo.build_cfg(str(req.configPath), overrides, n_gpus=n_gpus)
            emitter.log("info", "[DEBUG] 配置构建成功")
        except Exception as e:
            emitter.error("构建配置失败", details=str(e))
            raise

        # Adapter: make our callback a Lightning Callback instance without importing PL at module import time.
        emitter.log("info", "[DEBUG] 创建PyTorch Lightning回调适配器...")
        from pytorch_lightning.callbacks import Callback

        class _Adapter(Callback):
            def __init__(self, inner) -> None:
                super().__init__()
                self._inner = inner

            def on_train_start(self, trainer, pl_module) -> None:  # noqa: ANN001
                fn = getattr(self._inner, "on_train_start", None)
                if callable(fn):
                    return fn(trainer, pl_module)
                return None

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: ANN001
                fn = getattr(self._inner, "on_train_batch_end", None)
                if callable(fn):
                    return fn(trainer, pl_module, outputs, batch, batch_idx)
                return None

            def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:  # noqa: ANN001
                fn = getattr(self._inner, "on_train_batch_start", None)
                if callable(fn):
                    return fn(trainer, pl_module, batch, batch_idx)
                return None

        progress_cb = _Adapter(JsonlTrainProgressCallback(emitter))
        preview_cb = _Adapter(PreviewRenderCallback(preview_server))
        emitter.log("info", "[DEBUG] 回调适配器创建完成")

        emitter.log("info", f"[DEBUG] 开始运行DS3D算法: mode={req.mode}")
        try:
            trial_dir = algo.run_from_cfg(
                cfg,
                config_path=str(req.configPath),
                mode=req.mode,
                extra_callbacks=[progress_cb, preview_cb],
            )
            emitter.log("info", f"[DEBUG] DS3D算法运行完成: trial_dir={trial_dir}")
        except RuntimeError as e:
            # 常见的CUDA错误
            if "CUDA out of memory" in str(e):
                emitter.error("CUDA显存不足", details=f"{e}\n建议: 减小分辨率或关闭其他GPU程序")
            elif "CUDA" in str(e):
                emitter.error("CUDA运行时错误", details=str(e))
            else:
                emitter.error("DS3D运行时错误", details=str(e))
            raise
        except Exception as e:
            import traceback
            emitter.error("DS3D运行失败", details=f"{e}\n{traceback.format_exc()}")
            raise

        emitter.artifact("trial_dir", trial_dir)
        emitter.log("info", "job:done")
        return JobResult(outputDir=req.outputDir, preprocess=pp)
    except Exception as exc:  # noqa: BLE001
        # 错误已在上面的try块中通过emitter.error发送
        raise
    finally:
        emitter.log("info", "[DEBUG] 停止预览服务器...")
        preview_server.stop()

