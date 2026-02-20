from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ds3d_api.events import EventEmitter
from ds3d_api.paths import ModelPaths, resolveDependencyDir
from ds3d_api.preprocess.bg_remove import removeBackground
from ds3d_api.preprocess.blip_prompt import generatePromptWithBlip
from ds3d_api.preprocess.depth import generateDepth


@dataclass(frozen=True, slots=True)
class PreprocessResult:
    imageRgbaPath: Path
    depthPath: Optional[Path]
    prompt: Optional[str]


def runPreprocess(
    *,
    emitter: EventEmitter,
    model_paths: ModelPaths,
    input_image: Path,
    work_dir: Path,
    enable_bg_remove: bool = True,
    enable_depth: bool = True,
    enable_blip: bool = True,
) -> PreprocessResult:
    work_dir.mkdir(parents=True, exist_ok=True)
    emitter.stage("preprocess")

    emitter.log("info", "bg_remove:start")
    rgba_out = work_dir / "image_rgba.png"
    mask_out = work_dir / "mask.png"
    rgba, mask = removeBackground(
        input_image=input_image,
        rgba_output_path=rgba_out,
        mask_output_path=mask_out,
        enable=bool(enable_bg_remove),
    )
    emitter.artifact("image_rgba", rgba.as_posix())
    emitter.artifact("mask", mask.as_posix())

    depth_path: Optional[Path] = None
    if enable_depth:
        emitter.log("info", "depth:start")
        depth_path = generateDepth(input_image=rgba, output_path=work_dir / "depth.png")
        if depth_path:
            emitter.artifact("depth", depth_path.as_posix())
        else:
            emitter.log("warning", "depth:skipped_or_failed")

    prompt: Optional[str] = None
    if enable_blip:
        emitter.log("info", "blip:start")
        blip_dir = resolveDependencyDir(
            model_paths.modelRoot, "blip", hf_cache_dir=model_paths.hfCacheDir
        )
        prompt = generatePromptWithBlip(
            model_dir=blip_dir,
            input_image=rgba,
            cache_dir=model_paths.hfCacheDir,
        )
        if prompt:
            emitter.artifact("prompt", prompt)

    return PreprocessResult(
        imageRgbaPath=rgba,
        depthPath=depth_path,
        prompt=prompt,
    )

