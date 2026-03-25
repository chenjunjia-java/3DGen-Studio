from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, slots=True)
class ModelPaths:
    modelRoot: Path
    hfCacheDir: Path
    stableDiffusionV15: Path
    stableZero123: Path
    blipLarge: Path
    depthAnythingV2Small: Path


DependencyKey = Literal["sd15", "zero123", "blip", "depth_anything_v2"]


@dataclass(frozen=True, slots=True)
class DependencyStatus:
    key: DependencyKey
    path: Path
    source: Literal["local_dir", "hf_snapshot", "missing"]
    exists: bool
    missingFiles: list[str]

    @property
    def isReady(self) -> bool:
        return self.exists and not self.missingFiles


def resolveModelPaths(model_root: Path, *, hf_cache_dir: Path | None = None) -> ModelPaths:
    """Resolve model dependency locations using a single root + conventions.

    Convention (directories must exist for strict offline mode):
    - <model_root>/stable-diffusion-v1-5/
    - <model_root>/stable-zero123/
    - <model_root>/blip-image-captioning-large/
    - <model_root>/huggingface/  (Hugging Face cache root; optional but recommended)
    - Or override Hugging Face cache root dir via hf_cache_dir
    """
    model_root = model_root.expanduser().resolve()
    hf_dir = (hf_cache_dir.expanduser().resolve() if hf_cache_dir else (model_root / "huggingface"))
    return ModelPaths(
        modelRoot=model_root,
        hfCacheDir=hf_dir,
        stableDiffusionV15=(model_root / "stable-diffusion-v1-5"),
        stableZero123=(model_root / "stable-zero123"),
        blipLarge=(model_root / "blip-image-captioning-large"),
        depthAnythingV2Small=(model_root / "depth-anything-v2-small-hf"),
    )


def _hfRepoIdForKey(key: DependencyKey) -> str:
    """Map dependency key to its HuggingFace repo id."""
    # Keep in sync with `application/RawAssets/config/model_catalog.json`,
    # but do NOT import UI-layer modules here.
    if key == "sd15":
        return "runwayml/stable-diffusion-v1-5"
    if key == "zero123":
        return "ashawkey/stable-zero123-diffusers"
    if key == "blip":
        return "Salesforce/blip-image-captioning-large"
    if key == "depth_anything_v2":
        return "depth-anything/Depth-Anything-V2-Small-hf"
    raise ValueError(f"Unknown dependency key: {key}")


def _findLatestHfSnapshotDir(hf_cache_dir: Path, repo_id: str) -> Path | None:
    """Find latest snapshot dir under HF hub cache (best-effort).

    Expected structure:
    - <hf_cache_dir>/hub/models--<org>--<name>/snapshots/<hash>/
    """
    try:
        models_dir = (hf_cache_dir / "hub" / f"models--{repo_id.replace('/', '--')}").resolve()
        snapshots_dir = models_dir / "snapshots"
        if not snapshots_dir.exists():
            return None
        candidates: list[Path] = []
        for p in snapshots_dir.iterdir():
            try:
                if p.is_dir():
                    candidates.append(p)
            except OSError:
                continue
        if not candidates:
            return None

        best: Path | None = None
        best_mtime = -1.0
        for p in candidates:
            try:
                mtime = float(p.stat().st_mtime)
            except OSError:
                mtime = -1.0
            if best is None or mtime > best_mtime or (mtime == best_mtime and p.name > best.name):
                best = p
                best_mtime = mtime
        return best
    except Exception:
        return None


def _checkFilesUnder(base_dir: Path, key: DependencyKey) -> list[str]:
    missing: list[str] = []
    if key in {"sd15", "zero123"}:
        required = [
            "model_index.json",
            "unet/config.json",
            "vae/config.json",
            "scheduler/scheduler_config.json",
        ]
        for rel in required:
            if not (base_dir / rel).exists():
                missing.append(rel)
    elif key == "blip":
        required_any = ["pytorch_model.bin", "model.safetensors"]
        if not any((base_dir / f).exists() for f in required_any):
            missing.append("|".join(required_any))
        for rel in ["config.json", "preprocessor_config.json"]:
            if not (base_dir / rel).exists():
                missing.append(rel)
    elif key == "depth_anything_v2":
        required_any = ["pytorch_model.bin", "model.safetensors"]
        if not any((base_dir / f).exists() for f in required_any):
            missing.append("|".join(required_any))
        # Image processor + model config are required for transformers loading.
        for rel in ["config.json", "preprocessor_config.json"]:
            if not (base_dir / rel).exists():
                missing.append(rel)
    return missing


def getDependencyPath(model_root: Path, key: DependencyKey) -> Path:
    """Get local dependency directory path from a model root."""
    mp = resolveModelPaths(model_root)
    if key == "sd15":
        return mp.stableDiffusionV15
    if key == "zero123":
        return mp.stableZero123
    if key == "blip":
        return mp.blipLarge
    if key == "depth_anything_v2":
        return mp.depthAnythingV2Small
    raise ValueError(f"Unknown dependency key: {key}")


def checkDependency(
    model_root: Path, key: DependencyKey, *, hf_cache_dir: Path | None = None
) -> DependencyStatus:
    """Check whether a dependency is present locally (best-effort, offline oriented).

    This is a *lightweight* structural check:
    - For diffusers-style repos: require model_index.json and core subfolders.
    - For transformers-style repos (BLIP): require config + weights.
    """
    dep_path = getDependencyPath(model_root, key)
    mp = resolveModelPaths(model_root, hf_cache_dir=hf_cache_dir)

    # 1) Prefer explicit local dependency directory.
    if dep_path.exists():
        missing = _checkFilesUnder(dep_path, key)
        if not missing:
            return DependencyStatus(
                key=key, path=dep_path, source="local_dir", exists=True, missingFiles=[]
            )

    # 2) Fall back to HuggingFace hub snapshot cache.
    repo_id = _hfRepoIdForKey(key)
    snap = _findLatestHfSnapshotDir(mp.hfCacheDir, repo_id)
    if snap is not None and snap.exists():
        missing = _checkFilesUnder(snap, key)
        if not missing:
            return DependencyStatus(
                key=key, path=snap, source="hf_snapshot", exists=True, missingFiles=[]
            )
        return DependencyStatus(
            key=key, path=snap, source="hf_snapshot", exists=True, missingFiles=missing
        )

    # 3) If local dir exists but incomplete, return it for clearer errors.
    if dep_path.exists():
        return DependencyStatus(
            key=key,
            path=dep_path,
            source="local_dir",
            exists=True,
            missingFiles=_checkFilesUnder(dep_path, key),
        )

    # 4) Missing both layouts.
    return DependencyStatus(
        key=key, path=dep_path, source="missing", exists=False, missingFiles=["<dir>"]
    )


def resolveDependencyDir(
    model_root: Path, key: DependencyKey, *, hf_cache_dir: Path | None = None
) -> Path:
    """Return a usable local directory for loading a dependency in local_files_only mode."""
    st = checkDependency(model_root, key, hf_cache_dir=hf_cache_dir)
    return st.path


def isDependencyReady(model_root: Path, key: DependencyKey) -> bool:
    return checkDependency(model_root, key).isReady

