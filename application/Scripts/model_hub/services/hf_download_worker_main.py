from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _emit(event: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


@dataclass(frozen=True, slots=True)
class RepoSpec:
    jobId: str
    repoId: str
    revision: str
    repoType: str
    modelRoot: Path
    targetDir: Path


def _inject_hf_env(model_root: Path) -> Path:
    # Import shared config from Scripts/ (worker subprocess safe).
    scripts_root = Path(__file__).resolve().parents[2]
    if str(scripts_root) not in sys.path:
        sys.path.insert(0, str(scripts_root))

    from shared.app_config import AppConfigStore  # noqa: E402

    store = AppConfigStore()
    cfg = store.applyHuggingFaceEnv()
    return cfg.huggingfaceCacheDir


def _get_repo_manifest(spec: RepoSpec) -> tuple[list[tuple[str, int]], int]:
    """Return (files, total_bytes). Each file is (relative_path, size_bytes)."""
    from huggingface_hub import HfApi

    api = HfApi()
    if spec.repoType != "model":
        # Extend to dataset/space when needed.
        raise ValueError(f"Unsupported repo_type: {spec.repoType}")

    info = api.model_info(spec.repoId, revision=spec.revision)
    files: list[tuple[str, int]] = []
    total = 0
    for s in getattr(info, "siblings", []) or []:
        rel = getattr(s, "rfilename", None)
        size = int(getattr(s, "size", 0) or 0)
        if not rel:
            continue
        files.append((str(rel), size))
        total += max(0, size)
    return files, total


def _progress_reporter(spec: RepoSpec, files: list[tuple[str, int]], stop: threading.Event) -> None:
    """Periodically report bytes on disk vs expected total (best-effort)."""
    total = sum(sz for _, sz in files if sz > 0)
    last_bytes = -1
    while not stop.is_set():
        done = 0
        for rel, _sz in files:
            p = spec.targetDir / rel
            try:
                if p.exists() and p.is_file():
                    done += p.stat().st_size
            except OSError:
                continue
        if done != last_bytes:
            _emit(
                {
                    "type": "progress",
                    "jobId": spec.jobId,
                    "stage": "download",
                    "current": int(done),
                    "total": int(total),
                    "message": "",
                }
            )
            last_bytes = done
        time.sleep(0.6)


def run_download(spec: RepoSpec) -> None:
    _emit({"type": "stage", "jobId": spec.jobId, "name": "hf_env"})
    hf_cache_root = _inject_hf_env(spec.modelRoot)
    hub_cache_dir = (hf_cache_root / "hub").resolve()
    hub_cache_dir.mkdir(parents=True, exist_ok=True)

    _emit({"type": "stage", "jobId": spec.jobId, "name": "manifest"})
    files, total = _get_repo_manifest(spec)
    _emit(
        {
            "type": "log",
            "jobId": spec.jobId,
            "level": "info",
            "message": f"files={len(files)} totalBytes={total}",
        }
    )

    _emit({"type": "stage", "jobId": spec.jobId, "name": "download"})
    try:
        from huggingface_hub import snapshot_download

        # Unify with guidance-side HF cache structure:
        # <cacheDir>/huggingface/hub/models--<org>--<name>/...
        snapshot_download(
            repo_id=spec.repoId,
            revision=spec.revision if spec.revision else None,
            repo_type=spec.repoType,
            cache_dir=str(hub_cache_dir),
            resume_download=True,
        )
        _emit({"type": "progress", "jobId": spec.jobId, "stage": "download", "current": int(total), "total": int(total), "message": ""})
        _emit(
            {
                "type": "artifact",
                "jobId": spec.jobId,
                "kind": "local_dir",
                "path": (hub_cache_dir / f"models--{spec.repoId.replace('/', '--')}").as_posix(),
            }
        )
        _emit({"type": "log", "jobId": spec.jobId, "level": "info", "message": "download:done"})
    finally:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="HuggingFace snapshot downloader (JSONL)")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--repo-type", default="model")
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--target-dir", required=True)
    args = parser.parse_args()

    try:
        spec = RepoSpec(
            jobId=str(args.job_id),
            repoId=str(args.repo_id),
            revision=str(args.revision),
            repoType=str(args.repo_type),
            modelRoot=Path(args.model_root),
            targetDir=Path(args.target_dir),
        )
        run_download(spec)
        return 0
    except Exception as exc:  # noqa: BLE001
        _emit({"type": "error", "jobId": str(args.job_id), "message": "download failed", "details": str(exc)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

