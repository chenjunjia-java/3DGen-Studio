from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class ModelItem:
    id: str
    displayName: str
    tag: str
    description: str
    fileSizeBytes: int
    vramRequirement: str
    estTimeText: str
    artifactName: str
    downloadType: str  # mock | huggingface
    hfRepoId: str
    hfRevision: str
    hfAllowPatterns: list[str]
    hfIgnorePatterns: list[str]

    @staticmethod
    def fromMapping(raw: Mapping[str, Any]) -> "ModelItem":
        allow_raw = raw.get("hfAllowPatterns", []) if isinstance(raw, Mapping) else []
        ignore_raw = raw.get("hfIgnorePatterns", []) if isinstance(raw, Mapping) else []
        allow = [str(x).strip() for x in allow_raw] if isinstance(allow_raw, list) else []
        ignore = [str(x).strip() for x in ignore_raw] if isinstance(ignore_raw, list) else []
        return ModelItem(
            id=str(raw.get("id", "")).strip(),
            displayName=str(raw.get("displayName", "")).strip(),
            tag=str(raw.get("tag", "")).strip(),
            description=str(raw.get("description", "")).strip(),
            fileSizeBytes=int(raw.get("fileSizeBytes", 0) or 0),
            vramRequirement=str(raw.get("vramRequirement", "")).strip(),
            estTimeText=str(raw.get("estTimeText", "")).strip(),
            artifactName=str(raw.get("artifactName", "")).strip(),
            downloadType=str(raw.get("downloadType", "mock")).strip() or "mock",
            hfRepoId=str(raw.get("hfRepoId", "")).strip(),
            hfRevision=str(raw.get("hfRevision", "main")).strip() or "main",
            hfAllowPatterns=allow,
            hfIgnorePatterns=ignore,
        )


def _defaultCatalog() -> list[ModelItem]:
    # Keep a minimal, design-matching default so UI can still function if config is missing.
    return [
        ModelItem(
            id="gaussian_splatting_pro",
            displayName="Gaussian Splatting Pro",
            tag="Pro v2.1",
            description=(
                "Gaussian Splatting Pro v2.1 是一个高质量的 3D 生成/重建模型包。"
                "（当前为 UI/下载器演示用的默认占位描述，可在配置中替换。）"
            ),
            fileSizeBytes=4_500_000_000,
            vramRequirement=">= 8GB",
            estTimeText="~ 5 mins",
            artifactName="gaussian_splatting_pro_v2_1.bin",
            downloadType="mock",
            hfRepoId="",
            hfRevision="main",
            hfAllowPatterns=[],
            hfIgnorePatterns=[],
        ),
        ModelItem(
            id="nerf_turbo_xl",
            displayName="NeRF Turbo XL",
            tag="XL",
            description="NeRF Turbo XL（占位模型）",
            fileSizeBytes=2_200_000_000,
            vramRequirement=">= 10GB",
            estTimeText="~ 8 mins",
            artifactName="nerf_turbo_xl.bin",
            downloadType="mock",
            hfRepoId="",
            hfRevision="main",
            hfAllowPatterns=[],
            hfIgnorePatterns=[],
        ),
        ModelItem(
            id="stable_3d_diffusion",
            displayName="Stable 3D Diffusion",
            tag="Stable",
            description="Stable 3D Diffusion（占位模型）",
            fileSizeBytes=3_100_000_000,
            vramRequirement=">= 8GB",
            estTimeText="~ 6 mins",
            artifactName="stable_3d_diffusion.bin",
            downloadType="mock",
            hfRepoId="",
            hfRevision="main",
            hfAllowPatterns=[],
            hfIgnorePatterns=[],
        ),
    ]


class ModelCatalog:
    """Loads model catalog from JSON with robust fallback."""

    def __init__(self, catalog_path: Path) -> None:
        self._catalog_path = catalog_path

    def load(self) -> tuple[list[ModelItem], str | None]:
        """Return (items, errorMessage). errorMessage is None on success."""
        try:
            text = self._catalog_path.read_text(encoding="utf-8")
            payload = json.loads(text)
            raw_items = payload.get("models", [])
            if not isinstance(raw_items, list):
                raise ValueError("model_catalog.json: 'models' must be a list")
            items = [ModelItem.fromMapping(x) for x in raw_items]
            valid: list[ModelItem] = []
            for x in items:
                if (not x.id) or (not x.displayName):
                    continue
                kind = (x.downloadType or "mock").strip().lower()
                if kind == "huggingface":
                    if x.hfRepoId:
                        valid.append(x)
                else:
                    if x.artifactName:
                        valid.append(x)
            items = valid
            if not items:
                raise ValueError("model_catalog.json: no valid models found")
            return items, None
        except Exception as exc:  # noqa: BLE001 - we want resilient UI startup
            return _defaultCatalog(), f"加载 model_catalog.json 失败，已使用默认数据：{exc}"

    def loadAlgorithmDescriptions(self) -> tuple[dict[str, str], str | None]:
        """Load algorithm descriptions from optional 'algorithms' section.

        Expected schema (optional):
        {
          "algorithms": [
            {"id": "ds3d", "description": "...", ...}
          ]
        }
        """
        try:
            text = self._catalog_path.read_text(encoding="utf-8")
            payload = json.loads(text)
            raw_algos = payload.get("algorithms", [])
            if raw_algos is None:
                return {}, None
            if not isinstance(raw_algos, list):
                raise ValueError("model_catalog.json: 'algorithms' must be a list")

            desc_map: dict[str, str] = {}
            for raw in raw_algos:
                if not isinstance(raw, Mapping):
                    continue
                algo_id = str(raw.get("id", "")).strip()
                desc = str(raw.get("description", "")).strip()
                if algo_id:
                    desc_map[algo_id] = desc
            return desc_map, None
        except Exception as exc:  # noqa: BLE001 - resilient UI startup
            return {}, f"加载算法描述失败：{exc}"

