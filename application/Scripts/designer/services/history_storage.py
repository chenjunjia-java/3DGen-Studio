from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from shared.app_config import AppConfig, AppConfigStore


class HistoryStorageService:
    """历史记录存储服务，管理历史记录的存储和检索。

    Features:
    - 创建历史记录存储目录
    - 保存预览图和训练参数
    - 管理历史记录索引
    - 提供历史记录查询接口

    Storage Structure:
    {trainingSaveDir}/
    ├── history_index.json           # 历史记录索引
    ├── cat_photo_20260321_143052/   # 历史记录文件夹
    │   ├── preview.png              # 预览图
    │   ├── input_thumbnail.png      # 输入图片缩略图
    │   └── metadata.json            # 训练参数 + 元数据
    """

    INDEX_FILE = "history_index.json"
    PREVIEW_FILE = "preview.png"
    INPUT_THUMBNAIL_FILE = "input_thumbnail.png"
    METADATA_FILE = "metadata.json"

    def __init__(self, config_store: Optional[AppConfigStore] = None) -> None:
        """初始化存储服务。

        Args:
            config_store: 配置存储实例，如果为 None 则创建新实例
        """
        self._config_store = config_store or AppConfigStore()
        self._config: Optional[AppConfig] = None
        self._index_cache: Optional[dict[str, list[dict]]] = None

    @property
    def config(self) -> AppConfig:
        """获取应用配置（延迟加载）。"""
        if self._config is None:
            self._config = self._config_store.load()
        return self._config

    @property
    def storage_root(self) -> Path:
        """获取存储根目录。"""
        return self.config.effectiveTrainingSaveDir

    @property
    def index_path(self) -> Path:
        """获取索引文件路径。"""
        return self.storage_root / self.INDEX_FILE

    def ensure_storage_root(self) -> Path:
        """确保存储根目录存在。

        Returns:
            存储根目录路径
        """
        root = self.storage_root
        root.mkdir(parents=True, exist_ok=True)
        return root

    def generate_folder_name(self, input_image_name: str, timestamp: Optional[datetime] = None) -> str:
        """生成历史记录文件夹名称。

        Args:
            input_image_name: 输入图片名称（不含扩展名）
            timestamp: 时间戳，默认为当前时间

        Returns:
            文件夹名称，格式：{input_image_name}_{YYYYMMDD_HHmmss}
        """
        if timestamp is None:
            timestamp = datetime.now()

        # 清理输入图片名称（移除特殊字符）
        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in input_image_name)
        # 限制长度
        safe_name = safe_name[:50]

        time_str = timestamp.strftime("%Y%m%d_%H%M%S")
        return f"{safe_name}_{time_str}"

    def create_history_folder(self, input_image_name: str, timestamp: Optional[datetime] = None) -> Path:
        """创建历史记录文件夹。

        Args:
            input_image_name: 输入图片名称
            timestamp: 时间戳

        Returns:
            创建的文件夹路径
        """
        self.ensure_storage_root()
        folder_name = self.generate_folder_name(input_image_name, timestamp)
        folder_path = self.storage_root / folder_name
        folder_path.mkdir(parents=True, exist_ok=True)
        return folder_path

    def save_preview_image(self, folder_path: Path, image_data: bytes) -> Path:
        """保存预览图。

        Args:
            folder_path: 历史记录文件夹路径
            image_data: 图片数据（PNG 格式）

        Returns:
            保存的图片路径
        """
        preview_path = folder_path / self.PREVIEW_FILE
        preview_path.write_bytes(image_data)
        return preview_path

    def save_input_thumbnail(self, folder_path: Path, image_data: bytes) -> Path:
        """保存输入图片缩略图。

        Args:
            folder_path: 历史记录文件夹路径
            image_data: 图片数据

        Returns:
            保存的图片路径
        """
        thumbnail_path = folder_path / self.INPUT_THUMBNAIL_FILE
        thumbnail_path.write_bytes(image_data)
        return thumbnail_path

    def save_metadata(self, folder_path: Path, metadata: dict[str, Any]) -> Path:
        """保存元数据。

        Args:
            folder_path: 历史记录文件夹路径
            metadata: 元数据字典

        Returns:
            保存的元数据文件路径
        """
        metadata_path = folder_path / self.METADATA_FILE
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        return metadata_path

    def load_metadata(self, folder_path: Path) -> Optional[dict[str, Any]]:
        """加载元数据。

        Args:
            folder_path: 历史记录文件夹路径

        Returns:
            元数据字典，如果文件不存在则返回 None
        """
        metadata_path = folder_path / self.METADATA_FILE
        if not metadata_path.exists():
            return None

        try:
            return json.loads(metadata_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    def load_index(self) -> list[dict[str, Any]]:
        """加载历史记录索引。

        Returns:
            历史记录列表，按生成时间倒序排列
        """
        if self._index_cache is not None:
            return self._index_cache.get("records", [])

        if not self.index_path.exists():
            return []

        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self._index_cache = data
            return data.get("records", [])
        except (json.JSONDecodeError, OSError):
            return []

    def save_index(self, records: list[dict[str, Any]]) -> None:
        """保存历史记录索引。

        Args:
            records: 历史记录列表
        """
        self.ensure_storage_root()
        data = {
            "version": 1,
            "updated_at": datetime.now().isoformat(),
            "records": records
        }
        self.index_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        self._index_cache = data

    def add_to_index(self, record: dict[str, Any]) -> None:
        """添加记录到索引。

        Args:
            record: 历史记录数据
        """
        records = self.load_index()
        # 新记录插入到开头
        records.insert(0, record)
        self.save_index(records)

    def remove_from_index(self, folder_path: Path) -> None:
        """从索引中移除记录。

        Args:
            folder_path: 历史记录文件夹路径
        """
        records = self.load_index()
        folder_str = str(folder_path)
        records = [r for r in records if r.get("path") != folder_str]
        self.save_index(records)

    def delete_history_folder(self, folder_path: Path) -> bool:
        """删除历史记录文件夹。

        Args:
            folder_path: 历史记录文件夹路径

        Returns:
            是否删除成功
        """
        try:
            if folder_path.exists() and folder_path.is_dir():
                shutil.rmtree(folder_path)
                self.remove_from_index(folder_path)
                return True
        except OSError:
            pass
        return False

    def clear_all_history(self) -> int:
        """清空所有历史记录。

        Returns:
            删除的记录数量
        """
        count = 0
        try:
            for item in self.storage_root.iterdir():
                if item.is_dir() and not item.name.startswith("."):
                    try:
                        shutil.rmtree(item)
                        count += 1
                    except OSError:
                        pass
            # 删除索引文件
            if self.index_path.exists():
                self.index_path.unlink()
            self._index_cache = None
        except OSError:
            pass
        return count

    def get_history_records(self) -> list[dict[str, Any]]:
        """获取所有历史记录。

        Returns:
            历史记录列表，每条记录包含:
            - path: Path - 历史记录文件夹路径
            - input_image_name: str - 输入图片名称
            - created_at: str - 生成时间
            - preview_path: Path - 预览图路径
        """
        records = self.load_index()
        result = []

        for record in records:
            folder_path = Path(record.get("path", ""))
            if not folder_path.exists():
                continue

            preview_path = folder_path / self.PREVIEW_FILE
            result.append({
                "path": folder_path,
                "input_image_name": record.get("input_image_name", "未命名"),
                "created_at": record.get("created_at", "--:--"),
                "preview_path": preview_path if preview_path.exists() else None,
                "metadata": self.load_metadata(folder_path)
            })

        return result

    def create_history_record(
        self,
        input_image_name: str,
        preview_image_data: bytes,
        input_thumbnail_data: Optional[bytes] = None,
        metadata: Optional[dict[str, Any]] = None,
        timestamp: Optional[datetime] = None
    ) -> Path:
        """创建完整的历史记录。

        Args:
            input_image_name: 输入图片名称
            preview_image_data: 预览图数据
            input_thumbnail_data: 输入图片缩略图数据
            metadata: 元数据
            timestamp: 时间戳

        Returns:
            历史记录文件夹路径
        """
        if timestamp is None:
            timestamp = datetime.now()

        # 创建文件夹
        folder_path = self.create_history_folder(input_image_name, timestamp)

        # 保存预览图
        self.save_preview_image(folder_path, preview_image_data)

        # 保存输入图片缩略图
        if input_thumbnail_data:
            self.save_input_thumbnail(folder_path, input_thumbnail_data)

        # 保存元数据
        if metadata is None:
            metadata = {}

        metadata["input_image_name"] = input_image_name
        metadata["created_at"] = timestamp.strftime("%Y-%m-%d %H:%M")
        metadata["folder_name"] = folder_path.name
        self.save_metadata(folder_path, metadata)

        # 更新索引
        index_record = {
            "path": str(folder_path),
            "input_image_name": input_image_name,
            "created_at": metadata["created_at"],
            "folder_name": folder_path.name
        }
        self.add_to_index(index_record)

        return folder_path
