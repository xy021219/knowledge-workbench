"""按 key 存取本地文件。业务代码不自己拼上传目录。"""

from pathlib import Path


class LocalObjectStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def put(self, key: str, data: bytes) -> str:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def get(self, key: str) -> bytes:
        path = self._resolve(key)
        if not path.is_file():
            raise FileNotFoundError(key)
        return path.read_bytes()

    def delete(self, key: str) -> None:
        path = self._resolve(key)
        if not path.is_file():
            raise FileNotFoundError(key)
        path.unlink()

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def path(self, key: str) -> Path:
        return self._resolve(key)

    def _resolve(self, key: str) -> Path:
        if not key or "\\" in key or key.startswith("/"):
            raise ValueError(f"非法对象键：{key}")
        parts = Path(key).parts
        if any(part in ("", ".", "..") for part in parts):
            raise ValueError(f"非法对象键：{key}")
        root = self.root.resolve()
        path = (root / key).resolve()
        if path != root and root not in path.parents:
            raise ValueError(f"非法对象键：{key}")
        return path
