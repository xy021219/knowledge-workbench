"""对象存储：按 key 存取本地文件，拒绝逃出根目录。"""

from pathlib import Path

import pytest

from rag.object_store import LocalObjectStore


def test_put_get_and_delete_round_trip(tmp_path: Path):
    """删掉 put/get 的对应关系后，读回的字节会和写入不一致。"""
    store = LocalObjectStore(tmp_path)
    key = "kb/docs/手册.txt"
    store.put(key, "采购说明".encode("utf-8"))

    assert store.get(key) == "采购说明".encode("utf-8")
    assert store.path(key).name == "手册.txt"
    assert store.exists(key)

    store.delete(key)
    assert not store.exists(key)
    with pytest.raises(FileNotFoundError):
        store.get(key)


def test_rejects_parent_directory_escape(tmp_path: Path):
    """去掉路径检查后，key 可以写到根目录外面。"""
    store = LocalObjectStore(tmp_path)
    with pytest.raises(ValueError):
        store.put("../secret.txt", b"no")
    with pytest.raises(ValueError):
        store.get("..\\secret.txt")
    assert not (tmp_path.parent / "secret.txt").exists()
