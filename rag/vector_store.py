"""
向量存储模块

使用 ChromaDB 作为向量数据库，负责：
    1. 存储：把文本块的向量 + 原文 + 元数据存入数据库
    2. 检索：根据查询向量，找出最相似的 K 个文本块

ChromaDB 是一个轻量级向量数据库：
    - 数据持久化在本地磁盘（不需要单独部署服务）
    - 自带相似度计算（余弦相似度）
    - 适合学习和中小规模应用
"""

from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings

from config import config
from .text_splitter import Chunk
from .embedding import EmbeddingModel


class SearchResult:
    """单条检索结果"""
    def __init__(self, content: str, metadata: dict, score: float):
        self.content = content      # 文本块内容
        self.metadata = metadata    # 来源信息（文件名等）
        self.score = score          # 相似度分数（越高越相关）


class VectorStore:
    """基于 ChromaDB 的向量存储"""

    COLLECTION_NAME = "knowledge_base"

    def __init__(self, embedding_model: EmbeddingModel):
        self.embedding_model = embedding_model
        self._client = None
        self._collection = None

    def _ensure_db(self):
        """延迟初始化数据库连接"""
        if self._client is not None:
            return

        config.ensure_dirs()
        self._client = chromadb.PersistentClient(
            path=str(config.vector_db_dir),
            settings=Settings(anonymized_telemetry=False),  # 关闭遥测
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
        )
        # 现有库可能是旧版计数器 ID（chunk_0/1/2...）。删除操作会让计数回退，
        # 新写入的 ID 会与库里残留的旧 ID 冲突。启动时预读已用 ID，保证分配不重复。
        self._used_ids = set()
        try:
            existing = self._collection.get(include=["metadatas"])
            for mid in existing.get("ids") or []:
                self._used_ids.add(mid)
        except Exception:
            pass  # 首次启动 collection 为空时 get 可能抛错，忽略即可

    def _next_id(self) -> str:
        """分配一个不与现有 chunk 冲突的稳定 ID（chunk_{n}，n 单调递增）"""
        n = 0
        while f"chunk_{n}" in self._used_ids:
            n += 1
        cid = f"chunk_{n}"
        self._used_ids.add(cid)
        return cid

    def add_chunks(self, chunks: List[Chunk]):
        """将文本块批量存入向量库

        流程：文本 -> 向量化 -> 存入 ChromaDB（连同原文和元数据）
        """
        if not chunks:
            return

        self._ensure_db()

        # 批量向量化
        texts = [c.content for c in chunks]
        vectors = self.embedding_model.embed(texts)

        # 生成唯一 ID（基于已用 ID 集合，删除后不会回退/冲突）
        ids = [self._next_id() for _ in range(len(chunks))]

        # 存入 ChromaDB
        self._collection.add(
            ids=ids,
            embeddings=vectors,
            documents=texts,
            metadatas=[c.metadata for c in chunks],
        )

        return len(chunks)

    def search(self, query_vector: List[float], top_k: int = 5) -> List[SearchResult]:
        """根据查询向量检索最相似的文本块"""
        self._ensure_db()

        if self._collection.count() == 0:
            return []

        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        # 整理结果
        search_results = []
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]
        ids = results.get("ids", [[]])[0] or []

        for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
            # ChromaDB 返回的是距离（越小越相似），转换为相似度分数
            score = 1 - dist
            full_meta = dict(meta or {})
            if ids and i < len(ids):
                full_meta["id"] = ids[i]
            search_results.append(SearchResult(
                content=doc,
                metadata=full_meta,
                score=score,
            ))

        return search_results

    def get_all(self) -> List[SearchResult]:
        """取回库中全部文本块（含内容与元数据），用于 BM25 词法召回等全量场景"""
        self._ensure_db()
        if self._collection.count() == 0:
            return []
        data = self._collection.get(include=["documents", "metadatas"])
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        results = []
        for i, doc in enumerate(docs):
            meta = dict(metas[i] or {})
            if i < len(ids):
                meta["id"] = ids[i]
            results.append(SearchResult(content=doc, metadata=meta, score=0.0))
        return results

    def get_by_ids(self, chunk_ids: List[str]) -> List[SearchResult]:
        """按 chunk_id 批量取回文本块（保持传入顺序，供工具侧还原详情）"""
        if not chunk_ids:
            return []
        self._ensure_db()
        data = self._collection.get(
            ids=chunk_ids,
            include=["documents", "metadatas"],
        )
        fetched = {}
        ids = data.get("ids") or []
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        for i, cid in enumerate(ids):
            meta = dict(metas[i] or {})
            meta["id"] = cid
            fetched[cid] = SearchResult(content=docs[i], metadata=meta, score=0.0)
        return [fetched[c] for c in chunk_ids if c in fetched]

    def delete_by_source(self, source: str) -> int:
        """删除某个来源的全部文本块，返回删除条数（向量库管理界面用）"""
        self._ensure_db()
        data = self._collection.get(include=["metadatas"])
        ids = data.get("ids") or []
        metas = data.get("metadatas") or []
        to_delete = [
            cid for cid, meta in zip(ids, metas) if meta and meta.get("source") == source
        ]
        if to_delete:
            self._collection.delete(ids=to_delete)
            for cid in to_delete:
                self._used_ids.discard(cid)
        return len(to_delete)

    def clear(self):
        """清空知识库"""
        self._ensure_db()
        self._client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._used_ids = set()

    def count(self) -> int:
        """返回知识库中的文本块数量"""
        self._ensure_db()
        return self._collection.count()

    def get_all_sources(self) -> List[str]:
        """获取所有已入库的文档来源名称"""
        self._ensure_db()
        if self._collection.count() == 0:
            return []
        all_data = self._collection.get(include=["metadatas"])
        sources = set()
        for meta in all_data["metadatas"]:
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)
