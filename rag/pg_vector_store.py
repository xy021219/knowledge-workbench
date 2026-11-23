"""PostgreSQL 上的向量和词法存储。

检索只看指定知识库里、当前版本、未删除文档的切片。
词法检索直接读 chunk_term，不在进程里重建倒排。
"""

import hashlib
import math
from collections import defaultdict
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session, sessionmaker

from config import config
from db.models import Chunk, ChunkTerm, Document, DocumentTag, DocumentVersion
from rag.bm25_store import _tokenize
from rag.text_splitter import Chunk as TextChunk
from rag.vector_store import SearchResult

_BM25_K1 = 1.5
_BM25_B = 0.75


def _as_uuid(value) -> UUID:
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


def _scope_clauses(kb_id, scope):
    """这次提问额外限定一份文档，或一个标签。不传则仍是整个库的当前版本。"""
    if not scope:
        return ()
    kind, name = scope
    if kind == "document":
        return (Document.filename == name,)
    if kind == "tag":
        return (
            Document.id.in_(
                select(DocumentTag.document_id).where(
                    DocumentTag.kb_id == kb_id,
                    DocumentTag.name == name,
                )
            ),
        )
    return ()


class PgVectorStore:
    """一个知识库上的向量存储。search 的参数与 Chroma 实现相同。"""

    def __init__(self, kb_id, user_id, engine, embedding_model=None):
        self.kb_id = _as_uuid(kb_id)
        self.user_id = _as_uuid(user_id)
        self.engine = engine
        self.embedding_model = embedding_model
        self._sessions = sessionmaker(bind=engine)

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        if not chunks:
            return 0
        if self.embedding_model is None:
            raise RuntimeError("写入切片需要向量模型")
        vectors = self.embedding_model.embed([chunk.content for chunk in chunks])
        return self.write_chunks(chunks, vectors)

    def write_chunks(self, chunks: list[TextChunk], vectors: list[list[float]]) -> int:
        if not chunks:
            return 0
        if len(chunks) != len(vectors):
            raise ValueError("切片数量和向量数量不一致")
        dim = config.embedding.dimensions
        for vector in vectors:
            if len(vector) != dim:
                raise ValueError(f"向量维度是 {len(vector)}，当前列要求 {dim}")

        grouped: dict[str, list[tuple[TextChunk, list[float]]]] = defaultdict(list)
        for chunk, vector in zip(chunks, vectors):
            source = str(chunk.metadata.get("source") or "未命名")
            grouped[source].append((chunk, vector))

        with self._sessions() as session:
            for source, pairs in grouped.items():
                self._write_version(session, source, pairs)
            session.commit()
        return len(chunks)

    def search(self, query_vector: list[float], top_k: int = 5) -> list[SearchResult]:
        if top_k <= 0:
            return []
        distance = Chunk.embedding.cosine_distance(query_vector)
        with self._sessions() as session:
            rows = session.execute(
                self._visible_query(distance).order_by(distance).limit(top_k)
            ).all()
        return [_to_result(row, score=1 - float(row.distance)) for row in rows]

    def get_all(self) -> list[SearchResult]:
        with self._sessions() as session:
            rows = session.execute(self._visible_query()).all()
        return [_to_result(row, score=0.0) for row in rows]

    def get_by_ids(self, chunk_ids: list[str]) -> list[SearchResult]:
        ids = []
        for raw in chunk_ids:
            try:
                ids.append(_as_uuid(raw))
            except ValueError:
                continue
        if not ids:
            return []
        with self._sessions() as session:
            rows = session.execute(
                self._visible_query().where(Chunk.id.in_(ids))
            ).all()
        found = {str(row.id): _to_result(row, score=0.0) for row in rows}
        return [found[cid] for cid in chunk_ids if cid in found]

    def delete_by_source(self, source: str) -> int:
        with self._sessions() as session:
            visible = session.scalar(
                select(func.count())
                .select_from(Chunk)
                .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
                .join(Document, Document.id == Chunk.document_id)
                .where(*self._visible_filters(), Document.filename == source)
            ) or 0
            session.execute(
                update(Document)
                .where(
                    Document.kb_id == self.kb_id,
                    Document.filename == source,
                    Document.deleted_at.is_(None),
                )
                .values(deleted_at=datetime.now(timezone.utc))
            )
            session.commit()
        return int(visible)

    def clear(self) -> None:
        with self._sessions() as session:
            session.execute(
                update(Document)
                .where(Document.kb_id == self.kb_id, Document.deleted_at.is_(None))
                .values(deleted_at=datetime.now(timezone.utc))
            )
            session.commit()

    def count(self) -> int:
        with self._sessions() as session:
            return int(session.scalar(
                select(func.count())
                .select_from(Chunk)
                .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
                .join(Document, Document.id == Chunk.document_id)
                .where(*self._visible_filters())
            ) or 0)

    def get_all_sources(self) -> list[str]:
        with self._sessions() as session:
            rows = session.scalars(
                select(Document.filename)
                .where(Document.kb_id == self.kb_id, Document.deleted_at.is_(None))
                .order_by(Document.filename)
            ).all()
        return list(rows)

    def _write_version(self, session: Session, source: str, pairs) -> None:
        first_meta = pairs[0][0].metadata
        document = session.scalar(
            select(Document).where(
                Document.kb_id == self.kb_id,
                Document.filename == source,
                Document.deleted_at.is_(None),
            )
        )
        if document is None:
            document = Document(
                kb_id=self.kb_id,
                filename=source[:500],
                created_by=self.user_id,
            )
            session.add(document)
            session.flush()
        else:
            session.execute(
                update(DocumentVersion)
                .where(
                    DocumentVersion.document_id == document.id,
                    DocumentVersion.is_current.is_(True),
                )
                .values(is_current=False)
            )

        version_no = session.scalar(
            select(func.max(DocumentVersion.version_no)).where(
                DocumentVersion.document_id == document.id
            )
        ) or 0
        checksum = first_meta.get("checksum") or hashlib.sha256(
            "\n".join(chunk.content for chunk, _ in pairs).encode("utf-8")
        ).hexdigest()
        version = DocumentVersion(
            document_id=document.id,
            version_no=version_no + 1,
            object_key=str(first_meta.get("object_key") or f"{self.kb_id}/{source}")[:1024],
            checksum=str(checksum)[:64],
            status="ready",
            is_current=True,
            created_by=self.user_id,
        )
        session.add(version)
        session.flush()

        for chunk, vector in pairs:
            row = Chunk(
                kb_id=self.kb_id,
                document_id=document.id,
                version_id=version.id,
                content=chunk.content,
                content_type=_chunk_type(chunk),
                page=_chunk_page(chunk),
                chapter=_meta_text(chunk.metadata.get("chapter")),
                section=_meta_text(chunk.metadata.get("section")),
                embedding=vector,
            )
            session.add(row)
            session.flush()
            for term, tf in _term_counts(chunk.content).items():
                session.add(ChunkTerm(chunk_id=row.id, term=term, tf=tf))

    def replace_version_chunks(self, version_id, chunks: list[TextChunk], vectors: list[list[float]]) -> int:
        """把切片写到已经建好的版本上。重跑任务时先清掉该版本已有切片。"""
        version_id = _as_uuid(version_id)
        if len(chunks) != len(vectors):
            raise ValueError("切片数量和向量数量不一致")
        dim = config.embedding.dimensions
        for vector in vectors:
            if len(vector) != dim:
                raise ValueError(f"向量维度是 {len(vector)}，当前列要求 {dim}")
        with self._sessions() as session:
            version = session.get(DocumentVersion, version_id)
            if version is None:
                raise ValueError("版本不存在")
            document = session.get(Document, version.document_id)
            if document is None or document.deleted_at is not None:
                raise ValueError("文档已删除")
            existing = session.scalars(select(Chunk.id).where(Chunk.version_id == version_id)).all()
            if existing:
                session.execute(delete(ChunkTerm).where(ChunkTerm.chunk_id.in_(existing)))
                session.execute(delete(Chunk).where(Chunk.version_id == version_id))
            for chunk, vector in zip(chunks, vectors):
                row = Chunk(
                    kb_id=document.kb_id,
                    document_id=document.id,
                    version_id=version.id,
                    content=chunk.content,
                    content_type=_chunk_type(chunk),
                    page=_chunk_page(chunk),
                    chapter=_meta_text(chunk.metadata.get("chapter")),
                    section=_meta_text(chunk.metadata.get("section")),
                    embedding=vector,
                )
                session.add(row)
                session.flush()
                for term, tf in _term_counts(chunk.content).items():
                    session.add(ChunkTerm(chunk_id=row.id, term=term, tf=tf))
            session.commit()
        return len(chunks)

    def _visible_filters(self):
        return (
            Chunk.kb_id == self.kb_id,
            DocumentVersion.is_current.is_(True),
            Document.deleted_at.is_(None),
            *_scope_clauses(self.kb_id, getattr(self, "scope", None)),
        )

    def _visible_query(self, distance=None):
        columns = [
            Chunk.id,
            Chunk.content,
            Chunk.chapter,
            Chunk.section,
            Chunk.page,
            Chunk.content_type,
            Document.filename,
            DocumentVersion.version_no,
        ]
        if distance is not None:
            columns.append(distance.label("distance"))
        return (
            select(*columns)
            .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
            .join(Document, Document.id == Chunk.document_id)
            .where(*self._visible_filters())
        )


class PgLexicalStore:
    """从 chunk_term 计算 BM25。新实例不携带上一进程的内存索引。"""

    def __init__(self, kb_id, engine):
        self.kb_id = _as_uuid(kb_id)
        self.engine = engine
        self._sessions = sessionmaker(bind=engine)

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        tokens = _tokenize(query)
        if not tokens or top_k <= 0:
            return []
        with self._sessions() as session:
            rows = session.execute(
                select(
                    Chunk.id,
                    Chunk.content,
                    Chunk.chapter,
                    Chunk.section,
                    Chunk.page,
                    Chunk.content_type,
                    Document.filename,
                    DocumentVersion.version_no,
                )
                .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
                .join(Document, Document.id == Chunk.document_id)
                .where(
                    Chunk.kb_id == self.kb_id,
                    DocumentVersion.is_current.is_(True),
                    Document.deleted_at.is_(None),
                    *_scope_clauses(self.kb_id, getattr(self, "scope", None)),
                )
            ).all()
            if not rows:
                return []
            lengths = dict(session.execute(
                select(ChunkTerm.chunk_id, func.sum(ChunkTerm.tf))
                .where(ChunkTerm.chunk_id.in_([row.id for row in rows]))
                .group_by(ChunkTerm.chunk_id)
            ).all())
            postings = session.execute(
                select(ChunkTerm.chunk_id, ChunkTerm.term, ChunkTerm.tf)
                .where(
                    ChunkTerm.chunk_id.in_([row.id for row in rows]),
                    ChunkTerm.term.in_(set(tokens)),
                )
            ).all()

        n = len(rows)
        avgdl = sum(int(lengths.get(row.id, 0)) for row in rows) / n or 1.0
        tf_by_chunk: dict = defaultdict(dict)
        df: dict[str, int] = defaultdict(int)
        for chunk_id, term, tf in postings:
            tf_by_chunk[chunk_id][term] = int(tf)
            df[term] += 1

        scored = []
        for row in rows:
            dl = int(lengths.get(row.id, 0))
            score = 0.0
            for token in tokens:
                freq = tf_by_chunk.get(row.id, {}).get(token, 0)
                if freq <= 0 or df[token] <= 0:
                    continue
                idf = math.log((n - df[token] + 0.5) / (df[token] + 0.5) + 1)
                score += idf * (freq * (_BM25_K1 + 1)) / (
                    freq + _BM25_K1 * (1 - _BM25_B + _BM25_B * dl / avgdl)
                )
            if score > 0:
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        top = scored[:top_k]
        if not top:
            return []
        max_score = top[0][0] or 1.0
        results = []
        for score, row in top:
            results.append(SearchResult(
                content=row.content,
                metadata=_hit_metadata(row, bm25_score=score),
                score=round(score / max_score, 4),
            ))
        return results

    @property
    def size(self) -> int:
        with self._sessions() as session:
            return int(session.scalar(
                select(func.count())
                .select_from(Chunk)
                .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
                .join(Document, Document.id == Chunk.document_id)
                .where(
                    Chunk.kb_id == self.kb_id,
                    DocumentVersion.is_current.is_(True),
                    Document.deleted_at.is_(None),
                    *_scope_clauses(self.kb_id, getattr(self, "scope", None)),
                )
            ) or 0)


def _term_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in _tokenize(text):
        token = token[:256]
        counts[token] = counts.get(token, 0) + 1
    return counts


def _meta_text(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[:200] if text else None


def _chunk_type(chunk) -> str:
    kind = str((chunk.metadata or {}).get("content_type") or "text").strip()
    return kind if kind in {"text", "table"} else "text"


def _chunk_page(chunk):
    value = (chunk.metadata or {}).get("page")
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _hit_metadata(row, **extra) -> dict:
    page = row.page
    metadata = {
        "id": str(row.id),
        "source": row.filename,
        "chapter": row.chapter or "",
        "section": row.section or "",
        "version": int(row.version_no),
        "page": int(page) if page is not None else None,
        "content_type": str(getattr(row, "content_type", None) or "text"),
    }
    metadata.update(extra)
    return metadata


def _to_result(row, score: float) -> SearchResult:
    return SearchResult(
        content=row.content,
        metadata=_hit_metadata(row),
        score=score,
    )
