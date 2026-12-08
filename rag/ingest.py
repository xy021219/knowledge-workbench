"""上传只建立版本和任务。切分与向量化由 worker 领取后执行。"""

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from config import config
from db.models import AuditLog, Document, DocumentTag, DocumentVersion, IngestionJob
from rag.document_loader import DocumentLoader
from rag.pg_vector_store import PgVectorStore
from rag.text_splitter import TextSplitter

QUEUED = "queued"
RUNNING = "running"
READY = "ready"
FAILED = "failed"


def recognize_page(page_no: int) -> str:
    """没有文字层时才调用。这一批没有视觉模型，调用即失败。"""
    del page_no
    raise RuntimeError("没有识别模型")


def submit_upload(engine, objects, kb_id, user_id, filename: str, data: bytes) -> str:
    """保存文件并写入排队任务。这里不做切分，也不做向量化。"""
    kb_id = _uuid(kb_id)
    user_id = _uuid(user_id)
    safe_name = _safe_filename(filename)
    key = f"{kb_id}/{uuid4().hex}/{safe_name}"
    objects.put(key, data)
    checksum = hashlib.sha256(data).hexdigest()
    with Session(engine) as session:
        document = session.scalar(
            select(Document).where(
                Document.kb_id == kb_id,
                Document.filename == safe_name,
                Document.deleted_at.is_(None),
            )
        )
        action = "upload"
        if document is None:
            document = Document(kb_id=kb_id, filename=safe_name, created_by=user_id)
            session.add(document)
            session.flush()
        else:
            action = "replace"
            for version in session.scalars(
                select(DocumentVersion).where(
                    DocumentVersion.document_id == document.id,
                    DocumentVersion.is_current.is_(True),
                )
            ):
                version.is_current = False
            session.flush()
        version_no = session.scalar(
            select(DocumentVersion.version_no)
            .where(DocumentVersion.document_id == document.id)
            .order_by(DocumentVersion.version_no.desc())
            .limit(1)
        ) or 0
        version = DocumentVersion(
            document_id=document.id,
            version_no=version_no + 1,
            object_key=key,
            checksum=checksum,
            status=QUEUED,
            is_current=True,
            created_by=user_id,
        )
        session.add(version)
        session.flush()
        job = IngestionJob(kb_id=kb_id, version_id=version.id, status=QUEUED)
        session.add(job)
        session.add(AuditLog(
            kb_id=kb_id,
            user_id=user_id,
            action=action,
            object_type="document_version",
            object_id=str(version.id),
        ))
        session.commit()
        return str(job.id)


def process_next(engine, objects, embedding_model) -> bool:
    """领取一条排队任务。没有任务时返回 False。失败会写下原因，不会停在排队。"""
    claimed = _claim(engine)
    if claimed is None:
        return False
    job_id, version_id = claimed
    try:
        _run(engine, objects, embedding_model, job_id, version_id)
    except Exception as exc:
        _finish(engine, job_id, version_id, FAILED, str(exc))
    return True


def retry_job(engine, job_id: str, user_id=None) -> None:
    """失败任务回到排队。已经成功或仍在跑的任务不动。所有者重跑时记一条审计。"""
    with Session(engine) as session:
        job = session.get(IngestionJob, _uuid(job_id))
        if job is None or job.status != FAILED:
            return
        version = session.get(DocumentVersion, job.version_id)
        job.status = QUEUED
        job.error = None
        job.started_at = None
        job.finished_at = None
        if version is not None:
            version.status = QUEUED
            version.error = None
        if user_id is not None:
            session.add(AuditLog(
                kb_id=job.kb_id,
                user_id=_uuid(user_id),
                action="retry",
                object_type="ingestion_job",
                object_id=str(job.id),
            ))
        session.commit()


def retry_failed(engine, kb_id, user_id=None) -> int:
    with Session(engine) as session:
        jobs = session.scalars(
            select(IngestionJob).where(
                IngestionJob.kb_id == _uuid(kb_id),
                IngestionJob.status == FAILED,
            )
        ).all()
        ids = [str(job.id) for job in jobs]
    for job_id in ids:
        retry_job(engine, job_id, user_id)
    return len(ids)


def delete_document(engine, kb_id, user_id, filename: str) -> None:
    """标记删除，并记一条审计。各版本切片还在表里，检索条件会排除它们。"""
    with Session(engine) as session:
        document = session.scalar(
            select(Document).where(
                Document.kb_id == _uuid(kb_id),
                Document.filename == _safe_filename(filename),
                Document.deleted_at.is_(None),
            )
        )
        if document is None:
            return
        document.deleted_at = datetime.now(timezone.utc)
        session.execute(delete(DocumentTag).where(DocumentTag.document_id == document.id))
        session.add(AuditLog(
            kb_id=document.kb_id,
            user_id=_uuid(user_id),
            action="delete",
            object_type="document",
            object_id=str(document.id),
        ))
        session.commit()


def list_jobs(engine, kb_id, limit: int = 8) -> list[dict]:
    with Session(engine) as session:
        rows = session.execute(
            select(IngestionJob, Document.filename)
            .join(DocumentVersion, DocumentVersion.id == IngestionJob.version_id)
            .join(Document, Document.id == DocumentVersion.document_id)
            .where(IngestionJob.kb_id == _uuid(kb_id))
            .order_by(IngestionJob.created_at.desc())
            .limit(limit)
        ).all()
    return [
        {
            "id": str(job.id),
            "filename": filename,
            "status": job.status,
            "error": job.error or "",
        }
        for job, filename in rows
    ]


def _claim(engine):
    with Session(engine) as session:
        job = session.scalar(
            select(IngestionJob)
            .where(IngestionJob.status == QUEUED)
            .order_by(IngestionJob.created_at, IngestionJob.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if job is None:
            return None
        job.status = RUNNING
        job.started_at = datetime.now(timezone.utc)
        job.error = None
        version = session.get(DocumentVersion, job.version_id)
        if version is not None:
            version.status = RUNNING
            version.error = None
        claimed = (job.id, job.version_id)
        session.commit()
        return claimed


def _run(engine, objects, embedding_model, job_id, version_id) -> None:
    with Session(engine) as session:
        version = session.get(DocumentVersion, version_id)
        document = session.get(Document, version.document_id)
        if document.deleted_at is not None:
            deleted = True
            object_key = version.object_key
            filename = document.filename
            kb_id = document.kb_id
            user_id = version.created_by
        else:
            deleted = False
            object_key = version.object_key
            filename = document.filename
            kb_id = document.kb_id
            user_id = version.created_by
    if deleted:
        _finish(engine, job_id, version_id, FAILED, "文档已删除")
        return
    loaded = DocumentLoader().load(objects.path(object_key))
    loaded.metadata["source"] = filename
    chunks = TextSplitter(
        chunk_size=config.split.chunk_size,
        chunk_overlap=config.split.chunk_overlap,
    ).split(loaded)
    if not chunks:
        _finish(engine, job_id, version_id, FAILED, "没有可入库的文本")
        return
    vectors = embedding_model.embed([chunk.content for chunk in chunks])
    PgVectorStore(kb_id, user_id, engine).replace_version_chunks(version_id, chunks, vectors)
    _finish(engine, job_id, version_id, READY, None)


def _finish(engine, job_id, version_id, status: str, error: str | None) -> None:
    with Session(engine) as session:
        job = session.get(IngestionJob, job_id)
        version = session.get(DocumentVersion, version_id)
        now = datetime.now(timezone.utc)
        if job is not None:
            job.status = status
            job.error = error
            job.finished_at = now
        if version is not None:
            version.status = status
            version.error = error
        session.commit()


def _safe_filename(filename: str) -> str:
    name = Path(filename).name
    if not name or name in (".", "..") or "\\" in name or "/" in name:
        raise ValueError(f"非法文件名：{filename}")
    return name[:500]


def _uuid(value) -> UUID:
    if isinstance(value, UUID):
        return value
    return UUID(str(value))
