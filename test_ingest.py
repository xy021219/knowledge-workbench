"""入库任务：上传只排队，worker 写切片，失败要留下原因。"""

from pathlib import Path

import pytest
from sqlalchemy import text

from test_pg_store import _engine, _seed, _vector, _wipe


class ScriptedEmbedder:
    def __init__(self):
        self.calls = 0
        self.fail = False

    def embed(self, texts):
        self.calls += 1
        if self.fail:
            raise RuntimeError("嵌入服务不可用")
        return [_vector(sum(ord(ch) for ch in text)) for text in texts]


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，入库用例未跑：{exc}")
    yield eng
    eng.dispose()


def _storage(engine, tmp_path: Path):
    from rag.object_store import LocalObjectStore

    user_id, kb_id, _kb_b = _seed(engine, "ingest")
    return user_id, kb_id, LocalObjectStore(tmp_path)


def _job(engine, job_id: str):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT j.status AS job_status, j.error AS job_error, "
                "v.status AS version_status, v.error AS version_error "
                "FROM ingestion_job j JOIN document_version v ON v.id = j.version_id "
                "WHERE j.id = :id"
            ),
            {"id": job_id},
        ).mappings().one()


def test_second_upload_is_searched_and_old_chunks_remain(engine, tmp_path: Path):
    """上传时就做向量化，或第二次上传仍能搜到旧正文，这个用例会失败。"""
    from rag.ingest import process_next, submit_upload
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore

    user_id, kb_id, objects = _storage(engine, tmp_path)
    embedder = ScriptedEmbedder()
    try:
        first = submit_upload(engine, objects, kb_id, user_id, "note.txt", "旧标记 OLDTOKEN".encode())
        assert embedder.calls == 0
        assert process_next(engine, objects, embedder) is True

        second = submit_upload(engine, objects, kb_id, user_id, "note.txt", "新标记 NEWTOKEN".encode())
        assert process_next(engine, objects, embedder) is True
        assert first != second

        store = PgVectorStore(kb_id, user_id, engine)
        found = store.search(embedder.embed(["新标记 NEWTOKEN"])[0], top_k=5)
        contents = [item.content for item in found]
        assert any("NEWTOKEN" in item for item in contents)
        assert all("OLDTOKEN" not in item for item in contents)
        assert PgLexicalStore(kb_id, engine).search("OLDTOKEN", top_k=5) == []
        assert PgLexicalStore(kb_id, engine).search("NEWTOKEN", top_k=5)[0].content.find("NEWTOKEN") >= 0

        with engine.connect() as conn:
            old_rows = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb AND content LIKE '%OLDTOKEN%'"),
                {"kb": kb_id},
            ).scalar()
        assert old_rows >= 1
    finally:
        _wipe(engine, user_id)


def test_failed_job_keeps_the_reason_and_can_retry(engine, tmp_path: Path):
    """失败后如果状态仍是排队，或错误原因为空，这个用例会失败。"""
    from rag.ingest import process_next, retry_job, submit_upload
    from rag.pg_vector_store import PgVectorStore

    user_id, kb_id, objects = _storage(engine, tmp_path)
    embedder = ScriptedEmbedder()
    embedder.fail = True
    try:
        job_id = submit_upload(engine, objects, kb_id, user_id, "bad.txt", "失败样本 FAILTOKEN".encode())
        assert process_next(engine, objects, embedder) is True
        failed = _job(engine, job_id)
        assert failed["job_status"] == "failed"
        assert "嵌入服务不可用" in (failed["job_error"] or "")
        assert failed["version_status"] == "failed"
        assert "嵌入服务不可用" in (failed["version_error"] or "")

        embedder.fail = False
        retry_job(engine, job_id)
        assert process_next(engine, objects, embedder) is True
        assert _job(engine, job_id)["job_status"] == "ready"
        found = PgVectorStore(kb_id, user_id, engine).search(
            embedder.embed(["失败样本 FAILTOKEN"])[0], top_k=5
        )
        assert any("FAILTOKEN" in item.content for item in found)
    finally:
        _wipe(engine, user_id)


def test_blank_file_fails_without_embedding(engine, tmp_path: Path):
    """空白文件被标成成功，或仍然调用了嵌入，这个用例会失败。"""
    from rag.ingest import process_next, submit_upload

    user_id, kb_id, objects = _storage(engine, tmp_path)
    embedder = ScriptedEmbedder()
    try:
        job_id = submit_upload(engine, objects, kb_id, user_id, "blank.txt", b" \n")
        assert process_next(engine, objects, embedder) is True
        failed = _job(engine, job_id)
        assert failed["job_status"] == "failed"
        assert failed["version_status"] == "failed"
        assert "没有可入库的文本" in (failed["job_error"] or "")
        assert embedder.calls == 0
    finally:
        _wipe(engine, user_id)


def test_delete_removes_hits_and_writes_audit(engine, tmp_path: Path):
    """删除后仍能搜到正文，或 audit_log 没有删除记录，这个用例会失败。"""
    from rag.ingest import delete_document, process_next, submit_upload
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore

    user_id, kb_id, objects = _storage(engine, tmp_path)
    embedder = ScriptedEmbedder()
    try:
        submit_upload(engine, objects, kb_id, user_id, "gone.txt", "待删句子 DELETETOKEN".encode())
        process_next(engine, objects, embedder)
        delete_document(engine, kb_id, user_id, "gone.txt")

        found = PgVectorStore(kb_id, user_id, engine).search(
            embedder.embed(["待删句子 DELETETOKEN"])[0], top_k=5
        )
        assert all("DELETETOKEN" not in item.content for item in found)
        lexical = PgLexicalStore(kb_id, engine).search("DELETETOKEN", top_k=5)
        assert lexical == []
        with engine.connect() as conn:
            action = conn.execute(
                text(
                    "SELECT action, object_type FROM audit_log "
                    "WHERE kb_id = :kb AND action = 'delete'"
                ),
                {"kb": kb_id},
            ).mappings().one()
            kept = conn.execute(
                text(
                    "SELECT count(*) FROM chunk c "
                    "JOIN document d ON d.id = c.document_id "
                    "WHERE d.kb_id = :kb AND d.deleted_at IS NOT NULL "
                    "AND c.content LIKE '%DELETETOKEN%'"
                ),
                {"kb": kb_id},
            ).scalar_one()
        assert action["object_type"] == "document"
        assert kept >= 1
    finally:
        _wipe(engine, user_id)


def test_table_chunks_keep_page_and_txt_replace_stays_current(engine, tmp_path: Path):
    """表格块没有页码，或 TXT 被编出页码，或同名替换后仍搜到旧正文，这个用例会失败。"""
    from rag.ingest import delete_document, process_next, submit_upload
    from rag.pg_vector_store import PgLexicalStore
    from test_tables import _docx, _pdf

    user_id, kb_id, objects = _storage(engine, tmp_path)
    embedder = ScriptedEmbedder()
    docx_path = tmp_path / "sample.docx"
    pdf_path = tmp_path / "sample.pdf"
    _docx(docx_path)
    _pdf(pdf_path)
    try:
        submit_upload(engine, objects, kb_id, user_id, "sample.docx", docx_path.read_bytes())
        submit_upload(engine, objects, kb_id, user_id, "sample.pdf", pdf_path.read_bytes())
        submit_upload(engine, objects, kb_id, user_id, "note.txt", "第1章 说明\n普通正文 TXTONLY".encode())
        while process_next(engine, objects, embedder):
            pass

        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT d.filename, c.content, c.content_type, c.page, c.chapter "
                    "FROM chunk c JOIN document d ON d.id = c.document_id "
                    "JOIN document_version v ON v.id = c.version_id "
                    "WHERE c.kb_id = :kb AND v.is_current"
                ),
                {"kb": kb_id},
            ).mappings().all()
            statuses = conn.execute(
                text(
                    "SELECT v.status FROM document_version v "
                    "JOIN document d ON d.id = v.document_id WHERE d.kb_id = :kb "
                    "UNION SELECT status FROM ingestion_job WHERE kb_id = :kb"
                ),
                {"kb": kb_id},
            ).scalars().all()
        docx_tables = [row for row in rows if row["filename"] == "sample.docx" and row["content_type"] == "table"]
        pdf_tables = [row for row in rows if row["filename"] == "sample.pdf" and row["content_type"] == "table"]
        txt_rows = [row for row in rows if row["filename"] == "note.txt"]
        assert any("DOCXCELL" in row["content"] and row["page"] == 1 and "第1章" in (row["chapter"] or "") for row in docx_tables)
        assert any("PDFCELL" in row["content"] and row["page"] == 1 for row in pdf_tables)
        assert txt_rows and all(row["page"] is None and row["content_type"] == "text" for row in txt_rows)
        assert set(statuses) <= {"queued", "running", "ready", "failed"}

        submit_upload(engine, objects, kb_id, user_id, "note.txt", "第1章 说明\n新正文 TXTNEW".encode())
        while process_next(engine, objects, embedder):
            pass
        lexical = PgLexicalStore(kb_id, engine)
        assert lexical.search("TXTONLY", top_k=5) == []
        assert any("TXTNEW" in item.content for item in lexical.search("TXTNEW", top_k=5))

        delete_document(engine, kb_id, user_id, "sample.docx")
        assert lexical.search("DOCXCELL", top_k=5) == []
    finally:
        _wipe(engine, user_id)
