"""没有文字层的页才识别。失败写明页码，整次任务不留半截切片。"""

import os
from pathlib import Path

import pytest
from sqlalchemy import text

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

from test_ingest import ScriptedEmbedder, _job, _storage
from test_pg_store import _engine, _wipe


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，扫描页用例未跑：{exc}")
    yield eng
    eng.dispose()


def _mixed_pdf(path: Path) -> None:
    """第 1 页有文字层，第 2 页只有一条线。"""
    page1 = b"BT\n/F1 12 Tf\n40 200 Td (TEXTKEEP) Tj\nET\n"
    page2 = b"40 100 m 200 100 l S\n"
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 320] "
        b"/Contents 4 0 R /Resources << /Font << /F1 7 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length " + str(len(page1)).encode() + b" >> stream\n" + page1 + b"endstream\nendobj\n",
        b"5 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 320] "
        b"/Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >> endobj\n",
        b"6 0 obj << /Length " + str(len(page2)).encode() + b" >> stream\n" + page2 + b"endstream\nendobj\n",
        b"7 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    body = b"%PDF-1.4\n"
    offsets = [0]
    for item in objects:
        offsets.append(len(body))
        body += item
    xref = len(body)
    body += f"xref\n0 {len(offsets)}\n".encode()
    body += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        body += f"{offset:010d} 00000 n \n".encode()
    body += f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(body)


def _offline(monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")


def _install_recognizer(recognize):
    import rag.ingest as ingest

    previous = getattr(ingest, "recognize_page", None)
    had = hasattr(ingest, "recognize_page")
    ingest.recognize_page = recognize
    return ingest, previous, had


def _restore_recognizer(ingest, previous, had) -> None:
    if had:
        ingest.recognize_page = previous
    else:
        del ingest.recognize_page


def test_only_the_textless_page_is_recognized(tmp_path, monkeypatch):
    """有文字层的页被识别，或识别结果没带上这一页，这个用例会失败。"""
    from rag.document_loader import DocumentLoader

    _offline(monkeypatch)
    calls = []

    def recognize(page_no):
        calls.append(page_no)
        return "扫描正文 SCANKEEP"

    pdf = tmp_path / "mixed.pdf"
    _mixed_pdf(pdf)
    document = DocumentLoader().load_digital_pdf(pdf, recognize=recognize)
    assert calls == [2]
    recognized = [block for block in document.blocks if "SCANKEEP" in block["content"]]
    assert len(recognized) == 1
    assert recognized[0]["content_type"] == "text"
    assert recognized[0]["page"] == 2
    assert any(
        "TEXTKEEP" in block["content"] and block["page"] == 1 and "SCANKEEP" not in block["content"]
        for block in document.blocks
    )


def test_failed_recognize_names_the_page_and_keeps_no_partial_document(tmp_path, monkeypatch):
    """识别失败仍返回前一页，或错误没写明页码，这个用例会失败。"""
    from rag.document_loader import DocumentLoader

    _offline(monkeypatch)
    pdf = tmp_path / "mixed.pdf"
    _mixed_pdf(pdf)

    def recognize(page_no):
        del page_no
        raise RuntimeError("识别引擎不可用")

    with pytest.raises(RuntimeError) as caught:
        DocumentLoader().load_digital_pdf(pdf, recognize=recognize)
    assert str(caught.value) == "第2页没有文字层，识别失败"


def test_recognized_text_enters_the_current_version(engine, tmp_path, monkeypatch):
    """识别出的正文没进当前版本，或页码不是缺文字层的那一页，这个用例会失败。"""
    from config import config
    from rag.ingest import process_next, submit_upload

    _offline(monkeypatch)
    calls = []

    def recognize(page_no):
        calls.append(page_no)
        return "扫描正文 SCANKEEP"

    user_id, kb_id, objects = _storage(engine, tmp_path)
    pdf = tmp_path / "mixed.pdf"
    _mixed_pdf(pdf)
    installed = _install_recognizer(recognize)
    try:
        submit_upload(engine, objects, kb_id, user_id, "mixed.pdf", pdf.read_bytes())
        assert process_next(engine, objects, ScriptedEmbedder()) is True
        assert calls == [2]
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT c.content, c.content_type, c.page "
                    "FROM chunk c JOIN document_version v ON v.id = c.version_id "
                    "WHERE c.kb_id = :kb AND v.is_current"
                ),
                {"kb": kb_id},
            ).mappings().all()
        assert any(
            "SCANKEEP" in row["content"] and row["page"] == 2 and row["content_type"] == "text"
            for row in rows
        )
        assert any("TEXTKEEP" in row["content"] and row["page"] == 1 for row in rows)
        assert (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
            config.retrieve.top_k,
        ) == (20, 10, 0.7, 1200, 3)
    finally:
        _restore_recognizer(*installed)
        _wipe(engine, user_id)


def test_failed_scan_retries_one_row_without_a_new_version(engine, tmp_path, monkeypatch):
    """失败没写明页码、写入了半截切片、重试新建了版本，或没权限也能重试，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from test_api import _login

    _offline(monkeypatch)

    def recognize(page_no):
        del page_no
        raise RuntimeError("识别引擎不可用")

    user_id, kb_id, _objects = _storage(engine, tmp_path)
    objects = LocalObjectStore(tmp_path / "api-objects")
    pdf = tmp_path / "mixed.pdf"
    _mixed_pdf(pdf)
    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), answerer=None, objects=objects)
    client = TestClient(app)
    _login(client, engine, user_id)
    installed = _install_recognizer(recognize)
    reader_id = None
    try:
        uploaded = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("mixed.pdf", pdf.read_bytes(), "application/pdf")},
        )
        assert uploaded.status_code == 200
        job_id = uploaded.json()["job_id"]
        assert process_next(engine, objects, ScriptedEmbedder()) is True
        failed = _job(engine, job_id)
        assert failed["job_status"] == "failed"
        assert failed["version_status"] == "failed"
        assert failed["job_error"] == "第2页没有文字层，识别失败"
        assert failed["version_error"] == "第2页没有文字层，识别失败"
        with engine.connect() as conn:
            chunks = conn.execute(
                text(
                    "SELECT count(*) FROM chunk c JOIN ingestion_job j ON j.version_id = c.version_id "
                    "WHERE j.id = :id"
                ),
                {"id": job_id},
            ).scalar()
            versions = conn.execute(
                text(
                    "SELECT count(*) FROM document_version WHERE document_id IN "
                    "(SELECT id FROM document WHERE kb_id = :kb AND filename = 'mixed.pdf')"
                ),
                {"kb": kb_id},
            ).scalar()
        assert chunks == 0
        assert versions == 1

        reader_id = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": "扫描只读", "role": "只读"},
        ).json()["user_id"]
        reader = TestClient(app)
        _login(reader, engine, reader_id)
        assert reader.post(
            f"/api/knowledge-bases/{kb_id}/jobs/{job_id}/retry",
        ).status_code == 403

        retried = client.post(f"/api/knowledge-bases/{kb_id}/jobs/{job_id}/retry")
        assert retried.status_code == 200
        assert _job(engine, job_id)["job_status"] == "queued"
        with engine.connect() as conn:
            versions_after = conn.execute(
                text(
                    "SELECT count(*) FROM document_version WHERE document_id IN "
                    "(SELECT id FROM document WHERE kb_id = :kb AND filename = 'mixed.pdf')"
                ),
                {"kb": kb_id},
            ).scalar()
            audits = conn.execute(
                text(
                    "SELECT action, object_type, object_id FROM audit_log "
                    "WHERE kb_id = :kb AND action = 'retry'"
                ),
                {"kb": kb_id},
            ).mappings().all()
        assert versions_after == 1
        assert any(
            row["object_type"] == "ingestion_job" and row["object_id"] == job_id
            for row in audits
        )
    finally:
        _restore_recognizer(*installed)
        _wipe(engine, user_id)
        if reader_id is not None:
            _wipe(engine, reader_id)
