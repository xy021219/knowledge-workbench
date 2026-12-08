"""PostgreSQL 存储：库之间不可见，词法索引重启后还在。"""

import os
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from config import config
from db.urls import assert_distinct_databases, database_name
from rag.text_splitter import Chunk


def _engine():
    assert_distinct_databases(config.database_url, config.test_database_url)
    if database_name(config.test_database_url) != "rag_test":
        raise RuntimeError("测试必须落在 rag_test")
    os.environ["MIGRATION_DATABASE_URL"] = config.test_database_url
    try:
        command.upgrade(Config("alembic.ini"), "head")
    finally:
        os.environ.pop("MIGRATION_DATABASE_URL", None)
    return create_engine(config.test_database_url, poolclass=NullPool)


def _vector(slot: int) -> list[float]:
    dim = config.embedding.dimensions
    values = [0.0] * dim
    values[slot % dim] = 1.0
    values[(slot * 17) % dim] = 0.25
    norm = sum(v * v for v in values) ** 0.5
    return [v / norm for v in values]


def _wipe(engine, user_id: UUID) -> None:
    with engine.begin() as conn:
        kb_ids = conn.execute(
            text("SELECT id FROM knowledge_base WHERE owner_id = :u"),
            {"u": user_id},
        ).scalars().all()
        for kb in kb_ids:
            params = {"kb": kb}
            conn.execute(text(
                "DELETE FROM chunk_term WHERE chunk_id IN (SELECT id FROM chunk WHERE kb_id = :kb)"
            ), params)
            conn.execute(text("DELETE FROM chunk WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM ingestion_job WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM query_trace WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM audit_log WHERE kb_id = :kb"), params)
            conn.execute(text(
                "DELETE FROM answer_mark WHERE session_id IN (SELECT id FROM chat_session WHERE kb_id = :kb)"
            ), params)
            conn.execute(text(
                "DELETE FROM chat_message WHERE session_id IN (SELECT id FROM chat_session WHERE kb_id = :kb)"
            ), params)
            conn.execute(text(
                "DELETE FROM chat_summary WHERE session_id IN (SELECT id FROM chat_session WHERE kb_id = :kb)"
            ), params)
            conn.execute(text("DELETE FROM chat_session WHERE kb_id = :kb"), params)
            conn.execute(text(
                "DELETE FROM document_version WHERE document_id IN (SELECT id FROM document WHERE kb_id = :kb)"
            ), params)
            conn.execute(text("DELETE FROM version_comparison WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM document_tag WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM document WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM kb_member WHERE kb_id = :kb"), params)
            conn.execute(text(
                "DELETE FROM kb_role_permission WHERE role_id IN (SELECT id FROM kb_role WHERE kb_id = :kb)"
            ), params)
            conn.execute(text("DELETE FROM kb_role WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM knowledge_base WHERE id = :kb"), params)
        conn.execute(text(
            "DELETE FROM answer_mark WHERE user_id = :u "
            "OR session_id IN (SELECT id FROM chat_session WHERE user_id = :u)"
        ), {"u": user_id})
        conn.execute(text(
            "DELETE FROM chat_message WHERE session_id IN (SELECT id FROM chat_session WHERE user_id = :u)"
        ), {"u": user_id})
        conn.execute(text(
            "DELETE FROM chat_summary WHERE session_id IN (SELECT id FROM chat_session WHERE user_id = :u)"
        ), {"u": user_id})
        conn.execute(text(
            "DELETE FROM query_trace WHERE session_id IN (SELECT id FROM chat_session WHERE user_id = :u)"
        ), {"u": user_id})
        conn.execute(text("DELETE FROM chat_session WHERE user_id = :u"), {"u": user_id})
        conn.execute(text("DELETE FROM audit_log WHERE user_id = :u"), {"u": user_id})
        conn.execute(text("DELETE FROM kb_member WHERE user_id = :u"), {"u": user_id})
        conn.execute(text("DELETE FROM user_permission WHERE user_id = :u"), {"u": user_id})
        conn.execute(text("DELETE FROM access_token WHERE user_id = :u"), {"u": user_id})
        conn.execute(text("DELETE FROM app_user WHERE id = :u"), {"u": user_id})


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，存储用例未跑：{exc}")
    yield eng
    eng.dispose()


def _seed(engine, label: str):
    from db.models import AppUser, KnowledgeBase
    from sqlalchemy.orm import Session

    with Session(engine) as session:
        user = AppUser(name=f"tester-{label}-{uuid4().hex[:8]}")
        session.add(user)
        session.flush()
        kb_a = KnowledgeBase(name=f"{label}-A", owner_id=user.id)
        kb_b = KnowledgeBase(name=f"{label}-B", owner_id=user.id)
        session.add_all([kb_a, kb_b])
        session.flush()
        from rag.authz import ROLE_ADMIN, add_member, ensure_library_roles
        ensure_library_roles(session, kb_a.id)
        ensure_library_roles(session, kb_b.id)
        add_member(session, kb_a.id, user.id, ROLE_ADMIN)
        add_member(session, kb_b.id, user.id, ROLE_ADMIN)
        session.commit()
        return user.id, kb_a.id, kb_b.id


def test_search_returns_only_current_chunks_from_the_same_kb(engine):
    """去掉 kb_id 或 is_current 条件后，另一个库或旧版本的正文会出现在结果里。"""
    from rag.pg_vector_store import PgVectorStore

    user_id, kb_a, kb_b = _seed(engine, "vec")
    try:
        store_a = PgVectorStore(kb_a, user_id, engine)
        store_b = PgVectorStore(kb_b, user_id, engine)
        shared = _vector(3)
        store_a.write_chunks(
            [Chunk("库A旧版本正文", {"source": "a.txt"})],
            [shared],
        )
        store_b.write_chunks(
            [Chunk("库B专有正文", {"source": "b.txt", "chapter": "第2章"})],
            [shared],
        )
        store_a.write_chunks(
            [Chunk("库A当前正文", {"source": "a.txt", "chapter": "第1章", "section": "1.1"})],
            [shared],
        )

        found = store_a.search(shared, top_k=5)
        assert [item.content for item in found] == ["库A当前正文"]
        assert found[0].metadata["source"] == "a.txt"
        assert found[0].metadata["chapter"] == "第1章"
        assert found[0].metadata["section"] == "1.1"
        assert found[0].metadata["id"]
        assert [item.content for item in store_b.search(shared, top_k=5)] == ["库B专有正文"]

        store_a.delete_by_source("a.txt")
        after_delete = store_a.search(shared, top_k=5)
        assert [item.content for item in after_delete] == []
        assert store_a.count() == 0
    finally:
        _wipe(engine, user_id)


def test_lexical_search_survives_a_new_instance(engine):
    """词如果只留在进程内存里，新实例会查不到 MAT-A001。"""
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore

    user_id, kb_a, kb_b = _seed(engine, "lex")
    try:
        writer = PgVectorStore(kb_a, user_id, engine)
        writer.write_chunks(
            [Chunk("旧编码 GONE-1 不应再被查到", {"source": "part.txt"})],
            [_vector(7)],
        )
        writer.write_chunks(
            [Chunk("物料编码 MAT-A001 仅在库A", {"source": "part.txt", "chapter": "第1章"})],
            [_vector(6)],
        )
        PgVectorStore(kb_b, user_id, engine).write_chunks(
            [Chunk("物料编码 MAT-A001 出现在库B", {"source": "other.txt"})],
            [_vector(8)],
        )
        del writer

        again = PgLexicalStore(kb_a, engine)
        hits = again.search("MAT-A001", top_k=5)
        assert [item.content for item in hits] == ["物料编码 MAT-A001 仅在库A"]
        assert hits[0].metadata["source"] == "part.txt"
        assert hits[0].metadata["chapter"] == "第1章"
        assert PgLexicalStore(kb_b, engine).search("MAT-A001", top_k=5)[0].content.startswith("物料编码 MAT-A001 出现在库B")
        assert again.search("GONE-1", top_k=5) == []
    finally:
        _wipe(engine, user_id)


def test_a_soft_deleted_document_is_not_a_current_version(engine):
    """只看 is_current 会把删掉的文档当成当前版。

    删文档是软删（`deleted_at` 置上），各版本切片还在表里、`is_current` 仍为真。
    若查询只写 `is_current`，已删文档会被算进当前文件名和检索结果——
    这就是「四个同名文档、三个当前版」那种看起来像「第 2 版被覆盖」的假象。
    """
    from rag.agent import current_filenames
    from rag.compare import _documents
    from rag.pg_memory import PgMemoryStore  # noqa: F401  （保证模块可导入）
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore

    user_id, kb_a, _kb_b = _seed(engine, "softdel")
    try:
        store = PgVectorStore(kb_a, user_id, engine)
        store.write_chunks([Chunk("员工每年年假为五天。", {"source": "手册.txt"})], [_vector(11)])

        assert current_filenames(engine, kb_a, None) == ["手册.txt"]
        # 软删之后：还在库里的文件列表里没有它，检索也查不到。
        from rag.ingest import delete_document

        delete_document(engine, kb_a, user_id, "手册.txt")

        assert current_filenames(engine, kb_a, None) == []
        assert _documents(engine, kb_a, None) == []
        assert store.search(_vector(11), top_k=5) == []
        assert PgLexicalStore(kb_a, engine).search("年假", top_k=5) == []
        assert store.count() == 0
    finally:
        _wipe(engine, user_id)


def test_memory_is_scoped_to_kb_and_reread_after_new_instance(engine):
    """会话如果写成 SQLite 或跨库可读，新实例会丢消息，或另一个库能看见它。"""
    from rag.pg_memory import PgMemoryStore

    user_id, kb_a, kb_b = _seed(engine, "mem")
    try:
        first = PgMemoryStore(kb_a, user_id, engine)
        sid = first.create_session("库A对话")
        first.add_message(sid, "user", "只属于库A")
        first.pin_session(sid, True)

        second = PgMemoryStore(kb_a, user_id, engine)
        msgs = second.get_session_messages(sid)
        assert [item["content"] for item in msgs] == ["只属于库A"]
        listed = second.list_sessions()
        assert listed[0]["id"] == sid
        assert listed[0]["pinned"] is True
        assert listed[0]["count"] == 1

        other = PgMemoryStore(kb_b, user_id, engine)
        assert other.get_session(sid) is None
        assert other.list_sessions() == []

        for i in range(1, 4):
            second.add_message(sid, "user", f"消息{i}")
        second.trim_session(sid, keep=2)
        kept = second.get_session_messages(sid)
        assert [item["content"] for item in kept] == ["消息2", "消息3"]
        assert second.get_session(sid)["summary"]
    finally:
        _wipe(engine, user_id)


def test_product_storage_opens_object_store_and_postgres(engine, tmp_path: Path):
    """产品入口如果仍写 memory.db 或绕过对象存储，这个用例会失败。"""
    from rag.pg_memory import PgMemoryStore
    from rag.product import open_product_storage

    storage = open_product_storage(
        embedding_model=None,
        database_url=config.test_database_url,
        object_root=tmp_path,
    )
    try:
        assert isinstance(storage.memory, PgMemoryStore)
        assert database_name(str(storage.engine.url)) == "rag_test"
        storage.objects.put(f"{storage.kb_id}/note.txt", b"hello")
        assert storage.objects.get(f"{storage.kb_id}/note.txt") == b"hello"
        again = open_product_storage(
            embedding_model=None,
            database_url=config.test_database_url,
            object_root=tmp_path,
        )
        assert again.kb_id == storage.kb_id
        assert again.user_id == storage.user_id
    finally:
        _wipe(engine, storage.user_id)
