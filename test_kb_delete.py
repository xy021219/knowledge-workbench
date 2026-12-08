"""删库接口：权限、确认、删干净、审计留下。

删库是唯一的物理删除操作。这几组断言要保证：

- 没有 `kb:delete` 权限的人删不掉（只读、普通成员）。
- 不传确认或确认不匹配时删不掉，库还在。
- 删完之后，属于这个库的每一张表都没有行了。
- `audit_log` 里这个库**历史**还在（kb_id 指向已删的库），另加一条删库记录。
- 别的东西不受影响：同一个人别的库、别人同名库都不动。

全部在 `rag_test` 上跑。
"""

import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

FOUR_STEP = (20, 10, 0.7, 1200, 3)


@pytest.fixture(scope="module")
def engine():
    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，删库用例未跑：{exc}")
    yield eng
    eng.dispose()


def _workspace(engine, label: str):
    """一个用户、两个库：一个待删，一个用来验证「别的库不受影响」。"""
    from fastapi.testclient import TestClient
    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.object_store import LocalObjectStore
    from test_api import ScriptedEmbedder, _login
    from test_pg_store import _seed

    user_id, kb_a, kb_b = _seed(engine, label)
    objects = LocalObjectStore(__import__("pathlib").Path(f"/tmp/kbdel-{label}-{uuid4().hex[:6]}"))
    embedder = ScriptedEmbedder()
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=OverlapReranker(), objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    return client, user_id, kb_a, kb_b, embedder, objects


def _count(engine, sql: str, params: dict) -> int:
    with engine.connect() as conn:
        return int(conn.execute(text(sql), params).scalar() or 0)


def _fill(engine, objects, kb_id, user_id, embedder, name="手册.txt", days="五天"):
    """传一份文档、入库、问一句，让这个库里各项数据都非空。"""
    from rag.ingest import process_next, submit_upload

    submit_upload(
        engine, objects, kb_id, user_id, name,
        f"第3章 休假\n\n3.1 年假\n\n员工每年年假为{days}。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass


# ------------------------------------------------------------- 权限


def test_a_reader_cannot_delete_the_library(engine):
    """只读没有 kb:delete，删库被拒，库还在。"""
    from db.models import AppUser
    from rag.authz import ROLE_READER, add_member

    client, user_id, kb_a, _kb_b, _e, _o = _workspace(engine, "kbdel-ro")
    try:
        with Session(engine) as session:
            reader = AppUser(name=f"reader-{uuid4().hex[:6]}")
            session.add(reader)
            session.commit()
            reader_id = reader.id
            add_member(session, kb_a, reader_id, ROLE_READER)
            session.commit()

        from fastapi.testclient import TestClient

        from test_api import _login

        as_reader = TestClient(client.app)
        _login(as_reader, engine, reader_id)
        resp = as_reader.request(
            "DELETE", f"/api/knowledge-bases/{kb_a}", params={"confirm": "x"},
        )
        assert resp.status_code in (403, 404), resp.text
        assert _count(engine, "SELECT COUNT(*) FROM knowledge_base WHERE id = :k", {"k": kb_a}) == 1
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


# ------------------------------------------------------------- 确认


def test_deleting_needs_the_library_name_as_confirmation(engine):
    """不传 confirm 或传错时删不掉，库和文档都还在。"""
    client, user_id, kb_a, _kb_b, embedder, objects = _workspace(engine, "kbdel-cf")
    try:
        _fill(engine, objects, kb_a, user_id, embedder)
        before = _count(engine, "SELECT COUNT(*) FROM document WHERE kb_id = :k", {"k": kb_a})
        assert before > 0

        no_confirm = client.request("DELETE", f"/api/knowledge-bases/{kb_a}")
        assert no_confirm.status_code == 400, no_confirm.text
        assert "确认" in no_confirm.text

        wrong = client.request(
            "DELETE", f"/api/knowledge-bases/{kb_a}", params={"confirm": "不存在的库名"},
        )
        assert wrong.status_code == 400, wrong.text

        # 两次都没删掉
        assert _count(engine, "SELECT COUNT(*) FROM knowledge_base WHERE id = :k", {"k": kb_a}) == 1
        assert _count(engine, "SELECT COUNT(*) FROM document WHERE kb_id = :k", {"k": kb_a}) == before
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


def test_a_missing_library_is_404(engine):
    client, user_id, _kb_a, _kb_b, _e, _o = _workspace(engine, "kbdel-404")
    try:
        resp = client.request(
            "DELETE", f"/api/knowledge-bases/{uuid4()}", params={"confirm": "随便"},
        )
        assert resp.status_code == 404, resp.text
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


# ------------------------------------------------------------- 删干净


def test_deleting_removes_every_row_of_that_library(engine):
    """删完之后，属于这个库的每一张表都没有行，别的库一行不少。

    这里不跑真实提问：那会调用模型，而删库测试不该依赖外部服务。
    会话和消息直接用存储层造，覆盖「删库连带删会话」这条。
    """
    client, user_id, kb_a, kb_b, embedder, objects = _workspace(engine, "kbdel-all")
    try:
        _fill(engine, objects, kb_a, user_id, embedder)
        _fill(engine, objects, kb_b, user_id, embedder, name="别的.txt", days="九天")

        # 造一个会话和一条消息，让 chat_session / chat_message 都有数据
        sid = client.post(
            f"/api/knowledge-bases/{kb_a}/sessions", json={"name": "删库前"},
        ).json()["id"]
        from rag.pg_memory import PgMemoryStore

        store = PgMemoryStore(kb_a, user_id, engine)
        store.add_message(sid, "user", "年假有几天")
        store.add_message(sid, "assistant", "员工每年年假为七天。")

        before = {
            "chunk": _count(engine, "SELECT COUNT(*) FROM chunk WHERE kb_id = :k", {"k": kb_a}),
            "session": _count(
                engine, "SELECT COUNT(*) FROM chat_session WHERE kb_id = :k", {"k": kb_a},
            ),
            "message": _count(
                engine,
                "SELECT COUNT(*) FROM chat_message WHERE session_id IN "
                "(SELECT id FROM chat_session WHERE kb_id = :k)",
                {"k": kb_a},
            ),
        }
        assert all(v > 0 for v in before.values()), before

        other_before = _count(engine, "SELECT COUNT(*) FROM chunk WHERE kb_id = :k", {"k": kb_b})
        assert other_before > 0

        with engine.connect() as conn:
            real = conn.execute(
                text("SELECT name FROM knowledge_base WHERE id = :k"), {"k": kb_a},
            ).scalar()
        resp = client.request(
            "DELETE", f"/api/knowledge-bases/{kb_a}", params={"confirm": real},
        )
        assert resp.status_code == 200, resp.text

        checks = {
            "knowledge_base": "SELECT COUNT(*) FROM knowledge_base WHERE id = :k",
            "document": "SELECT COUNT(*) FROM document WHERE kb_id = :k",
            "document_version": "SELECT COUNT(*) FROM document_version WHERE document_id IN "
                                "(SELECT id FROM document WHERE kb_id = :k)",
            "chunk": "SELECT COUNT(*) FROM chunk WHERE kb_id = :k",
            "chat_session": "SELECT COUNT(*) FROM chat_session WHERE kb_id = :k",
            "chat_message": "SELECT COUNT(*) FROM chat_message WHERE session_id IN "
                            "(SELECT id FROM chat_session WHERE kb_id = :k)",
            "query_trace": "SELECT COUNT(*) FROM query_trace WHERE kb_id = :k",
            "kb_role": "SELECT COUNT(*) FROM kb_role WHERE kb_id = :k",
            "kb_member": "SELECT COUNT(*) FROM kb_member WHERE kb_id = :k",
        }
        for table, sql in checks.items():
            assert _count(engine, sql, {"k": kb_a}) == 0, f"{table} 还有残留"

        # 另一个库完好
        assert _count(engine, "SELECT COUNT(*) FROM knowledge_base WHERE id = :k", {"k": kb_b}) == 1
        assert _count(engine, "SELECT COUNT(*) FROM chunk WHERE kb_id = :k", {"k": kb_b}) == other_before
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


# ------------------------------------------------------------- 审计


def test_the_audit_history_survives_but_the_delete_record_is_global(engine):
    """删库之后：这个库的历史审计还在（kb_id 指向已删的库），另有一条 kb_id 为空的删库记录。

    这一条是这次改 `audit_log.kb_id` 为可空的原因。不留这条记录，删库就成了
    唯一没有审计的破坏性操作。
    """
    client, user_id, kb_a, _kb_b, embedder, objects = _workspace(engine, "kbdel-aud")
    try:
        _fill(engine, objects, kb_a, user_id, embedder)

        # 上传本身写了审计，所以删之前应该有
        history_before = _count(
            engine, "SELECT COUNT(*) FROM audit_log WHERE kb_id = :k", {"k": kb_a},
        )
        assert history_before > 0

        with engine.connect() as conn:
            name = conn.execute(
                text("SELECT name FROM knowledge_base WHERE id = :k"), {"k": kb_a},
            ).scalar()

        resp = client.request(
            "DELETE", f"/api/knowledge-bases/{kb_a}", params={"confirm": name},
        )
        assert resp.status_code == 200, resp.text

        # 历史审计还在
        history_after = _count(
            engine, "SELECT COUNT(*) FROM audit_log WHERE kb_id = :k", {"k": kb_a},
        )
        assert history_after == history_before, (
            f"删库把这个库的历史审计一起删了：{history_before} -> {history_after}"
        )

        # 另有一条全局删库记录
        record = _count(
            engine,
            "SELECT COUNT(*) FROM audit_log WHERE kb_id IS NULL "
            "AND action = 'delete' AND object_type = 'knowledge_base' "
            "AND object_id LIKE :pat",
            {"pat": f"%{kb_a}%"},
        )
        assert record == 1, "缺少一条 kb_id 为空的删库审计"
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


# ------------------------------------------------------------- 预览


def test_the_preview_reports_what_will_be_lost(engine):
    """删之前能看到会删掉多少条。"""
    client, user_id, kb_a, _kb_b, embedder, objects = _workspace(engine, "kbdel-pre")
    try:
        _fill(engine, objects, kb_a, user_id, embedder)
        resp = client.get(f"/api/knowledge-bases/{kb_a}/delete-preview")
        assert resp.status_code == 200, resp.text
        counts = resp.json()["counts"]
        assert counts["documents"] >= 1
        assert counts["chunks"] >= 1
        assert set(counts) == {"documents", "chunks", "sessions", "traces"}
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


# ------------------------------------------------------------- 权限目录


def test_the_permission_catalog_lists_kb_delete(engine):
    """权限页要能看到并勾选「删除本库」。"""
    client, user_id, _kb_a, _kb_b, _e, _o = _workspace(engine, "kbdel-cat")
    try:
        catalog = client.get("/api/permissions").json()
        codes = [
            item["code"]
            for group in catalog["library"]
            for item in group["items"]
        ]
        assert "kb:delete" in codes
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


def test_the_admin_role_has_kb_delete(engine):
    """新建库的管理员默认带这个权限，否则没人能删。"""
    client, user_id, kb_a, _kb_b, _e, _o = _workspace(engine, "kbdel-adm")
    try:
        roles = client.get(f"/api/knowledge-bases/{kb_a}/roles").json()
        admin = next(r for r in roles if r["name"] == "管理员")
        assert "kb:delete" in admin["permissions"]
        reader = next(r for r in roles if r["name"] == "只读")
        assert "kb:delete" not in reader["permissions"]
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


# ------------------------------------------------------------- 不变量


def test_four_step_and_limits_are_untouched():
    from config import config

    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
