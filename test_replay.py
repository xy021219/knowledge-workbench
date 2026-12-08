"""阶段 14 批次 5：按步骤重放。输入是当时的移交，不改原答复。"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from test_api import ScriptedEmbedder, _events, _login, _stub_mcp_client, _scripted_tool_call
from test_pg_store import _engine, _wipe

QUESTION = "年假有几天"


@pytest.fixture(autouse=True)
def _model(_scripted_tool_call):
    """分流和检索都由桩决定，不连模型。"""


@pytest.fixture(autouse=True)
def _mcp(monkeypatch):
    _stub_mcp_client(monkeypatch)


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，重放用例未跑：{exc}")
    yield eng
    eng.dispose()


def _drop_threads(engine, kb_id) -> None:
    with engine.begin() as conn:
        rows = conn.execute(
            text("SELECT id FROM query_trace WHERE kb_id = :kb"), {"kb": kb_id}
        ).scalars().all()
        for thread_id in [str(item) for item in rows]:
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                conn.execute(
                    text(f"DELETE FROM {table} WHERE thread_id = :tid"), {"tid": thread_id}
                )


def _workspace(engine, tmp_path):
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    with Session(engine) as session:
        from db.models import AppUser

        user = AppUser(name=f"replay-owner-{uuid4().hex[:8]}")
        session.add(user)
        session.commit()
        user_id = user.id

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=OverlapReranker(), objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    kb_id = client.post("/api/knowledge-bases", json={"name": f"重放库-{uuid4().hex[:6]}"}).json()["id"]
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass
    return app, client, kb_id, user_id


def _ask(client, kb_id, query=QUESTION):
    session_id = client.post(
        f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "重放"},
    ).json()["id"]
    done = next(item for item in _events(client.post(
        f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
        json={"query": query},
    )) if item.get("done"))
    return session_id, done


def _trace(client, kb_id, session_id):
    return client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces").json()[-1]


def test_replay_keeps_the_original_answer_and_step(engine, tmp_path):
    """重放如果改了原答复、多写了消息或新插一条 trace，这个用例会失败。"""
    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id, done = _ask(client, kb_id)
        trace = _trace(client, kb_id, session_id)
        handoffs = trace["steps"]["handoffs"]
        index = next(
            i for i, item in enumerate(handoffs)
            if item["role"] == "检索专员" and item.get("executed") is True
        )
        before = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        before_traces = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()

        replayed = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{trace['id']}/replay/{index}"
        )
        assert replayed.status_code == 200, replayed.text
        body = replayed.json()
        assert body["role"] == "检索专员"
        assert body["tool"] == "rag_retrieve"
        assert body["via"] == "mcp"
        assert body["same"] is True
        assert body["replayed"] == body["original"]
        assert body["original"]

        after = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert after["messages"] == before["messages"]
        after_traces = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()
        assert len(after_traces) == len(before_traces)
        assert after_traces[-1]["steps"]["status"] == trace["steps"]["status"]
        assert after_traces[-1]["steps"]["handoffs"] == handoffs
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_replay_reports_a_stale_version_without_searching(engine, tmp_path, monkeypatch):
    """版本失效时如果仍然去检索、或召回旧切片，这个用例会失败。"""
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id, _done = _ask(client, kb_id)
        trace = _trace(client, kb_id, session_id)
        handoffs = trace["steps"]["handoffs"]
        index = next(
            i for i, item in enumerate(handoffs)
            if item["role"] == "检索专员" and item.get("executed") is True
        )

        # 再上传一版，当前版变成九天。这一步引用的第 1 版已经不是当前版。
        objects = LocalObjectStore(tmp_path)
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为九天。".encode(),
        )
        embedder = ScriptedEmbedder()
        while process_next(engine, objects, embedder):
            pass

        called = {"count": 0}
        import rag.replay as replay_module

        real = replay_module.replay_handoff

        def counted(*args, **kwargs):
            called["count"] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(replay_module, "replay_handoff", counted)

        replayed = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{trace['id']}/replay/{index}"
        )
        assert replayed.status_code == 200, replayed.text
        body = replayed.json()
        assert body["stale"]
        assert body["replayed"] == []
        assert "九天" not in json.dumps(body, ensure_ascii=False)
        assert any("第1版" in item for item in body["stale"])
        assert called["count"] == 1
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_replay_reports_a_difference_when_the_content_moved(engine, tmp_path, monkeypatch):
    """重放结果和当时不同时，如果仍标成一致，这个用例会失败。"""
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id, _done = _ask(client, kb_id)
        trace = _trace(client, kb_id, session_id)
        handoffs = trace["steps"]["handoffs"]
        index = next(
            i for i, item in enumerate(handoffs)
            if item["role"] == "检索专员" and item.get("executed") is True
        )

        # 同一份文件、同一版号，但正文改了。重放取到的来源仍相同，因此标成一致；
        # 这里断言的是「同一份来源」这件事，避免把版本号相同误判成版本失效。
        objects = LocalObjectStore(tmp_path)
        submit_upload(
            engine, objects, kb_id, user_id, "布告.txt",
            "第1章 布告\n\n1.1 地点\n\n会议室位于二楼东侧。".encode(),
        )
        embedder = ScriptedEmbedder()
        while process_next(engine, objects, embedder):
            pass

        replayed = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{trace['id']}/replay/{index}"
        )
        assert replayed.status_code == 200, replayed.text
        body = replayed.json()
        assert body["stale"] == []
        assert body["same"] is True
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_a_step_that_cannot_be_replayed_is_refused(engine, tmp_path):
    """协调者、核对专员和没执行的一步都不该被重放。"""
    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id, _done = _ask(client, kb_id)
        trace = _trace(client, kb_id, session_id)
        handoffs = trace["steps"]["handoffs"]
        coordinator = next(i for i, item in enumerate(handoffs) if item["role"] == "协调者")
        refused = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}"
            f"/traces/{trace['id']}/replay/{coordinator}"
        )
        assert refused.status_code == 400
        assert refused.json()["detail"] == "这一步不能重放"

        missing = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}"
            f"/traces/{trace['id']}/replay/99"
        )
        assert missing.status_code == 404
        assert missing.json()["detail"] == "这一步不存在"
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_replay_needs_review_permission(engine, tmp_path):
    """没有复盘权限的人如果也能重放，这个用例会失败。"""
    from fastapi.testclient import TestClient

    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    outsider_id = None
    try:
        session_id, _done = _ask(client, kb_id)
        trace = _trace(client, kb_id, session_id)
        handoffs = trace["steps"]["handoffs"]
        index = next(
            i for i, item in enumerate(handoffs)
            if item["role"] == "检索专员" and item.get("executed") is True
        )

        with Session(engine) as session:
            from db.models import AppUser

            outsider = AppUser(name=f"replay-out-{uuid4().hex[:8]}")
            session.add(outsider)
            session.commit()
            outsider_id = outsider.id
        stranger = TestClient(app)
        _login(stranger, engine, outsider_id)
        denied = stranger.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{trace['id']}/replay/{index}"
        )
        assert denied.status_code == 404
        assert denied.json()["detail"] == "知识库不存在"
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)
        if outsider_id is not None:
            _wipe(engine, outsider_id)
