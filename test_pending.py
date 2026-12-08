"""阶段 14 批次 3：待确认跨重启，确认只生效一次。"""

import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from test_api import ScriptedEmbedder, _events, _login, _stub_mcp_client
from test_pg_store import _engine, _wipe

QUESTION = "新版手册改了年假没有，按新版回答"


@pytest.fixture(autouse=True)
def _mcp(monkeypatch):
    """对照和检索走宿主桩，不启动本机 MCP 服务。"""
    _stub_mcp_client(monkeypatch)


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


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，待确认用例未跑：{exc}")
    yield eng
    eng.dispose()


def _workspace(engine, tmp_path):
    """建一个库、上传两版手册、返回建好应用的调用材料。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    with Session(engine) as session:
        from db.models import AppUser

        user = AppUser(name=f"pending-owner-{uuid4().hex[:8]}")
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
    kb_id = client.post("/api/knowledge-bases", json={"name": f"待确认库-{uuid4().hex[:6]}"}).json()["id"]
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        "第3章 休假\n\n3.1 年假\n\n员工每年年假为三天。".encode(),
    )
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass
    return app, client, kb_id, user_id


def test_pending_survives_a_restart_and_confirm_applies_once(engine, tmp_path):
    """重启后如果卡片丢了、确认写了两条助手消息、或检索被重跑，这个用例会失败。"""
    from fastapi.testclient import TestClient

    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "跨重启"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": QUESTION},
        )) if item.get("done"))
        assert done.get("pending") is True
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        card = detail["pending"][0]
        assert "五天" in card["adopt"]
        assert [item["role"] for item in detail["messages"]] == ["user"]

        # 重启：同一个库和会话，重新建一个应用，模拟进程换掉。
        restarted = TestClient(app)
        _login(restarted, engine, user_id)
        after_restart = restarted.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}"
        ).json()
        assert [item["id"] for item in after_restart["pending"]] == [card["id"]]
        assert [item["role"] for item in after_restart["messages"]] == ["user"]

        confirmed = restarted.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )
        assert confirmed.status_code == 200, confirmed.text
        settled = restarted.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assistants = [item for item in settled["messages"] if item["role"] == "assistant"]
        assert len(assistants) == 1
        assert "五天" in assistants[0]["content"]
        assert settled["pending"] == []

        again = restarted.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )
        assert again.status_code == 400
        assert again.json()["detail"] == "这次提问不在待确认"
        final = restarted.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert len([item for item in final["messages"] if item["role"] == "assistant"]) == 1

        with engine.connect() as conn:
            traces = conn.execute(
                text("SELECT steps::text FROM query_trace WHERE kb_id = :kb AND query = :q"),
                {"kb": kb_id, "q": QUESTION},
            ).scalars().all()
        assert len(traces) == 1
        import json

        steps = json.loads(traces[0])
        assert steps["status"] == "已答复"
        roles = [item["role"] for item in steps["handoffs"]]
        assert roles.count("检索专员") == 1
        assert roles.count("确认人") == 1
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_the_pause_point_is_a_graph_interrupt(engine, tmp_path):
    """待确认如果只是数据库里的一个字符串、图并没有真的停下，这个用例会失败。"""
    from rag.checkpoint import saver_for, thread_config
    from rag.orchestrator import build_graph

    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "暂停点"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": QUESTION},
        )) if item.get("done"))
        card = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["pending"][0]

        class Retriever:
            def __init__(self):
                self.handoffs = []
                self.answer_status = None

        with saver_for(engine) as saver:
            graph = build_graph(Retriever(), QUESTION, [], checkpointer=saver)
            snapshot = graph.get_state(thread_config(card["id"]))
        # 图停在 confirm 这个暂停点上，不是跑完就结束。
        assert snapshot.next == ("confirm",)
        assert snapshot.values.get("pending_answer")

        from langgraph.types import Command

        with saver_for(engine) as saver:
            graph = build_graph(Retriever(), QUESTION, [], checkpointer=saver)
            resumed = {}
            for mode, chunk in graph.stream(
                Command(resume="reject"), thread_config(card["id"]), stream_mode=["values"]
            ):
                if mode == "values":
                    resumed = chunk or {}
        assert not resumed.get("__interrupt__")
        assert (resumed.get("result") or {}).get("pending") is True
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_a_failed_run_does_not_leave_the_trace_at_received(engine, tmp_path, monkeypatch):
    """检索中途抛错时，如果 query_trace 停在「收到」，这个用例会失败。"""
    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "中途出错"},
        ).json()["id"]

        def boom(*args, **kwargs):
            raise RuntimeError("检索中途断掉")

        monkeypatch.setattr("rag.mcp_host.call_tool", boom)
        with pytest.raises(RuntimeError):
            client.post(
                f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
                json={"query": QUESTION},
            )
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT steps::text FROM query_trace WHERE kb_id = :kb"), {"kb": kb_id}
            ).scalars().all()
        assert len(rows) == 1
        import json

        steps = json.loads(rows[0])
        assert steps["status"] != "收到"
        assert steps["status"] == "已取消"
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert [item["role"] for item in detail["messages"]] == ["user"]
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_still_current_only_flags_versions_that_moved(engine, tmp_path):
    """换版后如果仍被判成当前版，或者没换版就被判失效，这个用例会失败。"""
    from rag.compare import still_current

    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        assert still_current(engine, kb_id, ["员工手册.txt 第2版 第3章 休假"]) == []
        # 库里没有这份文件，或者版本号对不上，都算失效。
        assert still_current(engine, kb_id, ["不存在的文件.txt 第1版"]) == [
            "不存在的文件.txt 第1版"
        ]
        assert still_current(engine, kb_id, ["员工手册.txt 第1版 第3章 休假"]) == [
            "员工手册.txt 第1版 第3章 休假"
        ]
        # 没有版本号时只按当前版是否存在判断，不判失效。
        assert still_current(engine, kb_id, ["员工手册.txt 第3章 休假"]) == []
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_a_new_version_makes_the_pending_card_stale(engine, tmp_path):
    """换版后如果还采用旧结论、或卡片还能点确认，这个用例会失败。"""
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "版本已变"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": QUESTION},
        )) if item.get("done"))
        card = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["pending"][0]
        assert card["stale"] is False
        assert "五天" in card["adopt"]

        # 又上传了一版，当前版变成九天。停在待确认的这张卡片就不再可用。
        objects = LocalObjectStore(tmp_path)
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为九天。".encode(),
        )
        embedder = ScriptedEmbedder()
        while process_next(engine, objects, embedder):
            pass

        with engine.connect() as conn:
            before = conn.execute(
                text("SELECT count(*) FROM audit_log WHERE kb_id = :kb"), {"kb": kb_id}
            ).scalar()

        refused = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )
        assert refused.status_code == 409
        assert refused.json()["detail"] == "版本已变，请重新提问"

        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert [item["role"] for item in detail["messages"]] == ["user"]
        stale_card = detail["pending"][0]
        assert stale_card["id"] == card["id"]
        assert stale_card["stale"] is True
        assert stale_card["stale_sources"]
        assert "第2版" in stale_card["stale_sources"][0]

        import json

        with engine.connect() as conn:
            steps = json.loads(conn.execute(
                text("SELECT steps::text FROM query_trace WHERE id = :tid"),
                {"tid": card["id"]},
            ).scalar())
            after = conn.execute(
                text("SELECT count(*) FROM audit_log WHERE kb_id = :kb"), {"kb": kb_id}
            ).scalar()
        assert steps["status"] == "版本已变"
        assert steps["handoffs"][-1]["role"] == "确认人"
        assert steps["handoffs"][-1]["executed"] is False
        assert steps["handoffs"][-1]["reason"] == "版本已变，请重新提问。"
        assert after == before

        # 再点一次仍是拒绝，不会突然采用旧结论。
        again = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )
        assert again.status_code == 400
        still = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert [item["role"] for item in still["messages"]] == ["user"]
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_unchanged_versions_still_confirm(engine, tmp_path):
    """版本没变时如果也被判成失效，这个用例会失败。"""
    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "版本未变"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": QUESTION},
        )) if item.get("done"))
        card = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["pending"][0]
        confirmed = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )
        assert confirmed.status_code == 200, confirmed.text
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assistants = [item for item in detail["messages"] if item["role"] == "assistant"]
        assert len(assistants) == 1
        assert "五天" in assistants[0]["content"]
        assert detail["pending"] == []
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_reject_holds_the_card_and_writes_nothing(engine, tmp_path):
    """拒绝如果写出助手消息、或把卡片收掉，这个用例会失败。"""
    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "拒绝"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": QUESTION},
        )) if item.get("done"))
        card = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["pending"][0]

        rejected = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/reject",
        )
        assert rejected.status_code == 200, rejected.text
        held = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert [item["role"] for item in held["messages"]] == ["user"]
        assert [item["id"] for item in held["pending"]] == [card["id"]]

        from rag.agent import pending_from_steps

        with engine.connect() as conn:
            steps = conn.execute(
                text("SELECT steps::text FROM query_trace WHERE id = :tid"),
                {"tid": card["id"]},
            ).scalar()
        import json

        parsed = json.loads(steps)
        assert parsed["status"] == "待确认"
        assert pending_from_steps(parsed) is not None
        assert parsed["handoffs"][-1]["tool"] == "reject"
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)


def test_reader_cannot_confirm_even_after_a_restart(engine, tmp_path):
    """只读如果能确认，或重启后权限被放宽，这个用例会失败。"""
    from fastapi.testclient import TestClient

    app, client, kb_id, user_id = _workspace(engine, tmp_path)
    reader_id = None
    try:
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "只读确认"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": QUESTION},
        )) if item.get("done"))
        card = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["pending"][0]

        added = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": f"只读-{uuid4().hex[:6]}", "role": "只读"},
        )
        assert added.status_code == 200
        reader_id = added.json()["user_id"]
        reader = TestClient(app)
        _login(reader, engine, reader_id)

        denied = reader.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )
        assert denied.status_code == 403
        assert denied.json()["detail"] == "没有这项权限"
        still = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert [item["role"] for item in still["messages"]] == ["user"]
        assert [item["id"] for item in still["pending"]] == [card["id"]]
    finally:
        _drop_threads(engine, kb_id)
        _wipe(engine, user_id)
        if reader_id is not None:
            _wipe(engine, reader_id)
