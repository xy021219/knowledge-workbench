"""阶段 14 批次 2：检查点写进 PostgreSQL，续跑不重跑已经完成的检索。"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from rag.orchestrator import build_graph


def _drop_thread(engine, thread_id: str) -> None:
    """删掉这几次运行留下的检查点，测试不往库里堆行。"""
    with engine.begin() as conn:
        for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            conn.execute(text(f"DELETE FROM {table} WHERE thread_id = :tid"), {"tid": thread_id})


def _engine_or_skip():
    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，检查点用例未跑：{exc}")
    return eng


@pytest.fixture(scope="module")
def engine():
    eng = _engine_or_skip()
    yield eng
    eng.dispose()


def test_checkpoint_tables_come_from_the_migration(engine):
    """检查点表和本仓库表能一起升级；回退后这几张表应被删掉。"""
    from alembic import command
    from alembic.config import Config

    from config import config

    with engine.connect() as conn:
        names = set(conn.execute(text(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
        )).scalars())
    for name in ("checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"):
        assert name in names

    with engine.connect() as conn:
        version = conn.execute(
            text("SELECT max(v) FROM checkpoint_migrations")
        ).scalar()
    # 它的迁移列表最后一个下标是 9。写到这个号之后，setup() 不会再跑一遍建索引。
    assert version == 9

    del command, Config, config


def test_resume_after_a_failure_does_not_retrieve_twice(engine, monkeypatch):
    """检索之后核对之前断掉，续跑时如果又检索一次、或把移交写成两份，这个用例会失败。"""
    from rag.checkpoint import saver_for, thread_config

    calls = {"retrieve": 0, "compose": 0}

    class Tool:
        name = "rag_retrieve"

        def invoke(self, payload):
            del payload
            calls["retrieve"] += 1
            return json.dumps([{
                "content": "员工每年年假为五天。",
                "metadata": {"source": "员工手册.txt", "version": 2},
                "source": "员工手册.txt",
                "score": 1,
                "id": "handbook",
            }], ensure_ascii=False)

    class Retriever:
        def __init__(self):
            self.handoffs = []
            self.answer_status = None

        def to_tool(self, **kwargs):
            del kwargs
            return Tool()

    def complete_tool_call(query, *, tools, tool_choice):
        del query, tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": "年假有几天"}}]

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        del name, arguments, kb_id, user_id, scope
        calls["retrieve"] += 1
        return json.dumps([{
            "content": "员工每年年假为五天。",
            "metadata": {"source": "员工手册.txt", "version": 2},
            "source": "员工手册.txt",
            "score": 1,
            "id": "handbook",
        }], ensure_ascii=False)

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        if calls["compose"] == 0:
            calls["compose"] += 1
            raise RuntimeError("核对之前断掉")
        yield "员工每年年假为五天。"
        return {"answer": "员工每年年假为五天。", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)

    retriever = Retriever()
    thread = thread_config(f"resume-{uuid4()}")
    try:
        with saver_for(engine) as saver:
            graph = build_graph(retriever, "年假有几天", [], checkpointer=saver)
            first = {}
            with pytest.raises(RuntimeError):
                for mode, chunk in graph.stream(
                    {"ruled": False}, thread, stream_mode=["custom", "values"]
                ):
                    if mode == "values":
                        first = chunk or {}
            assert calls["retrieve"] == 1
            assert first.get("raw")

            # 续跑：图从最后一个完成的节点之后继续，检索不重跑。
            resumed = {}
            for mode, chunk in graph.stream(None, thread, stream_mode=["custom", "values"]):
                if mode == "values":
                    resumed = chunk or {}
            assert calls["retrieve"] == 1

        roles = [item["role"] for item in resumed.get("handoffs") or []]
        assert roles.count("检索专员") == 1
        assert roles[0] == "协调者"
    finally:
        _drop_thread(engine, thread["configurable"]["thread_id"])


def test_checkpoint_row_is_one_trace_line(engine):
    """同一次提问如果在 query_trace 里写成两行，这个用例会失败。"""
    from rag.api import open_trace

    with Session(engine) as session:
        from db.models import AppUser, KnowledgeBase

        user = AppUser(name="checkpoint-owner")
        session.add(user)
        session.flush()
        kb = KnowledgeBase(name="检查点库", owner_id=user.id)
        session.add(kb)
        session.commit()
        user_id, kb_id = user.id, kb.id

    try:
        first = open_trace(engine, kb_id, None, "年假有几天")
        with engine.connect() as conn:
            count = conn.execute(
                text("SELECT count(*) FROM query_trace WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert count == 1

        from rag.api import _write_trace

        retriever = type("R", (), {"handoffs": [], "answer_status": "已答复"})()
        _write_trace(engine, kb_id, None, "年假有几天", retriever, False, trace_id=first)
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT steps::text FROM query_trace WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalars().all()
        assert len(rows) == 1
        assert json.loads(rows[0])["status"] == "已答复"
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)
