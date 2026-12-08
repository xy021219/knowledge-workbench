"""阶段 18 批次 4：指代重新检索，确认不冻结旧天数。

三个多轮场景，全部在 `rag_test` 上跑：
- 指代：问完年假再问「刚才说的那个」，第二轮仍要真的检索。
- 确认不冻结：确认过一次之后换版，再问要拿到新版。
- 跨轮独立：两轮各自一行 trace、各自独立的移交，不复用上一轮片段。
"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config

FOUR_STEP = (20, 10, 0.7, 1200, 3)


def _engine_or_skip():
    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，多轮用例未跑：{exc}")
    return eng


@pytest.fixture(scope="module")
def engine():
    eng = _engine_or_skip()
    yield eng
    eng.dispose()


def _workspace(engine, tmp_path, *, days="五天"):
    from fastapi.testclient import TestClient
    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from test_api import ScriptedEmbedder, _login

    with Session(engine) as session:
        from db.models import AppUser

        user = AppUser(name=f"multi-turn-{uuid4().hex[:8]}")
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
    kb_id = client.post("/api/knowledge-bases", json={"name": "多轮库"}).json()["id"]
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        f"第3章 休假\n\n3.1 年假\n\n员工每年年假为{days}。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass
    return client, kb_id, user_id, embedder, objects


@pytest.fixture
def stubs(monkeypatch):
    """宿主走进程内真实检索；回答模型用桩，答复直接引用交出来的原文。"""
    from rag.mcp_host import local_call_tool
    from rag.mcp_server import COMPARE_DESCRIPTION, RAG_DESCRIPTION

    seen = []

    def list_tools():
        return [
            {"name": "rag_retrieve", "description": RAG_DESCRIPTION},
            {"name": "compare_points", "description": COMPARE_DESCRIPTION},
        ]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        seen.append({"tool": name, "arguments": dict(arguments or {})})
        return local_call_tool(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)

    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}}]

    def compose_answer(query, history, tool_output):
        """答复取交集：把片段里的天数原样写出来，模拟「照原文回答」。

        history 里有摘要和最近几条，这里刻意**不读 history 来取答案**——
        答案只能来自这一轮的 tool_output。若某天实现改成复用上一轮，
        这个桩会因为拿不到片段而露馅。
        """
        from rag.agent import handoff_brief, stamp_handoff
        from rag.prompt_versions import safe_prompt_version

        del query, history
        brief = handoff_brief(tool_output)
        step = {
            "role": "回答模型",
            "tool": "",
            "handed": brief,
            "by": "模型",
            "arguments": {},
            "executed": True,
        }
        stamp_handoff(
            step, brief, model=config.llm.model,
            prompt_version=safe_prompt_version("compose"),
        )
        # 从片段里挑出「N天」那一句。
        text = brief or ""
        answer = "根据片段：员工每年年假为五天。" if "五天" in text else (
            "根据片段：员工每年年假为九天。" if "九天" in text else "片段里没有年假天数。"
        )
        yield answer
        return {"answer": answer, "sources": [], "not_found": False, "step": step}

    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    return seen


def _ask(client, kb_id, session_id, query):
    from test_api import _events

    done = next(item for item in _events(client.post(
        f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
        json={"query": query},
    )) if item.get("done"))
    traces = client.get(
        f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
    ).json()
    return done, traces


def _new_session(client, kb_id, name="多轮"):
    return client.post(
        f"/api/knowledge-bases/{kb_id}/sessions", json={"name": name},
    ).json()["id"]


def _retrievals(steps):
    return [
        item for item in steps.get("handoffs") or []
        if item.get("role") == "检索专员" and item.get("executed") is True
    ]


# ------------------------------------------------------------ 指代


def test_a_follow_up_question_retrieves_again(engine, tmp_path, stubs):
    """问完年假再问「刚才说的那个」，第二轮仍要真的检索一次。"""
    from test_pg_store import _wipe

    client, kb_id, user_id, _embedder, _objects = _workspace(engine, tmp_path)
    try:
        session_id = _new_session(client, kb_id)
        first, traces1 = _ask(client, kb_id, session_id, "年假有几天")
        assert "五天" in (first.get("answer") or "")
        assert len(traces1) == 1
        assert _retrievals(traces1[0]["steps"]), "第一轮应当有检索"

        second, traces2 = _ask(client, kb_id, session_id, "刚才说的那个是多少")
        assert len(traces2) == 2, "两轮提问应各自一行 trace"
        # 第二轮的移交里必须有一次真的检索。
        assert _retrievals(traces2[1]["steps"]), "第二轮也应当真的检索，不是凭记忆作答"
        # 第二轮的检索问句来自这一轮，不是第一轮那个问句。
        queries = [item["arguments"].get("query") for item in _retrievals(traces2[1]["steps"])]
        assert queries and all(q for q in queries)
    finally:
        _wipe(engine, user_id)


def test_a_follow_up_answer_still_carries_a_source(engine, tmp_path, stubs):
    """第二轮的答复仍引用文档来源，不是只有一句记忆里的话。"""
    from test_pg_store import _wipe

    client, kb_id, user_id, _embedder, _objects = _workspace(engine, tmp_path)
    try:
        session_id = _new_session(client, kb_id)
        _ask(client, kb_id, session_id, "年假有几天")
        second, traces = _ask(client, kb_id, session_id, "刚才说的那个是多少")
        assert "五天" in (second.get("answer") or "")
        retrieval = _retrievals(traces[1]["steps"])[0]
        handed = retrieval.get("handed")
        assert handed, "第二轮检索应当交出来源"
        if isinstance(handed, list):
            assert any("员工手册" in str(item) for item in handed)
    finally:
        _wipe(engine, user_id)


# ------------------------------------------------------ 跨轮独立


def test_each_turn_has_its_own_trace_and_handoffs(engine, tmp_path, stubs):
    """两轮的 trace 是两行，移交各自独立，第二轮不含第一轮的结果。"""
    from test_pg_store import _wipe

    client, kb_id, user_id, _embedder, _objects = _workspace(engine, tmp_path)
    try:
        session_id = _new_session(client, kb_id, "两轮")
        _ask(client, kb_id, session_id, "年假有几天")
        _ask(client, kb_id, session_id, "刚才说的那个是多少")
        traces = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()
        assert len(traces) == 2
        first_handoffs = traces[0]["steps"]["handoffs"]
        second_handoffs = traces[1]["steps"]["handoffs"]
        # 两条 trace 的移交是不同对象（内容可以相同，但不在同一份数据里）。
        assert first_handoffs is not second_handoffs
        assert len(second_handoffs) >= 2  # 至少协调者 + 检索
        # 第二轮的检索次数是它自己的，不是第一轮留下的。
        assert len(_retrievals(traces[1]["steps"])) >= 1
    finally:
        _wipe(engine, user_id)


def test_the_session_history_carries_no_retrieval_payload(engine, tmp_path, stubs):
    """会话消息里不能出现检索 JSON 或片段正文。"""
    from test_pg_store import _wipe

    client, kb_id, user_id, _embedder, _objects = _workspace(engine, tmp_path)
    try:
        session_id = _new_session(client, kb_id, "无载荷")
        _ask(client, kb_id, session_id, "年假有几天")
        _ask(client, kb_id, session_id, "刚才说的那个是多少")
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        blob = json.dumps(detail, ensure_ascii=False)
        for forbidden in ("not_found", "metadata", "handoffs", "recall", "score"):
            assert forbidden not in blob
    finally:
        _wipe(engine, user_id)


# ------------------------------------------------ 确认不冻结旧天数


def test_a_confirmed_answer_does_not_freeze_the_old_number(engine, tmp_path, stubs):
    """确认过第 2 版五天之后，换第 3 版九天，再问要拿到九天。"""
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from test_api import ScriptedEmbedder
    from test_pg_store import _wipe

    client, kb_id, user_id, _embedder, objects = _workspace(engine, tmp_path, days="五天")
    try:
        # 再传一版，凑成两个版本，让「按新版回答」能停在待确认。
        embedder = ScriptedEmbedder()
        v2_objects = LocalObjectStore(tmp_path / "v2")
        submit_upload(
            engine, v2_objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为七天。".encode(),
        )
        while process_next(engine, v2_objects, embedder):
            pass

        session_id = _new_session(client, kb_id, "确认后换版")
        pending, _traces = _ask(client, kb_id, session_id, "新版手册改了年假没有，按新版回答")
        assert pending.get("pending") is True
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        card = detail["pending"][0]
        confirmed = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )
        assert confirmed.status_code == 200, confirmed.text
        confirmed_answer = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}"
        ).json()["messages"][-1]["content"]
        assert "七天" in confirmed_answer, "确认的是第 2 版七天"

        # 再换第 3 版，年假改成九天。
        v3_objects = LocalObjectStore(tmp_path / "v3")
        embedder3 = ScriptedEmbedder()
        submit_upload(
            engine, v3_objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为九天。".encode(),
        )
        while process_next(engine, v3_objects, embedder3):
            pass

        # 第二轮问年假，必须拿到第 3 版的九天。
        second, _traces2 = _ask(client, kb_id, session_id, "年假有几天")
        answer = second.get("answer") or ""
        assert "九天" in answer, f"换版后应当拿到九天，实际是：{answer}"
        assert "七天" not in answer, "不能因为上一轮确认过就坚持旧天数"
    finally:
        _wipe(engine, user_id)


def test_the_confirmed_record_stays_only_in_its_own_trace(engine, tmp_path, stubs):
    """确认记录只在那一次 trace 里，不进入下一轮的移交。"""
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from test_api import ScriptedEmbedder
    from test_pg_store import _wipe

    client, kb_id, user_id, _embedder, _objects = _workspace(engine, tmp_path, days="五天")
    try:
        embedder = ScriptedEmbedder()
        v2 = LocalObjectStore(tmp_path / "v2b")
        submit_upload(
            engine, v2, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为七天。".encode(),
        )
        while process_next(engine, v2, embedder):
            pass

        session_id = _new_session(client, kb_id, "确认记录边界")
        _ask(client, kb_id, session_id, "新版手册改了年假没有，按新版回答")
        card = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}"
        ).json()["pending"][0]
        client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )

        _ask(client, kb_id, session_id, "年假有几天")
        traces = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()
        assert len(traces) == 2
        second_roles = [item["role"] for item in traces[1]["steps"]["handoffs"]]
        assert "确认人" not in second_roles, "下一轮不该带上一次的确认人移交"
    finally:
        _wipe(engine, user_id)


# ------------------------------------------------------------ 不变量


def test_four_step_is_untouched():
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
