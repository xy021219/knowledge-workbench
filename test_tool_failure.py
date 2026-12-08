"""阶段 16 附带修复：工具内部失败不再让页面停在「正在检索」。

这不是阶段 16 验收标准的一部分，是阶段 15 整阶段验收时发现的问题：
MCP 工具内部执行失败（例如 embedding 接口断连）时，宿主抛的是通用
`RuntimeError`，`agent_answerer` 只捕 `ConnectionError`，异常漏到流里，
前端收不到 done，页面永远停在「正在检索」。

修法：工具内部失败抛 `ToolFailed`，`agent_answerer` 捕获它，给出
`unavailable` 的结果并写一条 `executed: false` 的移交，状态「工具执行失败」。
"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from rag.mcp_host import FAILED_NOTICE, ToolFailed, ToolUnavailable

FOUR_STEP = (20, 10, 0.7, 1200, 3)


# ------------------------------------------------------------ 异常类型


def test_tool_failed_is_not_a_connection_error():
    """两者必须能分开：一个是连不上，一个是连上了但执行出错。"""
    assert issubclass(ToolFailed, RuntimeError)
    assert not issubclass(ToolFailed, ConnectionError)
    assert not issubclass(ToolFailed, ToolUnavailable)


def test_tool_unavailable_is_still_a_connection_error():
    """原有「连不上」的语义不能被改掉。"""
    assert issubclass(ToolUnavailable, ConnectionError)


def test_tool_failed_carries_the_tool_and_reason():
    exc = ToolFailed("rag_retrieve", "Error executing tool rag_retrieve")
    assert exc.tool == "rag_retrieve"
    assert "Error executing tool" in exc.reason
    assert "Error executing tool" in str(exc)


def test_tool_failed_without_a_reason_uses_the_notice():
    exc = ToolFailed("compare_points", "")
    assert str(exc) == FAILED_NOTICE
    assert exc.reason == ""


def test_the_two_notices_are_different():
    assert FAILED_NOTICE != "检索没有执行，工具不可用。"


# --------------------------------------------------------- 宿主抛出


def test_call_tool_raises_tool_failed_when_the_result_is_an_error(monkeypatch):
    """服务返回 is_error 时，宿主抛 ToolFailed，不抛通用 RuntimeError。"""
    import rag.mcp_host as host

    class Result:
        is_error = True
        content = []
        meta = None

    monkeypatch.setattr(host, "_run", lambda fn, *a: Result())
    monkeypatch.setattr(host, "_result_text", lambda result: "Error executing tool rag_retrieve")

    with pytest.raises(ToolFailed) as caught:
        host.call_tool("rag_retrieve", {"query": "x"}, kb_id=None, user_id=None, scope=None)
    assert caught.value.tool == "rag_retrieve"
    assert "Error executing tool" in caught.value.reason


def test_call_tool_still_raises_unavailable_when_the_service_is_down(monkeypatch):
    """服务连不上时仍抛 ToolUnavailable，不被这一批改成 ToolFailed。"""
    import rag.mcp_host as host

    def boom(_fn, *_a):
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(host, "_run", boom)
    with pytest.raises(ToolUnavailable):
        host.call_tool("rag_retrieve", {"query": "x"}, kb_id=None, user_id=None, scope=None)


# ------------------------------------------------------------ 状态记录


def test_mark_tool_failed_writes_an_unexecuted_handoff():
    from rag.agent import mark_tool_failed

    class Box:
        handoffs = []

    box = Box()
    mark_tool_failed(box, tool="rag_retrieve", by="模型", reason="执行失败")
    assert box.answer_status == "工具执行失败"
    assert len(box.handoffs) == 1
    entry = box.handoffs[0]
    assert entry["role"] == "检索专员"
    assert entry["tool"] == "rag_retrieve"
    assert entry["executed"] is False
    assert entry["handed"] == FAILED_NOTICE
    assert entry["reason"] == "工具执行失败"


def test_mark_tool_failed_uses_the_compare_role_for_compare():
    from rag.agent import mark_tool_failed

    class Box:
        handoffs = []

    box = Box()
    mark_tool_failed(box, tool="compare_points", by="规则", reason="")
    assert box.handoffs[0]["role"] == "对照专员"


def test_mark_tool_unavailable_still_says_unavailable():
    """两条路径的状态不同，页面才能分清楚。"""
    from rag.agent import mark_tool_unavailable

    class Box:
        handoffs = []

    box = Box()
    mark_tool_unavailable(box, tool="rag_retrieve", by="模型")
    assert box.answer_status == "工具不可用"
    assert box.handoffs[0]["handed"] != FAILED_NOTICE


# ------------------------------------------------------------ 端到端


def _engine_or_skip():
    from sqlalchemy import text

    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，工具失败用例未跑：{exc}")
    return eng


@pytest.fixture(scope="module")
def engine():
    eng = _engine_or_skip()
    yield eng
    eng.dispose()


def _workspace(engine, tmp_path):
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import Session

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from test_api import ScriptedEmbedder, _login

    with Session(engine) as session:
        from db.models import AppUser

        user = AppUser(name=f"toolfail-owner-{uuid4().hex[:8]}")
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
    kb_id = client.post("/api/knowledge-bases", json={"name": "工具失败库"}).json()["id"]
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass
    return client, kb_id, user_id


@pytest.fixture
def stubs(monkeypatch):
    """分流走桩，宿主用真实进程内检索（这样能真的去查 embedding）。"""
    from rag.mcp_host import local_call_tool
    from rag.mcp_server import RAG_DESCRIPTION

    def list_tools():
        return [{"name": "rag_retrieve", "description": RAG_DESCRIPTION}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        return local_call_tool(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)

    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}}]

    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)


def test_end_to_end_tool_failure_reaches_a_final_state(engine, tmp_path, stubs, monkeypatch):
    """工具内部失败时，这次提问必须有一个明确的结局，不能停在「正在检索」。"""
    from test_api import _events
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        # 让工具内部真的失败：宿主抛 ToolFailed。
        def broken(name, arguments, *, kb_id, user_id, scope):
            del name, arguments, kb_id, user_id, scope
            raise ToolFailed("rag_retrieve", "Error executing tool rag_retrieve")

        monkeypatch.setattr("rag.mcp_host.call_tool", broken)

        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "工具失败"},
        ).json()["id"]
        events = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        ))
        done = next(item for item in events if item.get("done"))

        # 流里有 done，说明没有停在「正在检索」。
        assert done["done"] is True
        assert done.get("unavailable") is True
        assert (done.get("answer") or "") == ""
        assert done.get("pending") is False
        assert done.get("not_found") is False

        # 复盘里有这一行，状态是「工具执行失败」，移交是未执行。
        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[0]["steps"]
        assert steps["status"] == "工具执行失败"
        rejected = [item for item in steps["handoffs"] if item.get("executed") is False]
        assert rejected
        assert rejected[-1]["handed"] == FAILED_NOTICE
        assert rejected[-1]["role"] == "检索专员"

        # 会话里没有助手消息（没写成答复）。
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert [item["role"] for item in detail["messages"]] == ["user"]
    finally:
        _wipe(engine, user_id)


def test_end_to_end_down_service_still_says_unavailable(engine, tmp_path, stubs, monkeypatch):
    """服务连不上那条路仍是「工具不可用」，不被这一批改混。"""
    from test_api import _events
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        def down(name, arguments, *, kb_id, user_id, scope):
            del name, arguments, kb_id, user_id, scope
            raise ToolUnavailable("rag_retrieve")

        monkeypatch.setattr("rag.mcp_host.call_tool", down)

        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "服务不可用"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))
        assert done["done"] is True
        assert done.get("unavailable") is True

        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[0]["steps"]
        assert steps["status"] == "工具不可用"
    finally:
        _wipe(engine, user_id)


def test_end_to_end_normal_question_is_unaffected(engine, tmp_path, stubs):
    """正常情况下答复与改前一致，说明这一批没有改动主路径。"""
    from test_api import _events
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "正常"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))
        assert done.get("unavailable") is not True
        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[0]["steps"]
        assert steps["status"] in {"已答复", "回答模型不可用"}
    finally:
        _wipe(engine, user_id)


def test_four_step_is_untouched_by_the_fix():
    assert (
        config_four_step()
    ) == FOUR_STEP


def config_four_step():
    from config import config

    return (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    )


# --------------------------------------------------- 卡片要能刷新后还在


def test_failed_trace_shows_a_card_after_reload(engine, tmp_path, stubs, monkeypatch):
    """工具执行失败的那次提问，刷新后卡片仍要在，标题写「工具执行失败」。

    修复前这里只认「工具不可用」，失败的提问在刷新后就消失了。
    """
    from test_api import _events
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        def broken(name, arguments, *, kb_id, user_id, scope):
            del name, arguments, kb_id, user_id, scope
            raise ToolFailed("rag_retrieve", "Error executing tool rag_retrieve")

        monkeypatch.setattr("rag.mcp_host.call_tool", broken)

        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "失败卡片"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))

        # 重新读一次会话，相当于刷新页面。
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        cards = detail["unavailable"]
        assert len(cards) == 1
        assert cards[0]["status"] == "工具执行失败"
        assert cards[0]["notice"] == FAILED_NOTICE
        assert cards[0]["query"] == "年假有几天"
    finally:
        _wipe(engine, user_id)


def test_down_service_card_still_says_unavailable(engine, tmp_path, stubs, monkeypatch):
    """连不上那种卡片仍写「工具不可用」，说明也不一样。"""
    from test_api import _events
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        def down(name, arguments, *, kb_id, user_id, scope):
            del name, arguments, kb_id, user_id, scope
            raise ToolUnavailable("rag_retrieve")

        monkeypatch.setattr("rag.mcp_host.call_tool", down)

        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "不可用卡片"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))

        cards = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}"
        ).json()["unavailable"]
        assert len(cards) == 1
        assert cards[0]["status"] == "工具不可用"
        assert cards[0]["notice"] != FAILED_NOTICE
    finally:
        _wipe(engine, user_id)


def test_normal_answer_has_no_unavailable_card(engine, tmp_path, stubs):
    """正常答复不该多出一张失败卡片。"""
    from test_api import _events
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "正常卡片"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert detail["unavailable"] == []
    finally:
        _wipe(engine, user_id)
