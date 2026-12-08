"""阶段 16 批次 3：最小权限，工具列表写死。

分五组：
- 常量本身：四个角色各有自己的工具，采购工具不在任何一项里。
- 越权可分辨：多要一个工具时，原因里带角色和允许的工具。
- 校验与列表同源：给模型看的列表和拒绝时的判断来自同一个常量。
- 不写审计：越权尝试不进 audit_log。
- 不动 Gradio：采购模拟仍只在那里。

另有一组端到端：在真实问答路径上让模型多要工具，检查拒绝、原因、状态与 `audit_log`。
"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import config
from rag.agent import (
    REJECTED_BOTH,
    REJECTED_NOT_ALLOWED,
    ROLE_TOOLS,
    coordinate,
    rejected_for_role,
    retrieve_with_model,
    role_tool_names,
)

FOUR_STEP = (20, 10, 0.7, 1200, 3)
FORBIDDEN_TOOLS = (
    "query_material",
    "query_material_price",
    "query_supplier",
    "create_quotation_request",
    "create_purchase_order",
    "list_purchase_orders",
)


# ------------------------------------------------------------ 常量本身


def test_the_four_roles_have_their_own_tools():
    """四个角色各自的工具，写死且互不混淆。"""
    assert role_tool_names("协调者") == ("lookup_knowledge", "skip_lookup")
    assert role_tool_names("检索专员") == ("rag_retrieve",)
    assert role_tool_names("对照专员") == ("compare_points",)
    # 核对专员没有对外工具：它只对齐，不检索。
    assert role_tool_names("核对专员") == ()


def test_no_role_may_use_a_procurement_tool():
    """采购工具不在任何角色的列表里。"""
    for role, names in ROLE_TOOLS.items():
        for forbidden in FORBIDDEN_TOOLS:
            assert forbidden not in names, f"{role} 不该能用 {forbidden}"


def test_unknown_role_gets_no_tools():
    """未知角色宁可全拒，不给默认集合。"""
    assert role_tool_names("新角色") == ()
    assert role_tool_names("") == ()


def test_the_constant_is_a_plain_mapping():
    """常量就是普通字典，不按请求动态生成。"""
    assert isinstance(ROLE_TOOLS, dict)
    assert set(ROLE_TOOLS) == {"协调者", "检索专员", "对照专员", "核对专员"}


# --------------------------------------------------------- 越权可分辨


def test_a_role_asking_for_another_tool_is_reported_with_the_role():
    """越权原因要带角色和允许的工具，复盘里能看出是谁多要了。"""
    reason = rejected_for_role("检索专员", "compare_points")
    assert REJECTED_NOT_ALLOWED in reason
    assert "检索专员" in reason
    assert "rag_retrieve" in reason
    assert "compare_points" in reason


def test_a_role_with_no_tools_says_so():
    reason = rejected_for_role("核对专员", "rag_retrieve")
    assert "核对专员" in reason
    assert "没有工具" in reason


def test_a_procurement_tool_is_rejected_with_the_role():
    reason = rejected_for_role("检索专员", "create_purchase_order")
    assert "create_purchase_order" in reason
    assert "检索专员" in reason


def test_an_empty_tool_name_is_still_explained():
    reason = rejected_for_role("检索专员", "")
    assert "空工具名" in reason


def test_the_role_reasons_differ_between_roles():
    """不同角色的越权原因不该长得一样，否则复盘分不清。"""
    first = rejected_for_role("检索专员", "compare_points")
    second = rejected_for_role("对照专员", "rag_retrieve")
    assert first != second


# ------------------------------------------------------ 校验与列表同源


def test_the_retrieval_path_only_ever_offers_rag_retrieve():
    """给模型的工具列表来自常量，且只有 rag_retrieve。"""
    import inspect

    import rag.agent as module

    source = inspect.getsource(module.retrieve_with_model)
    assert "tool_choice=\"rag_retrieve\"" in source
    assert "rejected_for_role(\"检索专员\"" in source


def test_the_coordinator_tools_come_from_the_constant():
    """分流的工具列表来自 ROLE_TOOLS 的协调者那一项。"""
    import inspect

    import rag.agent as module

    source = inspect.getsource(module.coordinate)
    assert 'role_tool_names("协调者")' in source


def test_coordinator_rejects_a_tool_outside_its_list(monkeypatch):
    """分流多要一个工具时，原因里带角色。"""
    def wrong(query, *, tools, tool_choice):
        del query, tools, tool_choice
        return [{"name": "rag_retrieve", "arguments": {}}]

    monkeypatch.setattr("rag.agent.complete_tool_call", wrong)

    class Box:
        handoffs = []

    box = Box()
    assert coordinate(box, "年假有几天") == "blocked"
    rejected = [item for item in box.handoffs if item.get("executed") is False]
    assert rejected
    assert "协调者" in rejected[-1]["handed"]
    assert "rag_retrieve" in rejected[-1]["handed"]


def test_coordinator_still_refuses_choosing_both(monkeypatch):
    """同时要检索和跳过，仍按「不能同时选择」拒绝，和越权分开。"""
    def both(query, *, tools, tool_choice):
        del query, tools, tool_choice
        return [
            {"name": "lookup_knowledge", "arguments": {}},
            {"name": "skip_lookup", "arguments": {}},
        ]

    monkeypatch.setattr("rag.agent.complete_tool_call", both)

    class Box:
        handoffs = []

    box = Box()
    assert coordinate(box, "年假有几天") == "blocked"
    reasons = [item["handed"] for item in box.handoffs if item.get("executed") is False]
    assert all(item == REJECTED_BOTH for item in reasons)


# ------------------------------------------------------------ 不写审计


class _Tool:
    name = "rag_retrieve"

    def invoke(self, payload):
        del payload
        return json.dumps([{
            "content": "员工每年年假为五天。",
            "metadata": {"source": "员工手册.txt", "version": 2},
            "source": "员工手册.txt",
            "score": 0.9,
            "id": "handbook",
        }], ensure_ascii=False)


class _Retriever:
    def __init__(self):
        self.handoffs = []

    def to_tool(self, **kwargs):
        del kwargs
        return _Tool()


def test_retrieval_rejects_extra_tools_with_the_role(monkeypatch):
    """检索这一步多要工具，原因带检索专员和允许的工具。"""
    def extra(query, *, tools, tool_choice):
        del tools, tool_choice
        return [
            {"name": "create_purchase_order", "arguments": {}},
            {"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}},
        ]

    monkeypatch.setattr("rag.agent.complete_tool_call", extra)

    calls = []

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        del name, kb_id, user_id, scope
        calls.append(arguments)
        return _Tool().invoke(arguments)

    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)

    retriever = _Retriever()
    raw = retrieve_with_model(retriever, "年假有几天")

    rejected = [item for item in retriever.handoffs if item.get("executed") is False]
    assert len(rejected) == 1
    assert "检索专员" in rejected[0]["handed"]
    assert "create_purchase_order" in rejected[0]["handed"]
    # 采购工具没有被执行，合法的检索照常跑。
    assert len(calls) == 1
    assert raw


# --------------------------------------------------- 端到端与审计


def _engine_or_skip():
    from sqlalchemy import text

    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，最小权限用例未跑：{exc}")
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

        user = AppUser(name=f"leastpriv-owner-{uuid4().hex[:8]}")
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
    kb_id = client.post("/api/knowledge-bases", json={"name": "最小权限库"}).json()["id"]
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass
    return client, kb_id, user_id


@pytest.fixture
def stubs(monkeypatch):
    from rag.mcp_host import local_call_tool
    from rag.mcp_server import COMPARE_DESCRIPTION, RAG_DESCRIPTION

    def list_tools():
        return [
            {"name": "rag_retrieve", "description": RAG_DESCRIPTION},
            {"name": "compare_points", "description": COMPARE_DESCRIPTION},
        ]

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


def _audit_count(engine, kb_id):
    from sqlalchemy import text

    with engine.connect() as conn:
        return conn.execute(
            text("SELECT count(*) FROM audit_log WHERE kb_id = :kb"), {"kb": kb_id}
        ).scalar()


def test_a_procurement_attempt_is_rejected_and_not_audited(
    engine, tmp_path, stubs, monkeypatch,
):
    """让模型在检索这一步要采购工具：被拒、原因带角色、审计条数不变。"""
    from test_api import _events
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        def greedy(query, *, tools, tool_choice):
            del tool_choice
            names = [getattr(item, "name", "") for item in tools]
            if "lookup_knowledge" in names:
                return [{"name": "lookup_knowledge", "arguments": {}}]
            return [
                {"name": "create_purchase_order", "arguments": {"item": "纸"}},
                {"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}},
            ]

        monkeypatch.setattr("rag.agent.complete_tool_call", greedy)
        before = _audit_count(engine, kb_id)

        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "越权"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))

        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[0]["steps"]
        # 只挑越权：原因里带 REJECTED_NOT_ALLOWED 的那些。核对未通过也会是
        # executed: false，但它不是越权，不能混进来。
        rejected = [
            item for item in steps["handoffs"]
            if item.get("executed") is False and "允许列表" in str(item.get("handed") or "")
        ]
        assert rejected
        for item in rejected:
            assert "检索专员" in item["handed"]
            assert "create_purchase_order" in item["handed"]
        # 合法的检索仍执行了，答复正常。
        assert any(
            item["role"] == "检索专员" and item.get("executed") is True
            for item in steps["handoffs"]
        )
        # 越权尝试不写审计。
        assert _audit_count(engine, kb_id) == before
    finally:
        _wipe(engine, user_id)


def test_gradio_still_carries_the_procurement_tools():
    """Gradio 的 Agent.tools() 不动：采购模拟仍在那里，冻结。"""
    from rag.agent import Agent

    class FakeRetriever:
        def to_tool(self, **kwargs):
            del kwargs

            class Tool:
                name = "rag_retrieve"

            return Tool()

    agent = Agent(FakeRetriever(), include_sim_tools=True)
    names = [tool.name for tool in agent.tools()]
    assert "rag_retrieve" in names
    # 采购模拟工具仍在（这一批不动它）。
    assert len(names) > 1

    api_only = Agent(FakeRetriever(), include_sim_tools=False)
    assert [tool.name for tool in api_only.tools()] == ["rag_retrieve"]


def test_four_step_is_untouched():
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
