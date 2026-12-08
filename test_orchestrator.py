"""阶段 14 批次 1：编排搬进图之后，答复、状态和移交与改动前一致。"""

import json
import os

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import config
from rag.agent import plan_segments
from rag.api import agent_answerer
from test_api import _stub_mcp_client


def _run(retriever, query):
    generated = agent_answerer(retriever, query, [])
    pieces = []
    try:
        while True:
            pieces.append(next(generated))
    except StopIteration as stop:
        result = stop.value or {}
    statuses = [item["status"] for item in pieces if isinstance(item, dict)]
    body = "".join(item for item in pieces if isinstance(item, str))
    roles = [(item.get("role"), item.get("tool")) for item in (retriever.handoffs or [])]
    return {
        "statuses": statuses,
        "body": body,
        "roles": roles,
        "result": result,
        "status": getattr(retriever, "answer_status", None),
    }


def _hit(content, source, **extra):
    meta = {"source": source}
    meta.update(extra)
    return json.dumps([{
        "content": content,
        "metadata": meta,
        "source": source,
        "score": 1,
        "id": source,
    }], ensure_ascii=False)


class _Tool:
    name = "rag_retrieve"

    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.seen = []

    def invoke(self, payload):
        self.seen.append(dict(payload))
        return self.payloads.pop(0)


class _Retriever:
    def __init__(self, payloads):
        self.handoffs = []
        self._tool = _Tool(payloads)

    def to_tool(self, **kwargs):
        del kwargs
        return self._tool


@pytest.fixture(autouse=True)
def _tools(monkeypatch):
    """分流和工具列表用桩，不联网，也不启动 MCP 服务。"""

    def complete_tool_call(query, *, tools, tool_choice):
        del query, tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": "年假有几天"}}]

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    _stub_mcp_client(monkeypatch)


def test_annual_leave_keeps_the_same_answer_and_role_order(monkeypatch):
    """年假的答复或角色顺序变了，这个用例会失败。图仍是协调者、检索专员、核对专员。"""

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        yield "员工每年年假为五天。"
        return {"answer": "员工每年年假为五天。", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    retriever = _Retriever([_hit("员工每年年假为五天。", "员工手册.txt", version=2, chapter="第3章 休假")])
    out = _run(retriever, "年假有几天")
    assert out["statuses"] == ["正在检索", "正在核对"]
    assert "五天" in out["body"]
    assert out["roles"] == [
        ("协调者", "lookup_knowledge"),
        ("检索专员", "rag_retrieve"),
        ("核对专员", "check_citation"),
    ]
    assert out["result"]["not_found"] is False
    assert out["status"] == "已答复"
    assert out["result"]["sources"] == []


def test_not_found_skips_the_checker_and_the_answer_model(monkeypatch):
    """没有命中时若去核对或调用回答模型，这个用例会失败。"""

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        raise AssertionError("没有命中时不该调用回答模型")
        yield ""

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    retriever = _Retriever(['{"not_found": true, "message": "知识库中未找到与问题相关的内容"}'])
    out = _run(retriever, "库里没有的规定")
    assert out["statuses"] == ["正在检索", "未找到"]
    assert out["result"]["not_found"] is True
    assert out["body"] == "知识库中未找到与问题相关的内容"
    assert [role for role, _tool in out["roles"]] == ["协调者", "检索专员"]
    assert out["status"] == "已答复"


def test_skip_lookup_answers_without_retrieving(monkeypatch):
    """闲聊被分到不查知识库时，如果仍去检索，这个用例会失败。"""

    def complete_tool_call(query, *, tools, tool_choice):
        del query, tools, tool_choice
        return [{"name": "skip_lookup", "arguments": {}}]

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    retriever = _Retriever([])
    out = _run(retriever, "今天天气不错")
    assert out["statuses"] == []
    assert out["roles"] == [("协调者", "skip_lookup")]
    assert out["result"]["not_found"] is False
    assert out["status"] == "已答复"


def test_ruled_question_retrieves_without_the_coordinator(monkeypatch):
    """规则命中的问法如果先交给模型分流，这个用例会失败。"""

    def complete_tool_call(query, *, tools, tool_choice):
        del query, tools, tool_choice
        raise AssertionError("规则命中后不该再让模型分流")

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    retriever = _Retriever([_hit("员工每年年假为五天。", "员工手册.txt", version=2)])
    out = _run(retriever, "对照员工手册.txt")
    assert out["statuses"][0] == "正在检索"
    assert [role for role, _tool in out["roles"]][0] == "检索专员"


def test_ruled_questions_still_do_not_split_into_segments():
    """对照和按新版即使写了两份文件名，也不进拆段。"""
    files = ["员工手册.txt", "布告.txt"]
    assert plan_segments("年假有几天", files) == {"segments": [], "truncated": False}
    assert plan_segments("对照员工手册.txt和布告.txt", files) == {"segments": [], "truncated": False}
    assert plan_segments("员工手册.txt和布告.txt，按新版回答", files) == {
        "segments": [],
        "truncated": False,
    }


def test_four_step_parameters_are_unchanged():
    """四步的 K、阈值和 1200 被改过，这个用例会失败。"""
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == (20, 10, 0.7, 1200, 3)


def test_the_graph_is_the_only_product_entry():
    """保留第二套问答入口时，这个用例会失败。"""
    import rag.api as api_module

    assert not hasattr(api_module, "_agent_answer_body")
    from rag.orchestrator import build_graph, run_answer

    assert callable(build_graph)
    assert callable(run_answer)
