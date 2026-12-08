"""核对专员只对照已经交出来的片段。没写失败用例就改实现，这个文件会失去意义。"""

import json

import pytest

from rag.agent import check_citation, complete_tool_call as real_complete_tool_call
from rag.api import agent_answerer


@pytest.fixture(autouse=True)
def _scripted_tool_call(monkeypatch):
    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query}}]

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    from test_api import _stub_mcp_client

    _stub_mcp_client(monkeypatch)


def test_check_passes_when_numbers_codes_and_chapters_are_in_the_fragment():
    """片段里有的数字、编码和章节如果被判成对不上，这个用例会失败。"""
    answer = "编码 PHASE4CODE\n\n参考来源：参数表.docx 第1版 第1章 第1页"
    corpus = "编码 | PHASE4CODE\n参数表.docx 第1版 第1章 第1页"
    ok, unmatched = check_citation(answer, corpus)
    assert ok is True
    assert unmatched == ""


def test_check_rejects_a_number_missing_from_the_fragment():
    """片段里没有的天数如果算通过对齐，这个用例会失败。"""
    ok, unmatched = check_citation("年假是 99 天", "员工每年年假为五天")
    assert ok is False
    assert "99" in unmatched


def test_normal_answer_retries_once_then_hides_the_missing_number(monkeypatch):
    """普通问答对不上时如果不再检索、把错误天数写进答复，或调用了第二次回答模型，这个用例会失败。"""
    payloads = [
        json.dumps([{
            "content": "员工每年年假为五天",
            "metadata": {"source": "员工手册.txt", "version": 2, "chapter": "第3章 年假"},
            "score": 0.9,
            "id": "1",
            "source": "员工手册.txt",
        }]),
        json.dumps([{
            "content": "员工每年年假为五天",
            "metadata": {"source": "员工手册.txt", "version": 2, "chapter": "第3章 年假"},
            "score": 0.9,
            "id": "1",
            "source": "员工手册.txt",
        }]),
    ]
    calls = {"model": 0}

    class Tool:
        name = "rag_retrieve"

        def invoke(self, payload):
            del payload
            return payloads.pop(0)

    class Retriever:
        def __init__(self):
            self.handoffs = []

        def to_tool(self, **kwargs):
            del kwargs
            return Tool()

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        calls["model"] += 1
        yield "年假是 99 天"
        return {"answer": "年假是 99 天", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    retriever = Retriever()
    generated = agent_answerer(retriever, "年假有几天", [])
    pieces = []
    try:
        while True:
            pieces.append(next(generated))
    except StopIteration as stop:
        result = stop.value
    answer = "".join(piece for piece in pieces if isinstance(piece, str))
    assert {"status": "正在检索"} in pieces
    assert all(
        not isinstance(piece, dict) or piece.get("status") in {"正在检索", "正在核对", "未找到", "核对未通过"}
        for piece in pieces
    )
    assert "99" not in answer
    assert "五天" in answer
    assert "知识库片段对不上这句引用" not in answer
    assert calls["model"] == 1
    assert result["not_found"] is False
    roles = [item["role"] for item in retriever.handoffs]
    assert roles == ["协调者", "检索专员", "核对专员", "检索专员", "核对专员"]
    assert retriever.handoffs[2]["tool"] == "check_citation"
    assert "99" in retriever.handoffs[2]["handed"]
    assert retriever.handoffs[4]["handed"] == "通过对齐"
    assert retriever.answer_status == "已答复"


def test_not_found_skips_the_checker():
    """没有命中时如果还去核对或调用回答模型，这个用例会失败。"""

    class Tool:
        name = "rag_retrieve"

        def invoke(self, payload):
            del payload
            return '{"not_found": true, "message": "知识库中未找到与问题相关的内容"}'

    class Retriever:
        def __init__(self):
            self.handoffs = []

        def to_tool(self, **kwargs):
            del kwargs
            return Tool()

    retriever = Retriever()
    generated = agent_answerer(retriever, "没有的规定", [])
    pieces = []
    try:
        while True:
            pieces.append(next(generated))
    except StopIteration as stop:
        result = stop.value
    assert result["not_found"] is True
    assert "未找到" in "".join(piece for piece in pieces if isinstance(piece, str))
    assert {"status": "未找到"} in pieces
    assert all(item["role"] != "核对专员" for item in retriever.handoffs)
    assert retriever.answer_status == "已答复"


def test_tool_call_turns_thinking_off_before_forcing_a_tool(monkeypatch):
    """思考模式还开着时，指定工具名会被接口拒绝，这个用例会失败。"""
    seen = {}

    class Bound:
        def invoke(self, messages):
            del messages
            return type("Reply", (), {"tool_calls": [{"name": "rag_retrieve", "args": {"query": "年假"}}]})()

    class FakeModel:
        def __init__(self, **kwargs):
            seen["kwargs"] = kwargs

        def bind_tools(self, tools, tool_choice=None):
            del tools
            seen["tool_choice"] = tool_choice
            return Bound()

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    calls = real_complete_tool_call("年假有几天", tools=[], tool_choice="rag_retrieve")
    assert seen["kwargs"]["extra_body"]["thinking"]["type"] == "disabled"
    assert seen["tool_choice"] == "rag_retrieve"
    assert calls == [{"name": "rag_retrieve", "arguments": {"query": "年假"}}]
