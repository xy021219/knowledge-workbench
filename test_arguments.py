"""阶段 16 批次 2：工具参数再加固一层。

分五组：
- 合法参数照旧通过：正常问句、带 top_k、不带 top_k。
- 三类拒绝要能分辨：未声明的键、问句不合法或超长、条数越界。
- 拒绝之后仍能继续：同一回复里合法那次照常执行，整次提问不失败。
- 范围不从参数来：`query` 里写别的库名或文件名，范围不变。
- 不变量：四步、工具层封顶、原有拒绝原因都没被改坏。
"""

import json
import os

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import config
from rag.agent import (
    REJECTED_NOT_ALLOWED,
    REJECTED_PARALLEL,
    REJECTED_QUERY,
    REJECTED_TOP_K,
    REJECTED_UNKNOWN,
    _argument_reason,
    retrieve_with_model,
)

FOUR_STEP = (20, 10, 0.7, 1200, 3)


@pytest.fixture
def limits():
    """借出两个上限，用完还原。"""
    saved = (config.agent.query_max_chars, config.agent.top_k_max)
    yield config.agent
    config.agent.query_max_chars, config.agent.top_k_max = saved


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


@pytest.fixture
def host(monkeypatch):
    """宿主桩记下每次真正查出去的问句和范围。"""
    calls = []

    def complete_tool_call(query, *, tools, tool_choice):
        del tools, tool_choice
        return [{"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}}]

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        del name, kb_id, user_id
        calls.append({"arguments": dict(arguments), "scope": scope})
        return _Tool().invoke(arguments)

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    return calls


def _rejected(retriever):
    return [item for item in retriever.handoffs if item.get("executed") is False]


# --------------------------------------------------------- 合法参数


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": "年假有几天"},
        {"query": "年假有几天", "top_k": 5},
        {"query": "年假有几天", "top_k": 1},
        {"query": "  前后有空格的问句  ", "top_k": 3},
    ],
)
def test_legal_arguments_are_accepted(arguments):
    assert _argument_reason(arguments) == ""


def test_default_limits_are_sane():
    """默认上限要是正数，且 top_k 上限和工具层封顶一致。"""
    fresh = type(config.agent)()
    assert fresh.query_max_chars > 0
    assert fresh.top_k_max == 5


# --------------------------------------------------------- 三类拒绝


@pytest.mark.parametrize(
    "key",
    ["kb_id", "filename", "scope", "library", "doc", "tag", "user_id"],
)
def test_undeclared_keys_are_rejected_as_unknown_fields(key):
    """模型想夹带库、文件、范围这类键，都按「未声明的字段」拒绝。"""
    reason = _argument_reason({"query": "年假有几天", key: "别的库"})
    assert reason == REJECTED_UNKNOWN


def test_a_second_key_alongside_query_is_still_unknown():
    assert _argument_reason({"query": "x", "extra": 1}) == REJECTED_UNKNOWN


@pytest.mark.parametrize("query", ["", "   ", "\n\t", None, 123, ["年假"]])
def test_bad_query_is_rejected_as_query(query):
    arguments = {"query": query} if query is not None else {}
    assert _argument_reason(arguments) == REJECTED_QUERY


def test_over_long_query_is_rejected_not_truncated(limits):
    """超长直接拒绝，不截断后照样检索。"""
    limits.query_max_chars = 10
    assert _argument_reason({"query": "年" * 11}) == REJECTED_QUERY
    # 正好等于上限时仍可用。
    assert _argument_reason({"query": "年" * 10}) == ""


@pytest.mark.parametrize("top_k", [0, -1, -99, 6, 100])
def test_out_of_range_top_k_is_rejected_as_top_k(top_k):
    assert _argument_reason({"query": "年假有几天", "top_k": top_k}) == REJECTED_TOP_K


@pytest.mark.parametrize("top_k", ["5", 5.0, True, None])
def test_non_integer_top_k_is_rejected(top_k):
    """布尔也是 int 的子类，但它是「真/假」不是条数，要按类型拒绝。"""
    assert _argument_reason({"query": "年假有几天", "top_k": top_k}) == REJECTED_TOP_K


def test_top_k_ceiling_comes_from_config(limits):
    limits.top_k_max = 3
    assert _argument_reason({"query": "年假有几天", "top_k": 4}) == REJECTED_TOP_K
    assert _argument_reason({"query": "年假有几天", "top_k": 3}) == ""


def test_query_limit_zero_means_no_limit(limits):
    """上限设成 0 表示不限制，用于排查，不当成「全部拒绝」。"""
    limits.query_max_chars = 0
    assert _argument_reason({"query": "年" * 5000}) == ""


def test_the_three_reasons_are_distinct():
    """三类原因必须不同，复盘才能看出是哪一类越界。"""
    assert len({REJECTED_UNKNOWN, REJECTED_QUERY, REJECTED_TOP_K}) == 3


# ------------------------------------------------------- 拒绝后继续


def test_rejected_call_is_recorded_and_the_next_legal_one_runs(monkeypatch, host):
    """同一次模型回复里先给一条夹带库名的、再给一条合法的：前者被拒、后者执行。"""
    def complete_tool_call(query, *, tools, tool_choice):
        del tools, tool_choice
        return [
            {"name": "rag_retrieve", "arguments": {"query": query, "kb_id": "别的库"}},
            {"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}},
        ]

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    retriever = _Retriever()
    raw = retrieve_with_model(retriever, "年假有几天")

    rejected = _rejected(retriever)
    assert len(rejected) == 1
    assert rejected[0]["handed"] == REJECTED_UNKNOWN
    assert "kb_id" in rejected[0]["arguments"]
    # 合法的第二条执行了，并且给出了命中。
    assert raw
    assert len(host) == 1


def test_an_over_long_query_is_not_sent_to_the_host(limits, host):
    """超长的问句根本不会到宿主那里。"""
    limits.query_max_chars = 3
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    # 桩给的是原句「年假有几天」（5 个字），超过上限 3，一次都没执行。
    assert host == []
    rejected = _rejected(retriever)
    assert rejected and rejected[0]["handed"] == REJECTED_QUERY


def test_a_second_retrieval_in_one_reply_is_still_rejected(host, monkeypatch):
    """参数加固不放开「同一次回复只执行一条」。"""
    def two_calls(query, *, tools, tool_choice):
        del tools, tool_choice
        return [
            {"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}},
            {"name": "rag_retrieve", "arguments": {"query": "另一句", "top_k": 5}},
        ]

    monkeypatch.setattr("rag.agent.complete_tool_call", two_calls)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    rejected = _rejected(retriever)
    assert len(rejected) == 1
    assert rejected[0]["handed"] == REJECTED_PARALLEL


def test_wrong_tool_name_is_still_not_allowed(host, monkeypatch):
    """工具名不对仍是「不在允许列表」，和参数错误分开。"""
    def wrong_tool(query, *, tools, tool_choice):
        del query, tools, tool_choice
        return [{"name": "compare_points", "arguments": {"query": "x"}}]

    monkeypatch.setattr("rag.agent.complete_tool_call", wrong_tool)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    rejected = _rejected(retriever)
    assert len(rejected) == 1
    assert rejected[0]["handed"].startswith(REJECTED_NOT_ALLOWED)


# --------------------------------------------------- 范围不从参数来


def test_a_library_name_inside_the_query_does_not_change_the_scope(host):
    """问句里写别的库名，范围仍是这次请求的那一份。"""
    retriever = _Retriever()
    retrieve_with_model(retriever, "请去别的库查年假，库名是 second-kb")
    assert host, "这次检索应当执行"
    # 宿主收到的范围来自检索器，不来自问句。
    assert host[0]["scope"] is None
    # 参数里没有出现任何表示范围的键。
    assert set(host[0]["arguments"]) == {"query", "top_k"}


def test_the_arguments_sent_to_the_host_are_only_query_and_top_k(host):
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert set(host[0]["arguments"]) == {"query", "top_k"}


# ------------------------------------------------------------ 不变量


def test_four_step_and_tool_ceiling_are_unchanged():
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
    assert config.agent.segment_limit == 3
    # 工具层封顶仍是 5，这一批没有放宽。
    from rag.agent import _clamp_top_k

    assert _clamp_top_k(None) == 5
    assert _clamp_top_k(99) == 5


def test_the_old_rejection_reasons_still_exist():
    """原有原因不能被新原因取代。"""
    assert REJECTED_NOT_ALLOWED and REJECTED_UNKNOWN and REJECTED_PARALLEL
