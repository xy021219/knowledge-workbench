"""阶段 18：追问里的指代，按会话补齐成能检索的问句。

计划原文（`docs/phase-18/phase-18.md` 批次 4 之前、整个阶段那一节）：
「下一轮说『刚才说的那个』时，从会话里找指代，再按这句重新检索。」

四组：
- 补齐：认出指代、从上一句用户问句取话题、拼成一句。
- 不补：没有指代、没有上一句、上一句没话题、规则问法、超长。
- 只影响检索：四步 K、阈值、预算、`not_found`、上下文 K 都不变。
- 记录：补过的那句写进移交参数，原句仍在 `query_trace.query`。
"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest
from sqlalchemy import text

from config import config
from rag.coref import complete_query, has_pronoun, previous_question, topic_of

FOUR_STEP = (20, 10, 0.7, 1200, 3)


def _history(*contents, role="user"):
    return [{"role": role, "content": item} for item in contents]


# ------------------------------------------------------------- 补齐


def test_the_pronoun_is_recognized():
    for text_ in ("刚才说的那个是多少", "那个呢", "它多少钱", "上面那个", "前面说的那个"):
        assert has_pronoun(text_), f"{text_} 应当认成指代"


def test_a_normal_question_is_not_a_pronoun():
    for text_ in ("年假有几天", "对照员工手册", "按新版回答年假", "参数表里的编码是什么"):
        assert not has_pronoun(text_), f"{text_} 不该认成指代"


def test_the_topic_is_the_head_of_the_previous_question():
    """话题取前半个分句：主语和限定在前面，疑问词在后面。"""
    assert topic_of("年假有几天") == "年假"
    assert topic_of("病假有多少天") == "病假"
    assert topic_of("婚假几天") == "婚假"
    assert topic_of("陪产假怎么算") == "陪产假"


def test_a_pronoun_only_previous_question_gives_no_topic():
    """上一句自己也是指代，取不出话题，不能拿它去补下一句。"""
    assert topic_of("那个呢") == ""
    assert complete_query("刚才说的那个是多少", _history("那个呢")) == "刚才说的那个是多少"


def test_the_completed_question_carries_the_topic_in_front():
    out = complete_query("刚才说的那个是多少", _history("年假有几天"))
    assert out == "年假 刚才说的那个是多少"
    # 原句的每个字都还在，没有替换掉用户问的东西。
    assert "刚才说的那个是多少" in out


def test_the_previous_question_is_the_nearest_user_turn():
    history = _history("婚假几天") + [
        {"role": "assistant", "content": "婚假三天。"},
        {"role": "user", "content": "年假有几天"},
        {"role": "assistant", "content": "五天。"},
    ]
    assert previous_question(history) == "年假有几天"
    assert complete_query("刚才说的那个是多少", history).startswith("年假")


def test_the_summary_line_is_skipped():
    """摘要是 system 角色，不能当成上一句用户问句。"""
    history = [
        {"role": "system", "content": "历史对话摘要：\n用户: 年假有几天"},
        {"role": "user", "content": "病假有几天"},
    ]
    assert previous_question(history) == "病假有几天"


# ------------------------------------------------------------- 不补


def test_no_pronoun_means_no_change():
    for text_ in ("年假有几天", "对照员工手册", "按新版回答年假"):
        assert complete_query(text_, _history("婚假几天")) == text_


def test_no_history_means_no_change():
    assert complete_query("刚才说的那个是多少", []) == "刚才说的那个是多少"
    assert complete_query("刚才说的那个是多少", None) == "刚才说的那个是多少"


def test_a_rule_question_is_never_completed():
    """对照和按新版由规则先命中，改问句会让规则匹配不上。"""
    for text_ in ("对照员工手册，刚才说的那个是多少", "按新版回答刚才说的那个是多少"):
        assert complete_query(text_, _history("年假有几天")) == text_


def test_the_topic_is_not_duplicated():
    """原句里已经带了话题时不再前置一遍。"""
    out = complete_query("年假 刚才说的那个是多少", _history("年假有几天"))
    assert out == "年假 刚才说的那个是多少"


def test_a_too_long_result_falls_back_to_the_original(monkeypatch):
    """补完超过检索问句上限就不补，免得被参数校验当成超长拒掉。"""
    monkeypatch.setattr(config.agent, "query_max_chars", 12)
    out = complete_query("刚才说的那个是多少", _history("员工每年年假为几天"))
    assert out == "刚才说的那个是多少"


def test_empty_query_stays_empty():
    assert complete_query("", _history("年假有几天")) == ""
    assert complete_query("   ", _history("年假有几天")) == ""


# ------------------------------------------- 接进检索路径，只改问句


@pytest.fixture
def host(monkeypatch):
    """宿主桩：记下每次查出去的问句，按问句返回命中。"""

    class Host:
        def __init__(self):
            self.calls = []

        def __call__(self, name, arguments, *, kb_id, user_id, scope):
            del kb_id, user_id, scope
            self.calls.append({"name": name, "query": arguments.get("query")})
            return json.dumps([{
                "content": "员工每年年假为五天。",
                "metadata": {"source": "员工手册.txt", "version": 2},
                "source": "员工手册.txt",
                "score": 0.9,
                "id": "handbook",
            }], ensure_ascii=False)

    box = Host()

    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        # 模型把收到的问句原样交给工具——这里验的是「送进去的是什么」。
        return [{"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}}]

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", box)
    return box


class _Retriever:
    def __init__(self):
        self.handoffs = []

    def to_tool(self, **kwargs):
        del kwargs

        class Tool:
            name = "rag_retrieve"

            def invoke(self, payload):
                return json.dumps([{
                    "content": "员工每年年假为五天。",
                    "metadata": {"source": "员工手册.txt", "version": 2},
                    "source": "员工手册.txt",
                    "score": 0.9,
                    "id": "handbook",
                }], ensure_ascii=False)

        return Tool()


def test_the_retrieval_uses_the_completed_question(host):
    """追问时送进检索的是补齐后的那句，不是原文。"""
    from rag.agent import retrieve_for_question

    retriever = _Retriever()
    retrieve_for_question(retriever, "刚才说的那个是多少", _history("年假有几天"))
    assert host.calls, "应当真的检索了一次"
    assert host.calls[0]["query"] == "年假 刚才说的那个是多少"


def test_the_original_question_reaches_the_handoff_too(host):
    """移交里能同时看到原句和补过的那句，复盘才分得清。"""
    from rag.agent import retrieve_for_question

    retriever = _Retriever()
    retrieve_for_question(retriever, "刚才说的那个是多少", _history("年假有几天"))
    step = next(item for item in retriever.handoffs if item["role"] == "检索专员")
    assert step["arguments"]["coref_from"] == "刚才说的那个是多少"
    assert step["arguments"]["coref"] == "年假 刚才说的那个是多少"


def test_the_record_survives_the_model_rewriting_again(monkeypatch):
    """模型拿到补齐后的问句、又自己收一遍时，补齐的记录仍要留下。

    真实链路就是这样：送进去「年假 刚才说的那个是多少」，模型返回「年假」。
    若记录条件要求「模型给的那句里含原句」，这条记录会丢掉，复盘就看不出来
    这一轮其实补过。
    """
    from rag.agent import retrieve_for_question

    def complete_tool_call(query, *, tools, tool_choice):
        del query, tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        # 模型又收了一次：只留话题。
        return [{"name": "rag_retrieve", "arguments": {"query": "年假", "top_k": 5}}]

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        del name, arguments, kb_id, user_id, scope
        return json.dumps([{
            "content": "员工每年年假为五天。",
            "metadata": {"source": "员工手册.txt", "version": 2},
            "source": "员工手册.txt",
            "score": 0.9,
            "id": "handbook",
        }], ensure_ascii=False)

    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)

    retriever = _Retriever()
    retrieve_for_question(retriever, "刚才说的那个是多少", _history("年假有几天"))
    step = next(item for item in retriever.handoffs if item["role"] == "检索专员")
    assert step["arguments"]["query"] == "年假"
    assert step["arguments"]["coref_from"] == "刚才说的那个是多少"
    assert step["arguments"]["coref"] == "年假 刚才说的那个是多少"


def test_a_first_turn_is_untouched(host):
    """第一轮没有历史，问句原样送进去。"""
    from rag.agent import retrieve_for_question

    retriever = _Retriever()
    retrieve_for_question(retriever, "年假有几天", [])
    assert host.calls[0]["query"] == "年假有几天"
    step = next(item for item in retriever.handoffs if item["role"] == "检索专员")
    assert "coref" not in step["arguments"]


def test_without_the_argument_the_old_signature_still_works(host):
    """`history` 是可选参数，现有调用方不传也能跑。"""
    from rag.agent import retrieve_for_question

    retriever = _Retriever()
    retrieve_for_question(retriever, "年假有几天")
    assert host.calls[0]["query"] == "年假有几天"


# ------------------------------------------------------------ 不变量


def test_four_step_and_limits_are_untouched():
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
    assert config.filter.fallback_top_k == 3
    assert config.agent.segment_limit == 3
    assert config.agent.query_max_chars == 400
    assert config.agent.top_k_max == 5


def test_the_coref_module_does_not_touch_the_pipeline():
    """补齐只产生问句字符串，不碰切词和流水线。"""
    import inspect

    import rag.coref as module

    source = inspect.getsource(module)
    for forbidden in ("Pipeline", "TextSplitter", "recall.top_k", "min_score", "max_tokens"):
        assert forbidden not in source, f"指代补齐不该碰 {forbidden}"


def test_the_variant_switches_stay_off():
    """指代补齐不是变体开关，不受它们控制，也不去打开它们。"""
    assert config.query_variant.enabled is False
    assert config.query_variant.rewrite is False
    assert config.query_variant.multi is False
    assert config.query_variant.step_back is False
