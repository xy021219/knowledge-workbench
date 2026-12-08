"""阶段 15 批次 1：变体开关默认全关，关闭时原句是唯一问句。

批次 1 的验收只有一件事：开关不存在时，整条问答链路和阶段 14 一模一样。
所以这里的用例围绕「关闭」建立，而不是围绕「功能」：
- 开关矩阵：总开关与三个分开关的全部组合，关闭时都只给原句。
- 不碰外部：关闭时一次模型都不问，配置里的怪值也不影响结果。
- 入口契约：原句永远第一位、顺序稳定、重复调用结果一致。
- 不变量：四步五项、segment_limit、切词、cite 都没被这一批动过。
"""

import inspect
import os

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import config
from rag.query_variant import (
    RULE_QUERIES,
    rewrite_query,
    step_back_query,
    variant_queries,
)

# 阶段 11 评测里用的问法，加上编码和点名两类。
QUESTIONS = [
    "年假有几天",
    "参数表里的编码是什么",
    "这个错误码怎么处理",
    "食堂补贴有多少",
    "库里没有的规定是什么",
    "新版手册改了年假没有，按新版回答",
    "对照员工手册的两个版本",
    "员工手册.txt和布告.txt的年假",
    "",
    "   ",
]

FOUR_STEP = (20, 10, 0.7, 1200, 3)


@pytest.fixture
def section():
    """借出变体配置，用完还原，避免污染其它用例。"""
    saved = config.query_variant
    config.query_variant = type(saved)()
    yield config.query_variant
    config.query_variant = saved


class _Recorder:
    """模型桩：记下被问了几次、问了什么，并按预设作答。"""

    def __init__(self, answers=None):
        self.prompts = []
        self.answers = list(answers or [])

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.answers:
            return self.answers.pop(0)
        raise AssertionError(f"这次不该问模型：{prompt[:20]}")


# ------------------------------------------------------------ 开关矩阵


def test_new_config_defaults_are_all_off(monkeypatch):
    """新装的配置必须默认全关，否则线上会悄悄多查几次。

    这几个开关可以从环境变量读，所以先把环境清干净再断言默认值。
    """
    for name in (
        "QUERY_VARIANT",
        "QUERY_VARIANT_REWRITE",
        "QUERY_VARIANT_MULTI",
        "QUERY_VARIANT_STEP_BACK",
    ):
        monkeypatch.delenv(name, raising=False)
    fresh = type(config.query_variant)()
    assert fresh.enabled is False
    assert fresh.rewrite is False
    assert fresh.multi is False
    assert fresh.step_back is False
    # 上限和长度是安全护栏，即使被单独打开也不能是 0 或负数。
    assert fresh.multi_limit == 3
    assert fresh.rewrite_max_chars == 60
    assert fresh.step_back_text == ""


def test_the_switches_can_come_from_the_environment(monkeypatch):
    """总开关和三个分开关都能用环境变量打开，方便在页面上验证而不改代码。"""
    monkeypatch.setenv("QUERY_VARIANT", "1")
    monkeypatch.setenv("QUERY_VARIANT_REWRITE", "1")
    monkeypatch.setenv("QUERY_VARIANT_MULTI", "1")
    monkeypatch.setenv("QUERY_VARIANT_STEP_BACK", "0")
    fresh = type(config.query_variant)()
    assert fresh.enabled is True
    assert fresh.rewrite is True
    assert fresh.multi is True
    assert fresh.step_back is False


def test_anything_but_one_means_off(monkeypatch):
    """只有 1 算打开；其它值（包括 true、yes）都当关闭，避免误开。"""
    for value in ("0", "", "true", "yes", "2"):
        monkeypatch.setenv("QUERY_VARIANT", value)
        assert type(config.query_variant)().enabled is False
    monkeypatch.setenv("QUERY_VARIANT", "1")
    assert type(config.query_variant)().enabled is True


def test_the_live_config_is_still_off():
    """仓库里的实际配置没有被测试或调试改开过。"""
    assert config.query_variant.enabled is False


@pytest.mark.parametrize("rewrite", [False, True])
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("step_back", [False, True])
@pytest.mark.parametrize("question", QUESTIONS)
def test_master_off_wins_over_every_branch_combination(
    section, question, rewrite, multi, step_back,
):
    """总开关关闭时，三个分开关的 8 种组合都只给原句，且一次模型都不问。"""
    section.rewrite = rewrite
    section.multi = multi
    section.step_back = step_back
    recorder = _Recorder()
    expected = [] if not question.strip() else [question]
    assert variant_queries(question, model=recorder) == expected
    assert recorder.prompts == []


@pytest.mark.parametrize("question", QUESTIONS)
def test_master_off_ignores_unusual_limits(section, question):
    """关闭时上限设成 0、1、负数都不影响结果。"""
    section.rewrite = True
    section.step_back = True
    expected = [] if not question.strip() else [question]
    for limit in (0, 1, -5, 9999):
        section.multi_limit = limit
        assert variant_queries(question, model=_Recorder()) == expected


def test_master_off_ignores_a_configured_step_back_sentence(section):
    """关闭时配置里写了泛化句也不该用它。"""
    section.step_back = True
    section.step_back_text = "休假制度"
    assert variant_queries("年假有几天", model=_Recorder()) == ["年假有几天"]


# -------------------------------------------------------- 关闭时不碰外部


def test_off_never_calls_the_route_model(section, monkeypatch):
    """关闭时连 route 模型都不该被构造出来。"""

    def boom(_prompt):
        raise AssertionError("关闭时不该走到真实模型")

    monkeypatch.setattr("rag.query_variant._route_model", boom)
    for question in QUESTIONS:
        assert variant_queries(question) == ([] if not question.strip() else [question])


def test_off_does_not_read_the_variant_extras(section):
    """关闭时只读总开关，其余字段即使是坏值也不该让入口抛异常。"""
    section.rewrite = True
    section.step_back = True
    section.multi_limit = "not-a-number"
    section.rewrite_max_chars = None
    section.step_back_text = None
    assert variant_queries("年假有几天", model=_Recorder()) == ["年假有几天"]


def test_rewrite_and_step_back_helpers_are_never_reached_while_off(section, monkeypatch):
    """关闭时改写和退一步这两个函数不该被调用。"""
    calls = []

    def mark(name):
        def inner(query, *, model=None):
            calls.append(name)
            return f"{name}-{query}"

        return inner

    monkeypatch.setattr("rag.query_variant.rewrite_query", mark("rewrite"))
    monkeypatch.setattr("rag.query_variant.step_back_query", mark("step_back"))
    section.rewrite = True
    section.step_back = True
    assert variant_queries("年假有几天", model=_Recorder()) == ["年假有几天"]
    assert calls == []


# -------------------------------------------------------------- 入口契约


@pytest.mark.parametrize("question", [item for item in QUESTIONS if item.strip()])
def test_the_original_question_is_always_first_and_exact(section, question):
    """原句必须原样出现在第一位：不去空格、不改标点、不加任何前后缀。"""
    section.enabled = True
    section.rewrite = True
    section.step_back = True
    result = variant_queries(
        question,
        model=lambda prompt: "改写结果" if "章节标题" in prompt else "泛化结果",
    )
    assert result[0] == question
    assert result.count(question) == 1


def test_off_result_is_stable_across_repeated_calls(section):
    """同一句反复调用，结果必须完全一致，不能因为内部状态漂移。"""
    first = variant_queries("年假有几天", model=_Recorder())
    for _ in range(5):
        assert variant_queries("年假有几天", model=_Recorder()) == first


def test_empty_and_blank_questions_return_nothing(section):
    """空问句不返回任何东西，不编一句空的去检索。"""
    for blank in ("", "   ", "\n\t "):
        assert variant_queries(blank) == []


def test_no_question_is_rewritten_twice_in_one_result(section):
    """改写和泛化撞成同一句时只留一条。"""
    section.enabled = True
    section.rewrite = True
    section.step_back = True
    section.multi_limit = 5
    result = variant_queries("年假有几天", model=lambda _p: "休假制度")
    assert result == ["年假有几天", "休假制度"]


def test_the_cap_keeps_the_original_even_at_one(section):
    """上限为 1 时，留下的必须是原句，不是变体。"""
    section.enabled = True
    section.rewrite = True
    section.step_back = True
    section.multi_limit = 1
    result = variant_queries(
        "年假有几天",
        model=lambda prompt: "年假 天数 规定" if "章节标题" in prompt else "休假制度",
    )
    assert result == ["年假有几天"]


# ------------------------------------------------------------ 规则问法


@pytest.mark.parametrize("mark", RULE_QUERIES)
def test_ruled_questions_are_skipped_while_on(section, mark):
    """「对照」和「按新版回答」即使总开关打开，也只返回原句。"""
    section.enabled = True
    section.rewrite = True
    section.step_back = True
    question = f"{mark}员工手册"
    recorder = _Recorder()
    assert variant_queries(question, model=recorder) == [question]
    assert recorder.prompts == []


def test_ruled_check_covers_a_question_that_only_contains_the_mark():
    """只有标记词、没有其它内容的问句同样跳过。"""
    section = config.query_variant
    saved = config.query_variant
    try:
        config.query_variant = type(saved)()
        config.query_variant.enabled = True
        config.query_variant.rewrite = True
        for mark in RULE_QUERIES:
            assert variant_queries(mark, model=_Recorder()) == [mark]
    finally:
        config.query_variant = saved
    assert section is saved


# ---------------------------------------------------------------- 不变量


def test_four_step_and_segment_limit_are_untouched():
    """批次 1 不该动四步和分段上限。"""
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
    assert config.filter.fallback_top_k == 3
    assert config.agent.segment_limit == 3
    assert config.agent.step_timeout_seconds == 30


def test_the_variant_module_does_not_touch_the_tokenizer_or_pipeline():
    """变体模块不该引入切词或流水线改动。"""
    import rag.query_variant as module

    source = inspect.getsource(module)
    for forbidden in ("jieba", "Pipeline", "tokenize", "rank_bm25"):
        assert forbidden not in source


def test_the_variant_module_adds_no_dependency_beyond_langchain():
    """只允许借现有的 LangChain/OpenAI 客户端，不引入新依赖。"""
    import rag.query_variant as module

    source = inspect.getsource(module)
    for name in ("nltk", "spacy", "openai", "requests", "httpx"):
        # openai 是 langchain-openai 的传递依赖，但变体模块不该直接 import 它。
        assert f"import {name}" not in source
