"""阶段 18 批次 2、3：摘要提示词登记版本，降级摘要不再拼原文。

批次 2：把 `summarize_messages` 里的内联提示词提成 `SUMMARY_PROMPT` 常量，
在版本表里登记为第八处。
批次 3：模型不可用时不再拼接完整原文，改成逐条截断并受总长约束。
"""

import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import config
from rag.memory import SUMMARY_PROMPT, summarize_messages
from rag.prompt_versions import (
    PROMPT_DIGESTS,
    PROMPT_VERSIONS,
    _digest,
    describe_versions,
    prompt_version,
    summary_fingerprint,
)

FOUR_STEP = (20, 10, 0.7, 1200, 3)


# ------------------------------------------------- 批次 2：版本登记


def test_the_summary_prompt_is_a_named_constant():
    """内联字符串提成常量，才有地方挂版本号。"""
    assert isinstance(SUMMARY_PROMPT, str)
    assert "压缩成一段简洁的中文摘要" in SUMMARY_PROMPT
    # 占位符仍在，拼装时才填对话。
    assert "{transcript}" in SUMMARY_PROMPT


def test_the_summary_prompt_is_registered():
    assert "summary" in PROMPT_VERSIONS
    assert "summary" in PROMPT_DIGESTS
    assert prompt_version("summary") == f"summary:{PROMPT_VERSIONS['summary']}"


def test_the_summary_digest_matches():
    assert summary_fingerprint() == PROMPT_DIGESTS["summary"]


def test_eight_prompts_are_registered():
    """阶段 17 登记了七处，这一批补上摘要，共八处。"""
    assert len(PROMPT_VERSIONS) == 8
    assert set(PROMPT_VERSIONS) == {
        "compose",
        "knowledge",
        "rag_tool",
        "compare_tool",
        "rerank",
        "summary",
        "generate",
        "agent_sim",
    }
    described = describe_versions()
    assert len(described) == 8
    for name, info in described.items():
        assert info["digest"] == PROMPT_DIGESTS[name]


def test_changing_the_summary_text_without_the_number_is_caught():
    """改摘要提示词不改数字时，指纹会不一致——这就是测试要拦的情形。"""
    changed = SUMMARY_PROMPT + "多一句。"
    assert _digest(changed) != PROMPT_DIGESTS["summary"]


def test_the_summary_version_does_not_enter_the_trace():
    """摘要不写进移交，所以它的版本号不进 trace。

    这不是缺陷：摘要没有对应的 handoff。这一条是明确记录这个事实，
    防止有人以为「版本号没进 trace 就是白登记了」。
    """
    # 产品路径上两处调用点都不包含 summary。
    assert "summary" not in prompt_version("knowledge", "rag_tool")
    assert "summary" not in prompt_version("compose")
    assert "summary" not in prompt_version("rerank")


# ------------------------------------------------- 批次 3：降级摘要


@pytest.fixture
def degraded(monkeypatch):
    """强制走降级分支：把摘要 key 换成占位值。"""
    monkeypatch.setattr(config.summary, "api_key", "sk-your-api-key-here")
    return None


def test_degraded_summary_is_bounded(degraded):
    """模型不可用时，长原文不能被整段搬进摘要。"""
    long_text = "员工每年年假为五天。" * 600  # 约 6000 字
    out = summarize_messages([
        {"role": "user", "content": "年假有几天"},
        {"role": "assistant", "content": long_text},
    ])
    assert len(out) <= config.agent.summary_max_chars + 50
    assert long_text not in out
    assert "…" in out, "被截断的行应当带省略号"


def test_each_line_is_capped(degraded):
    out = summarize_messages([
        {"role": "assistant", "content": "字" * 500},
    ])
    line = next(item for item in out.splitlines() if item.startswith("助手:"))
    body = line[len("助手: "):]
    assert len(body) <= config.agent.summary_line_chars + 1  # +1 是省略号


def test_short_messages_are_not_truncated(degraded):
    """短消息应当原样保留，不该无谓地加省略号。"""
    out = summarize_messages([
        {"role": "user", "content": "年假有几天"},
        {"role": "assistant", "content": "员工每年年假为五天。"},
    ])
    assert "用户: 年假有几天" in out
    assert "助手: 员工每年年假为五天。" in out
    assert "…" not in out


def test_the_total_limit_is_respected(degraded, monkeypatch):
    monkeypatch.setattr(config.agent, "summary_max_chars", 60)
    out = summarize_messages([
        {"role": "user", "content": "一" * 40},
        {"role": "assistant", "content": "二" * 40},
        {"role": "user", "content": "三" * 40},
    ])
    assert len(out) <= 60


def test_the_line_limit_comes_from_config(degraded, monkeypatch):
    monkeypatch.setattr(config.agent, "summary_line_chars", 10)
    out = summarize_messages([{"role": "user", "content": "字" * 200}])
    line = next(item for item in out.splitlines() if item.startswith("用户:"))
    assert len(line[len("用户: "):]) <= 11


def test_zero_means_no_limit(degraded, monkeypatch):
    """上限设成 0 表示不限制，用于排查。"""
    monkeypatch.setattr(config.agent, "summary_line_chars", 0)
    monkeypatch.setattr(config.agent, "summary_max_chars", 0)
    text = "字" * 100
    out = summarize_messages([{"role": "user", "content": text}])
    assert text in out


def test_the_degraded_summary_still_starts_with_the_label(degraded):
    out = summarize_messages([{"role": "user", "content": "年假有几天"}])
    assert out.startswith("历史对话摘要：")


def test_empty_messages_give_empty_summary(degraded):
    assert summarize_messages([]) == ""


def test_whitespace_is_collapsed_in_degraded_lines(degraded):
    out = summarize_messages([{"role": "user", "content": "年假\n\n   有\t几天"}])
    assert "用户: 年假 有 几天" in out


# ------------------------------------------------- 模型可用时不变


def test_the_model_path_is_unchanged(monkeypatch):
    """摘要模型可用时仍返回模型输出，与这一批之前一致。"""
    monkeypatch.setattr(config.summary, "api_key", "sk-real-looking-key")

    class FakeLLM:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def invoke(self, prompt):
            assert "压缩成一段简洁的中文摘要" in prompt
            assert "年假有几天" in prompt

            class Resp:
                content = "用户问年假，助手答五天。"

            return Resp()

    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeLLM)
    out = summarize_messages([
        {"role": "user", "content": "年假有几天"},
        {"role": "assistant", "content": "员工每年年假为五天。"},
    ])
    assert out == "用户问年假，助手答五天。"


# ------------------------------------------------------------ 不变量


def test_four_step_and_existing_limits_are_untouched():
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
    assert config.agent.segment_limit == 3
    assert config.agent.query_max_chars == 400
    assert config.agent.top_k_max == 5


def test_the_new_limits_have_sane_defaults():
    assert config.agent.summary_line_chars == 80
    assert config.agent.summary_max_chars == 400


def test_pg_memory_still_uses_summarize_messages():
    """换常量之后，会话压缩这条路仍然接在同一个函数上。"""
    import inspect

    import rag.pg_memory as pg

    source = inspect.getsource(pg)
    assert "summarize_messages" in source
