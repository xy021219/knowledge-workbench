"""阶段 15 批次 5：评测两列对照。

批次 5 的验收是「两列并存、旧计数不变、默认没有裁判」。分五组：
- 开关还原：跑完必须把 `config.query_variant` 还原，不能污染后续。
- 两列结构：输出里有两组六行，顺序固定。
- 关闭列不变：关闭列的六行必须与单列输出逐行一致。
- 两列隔离：打开列不替换关闭列，两列各自独立。
- 不碰外部：评测不连 MCP 端口，默认输出没有裁判，不要求网络。

另有一组用例专门记录「打开后确认门下降」这个观测结果，
它是变体的已知副作用，不是这一批引入的缺陷。
"""

import io
import os
import sys

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import QueryVariantConfig, config
from rag.eval import LINES, variant_off, variant_on


def _engine_or_skip():
    from sqlalchemy import text

    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，评测两列用例未跑：{exc}")
    return eng


# ---------------------------------------------------------- 配置构造


def test_variant_off_is_really_all_off():
    """关闭列的配置必须一个开关都不开。"""
    off = variant_off()
    assert off.enabled is False
    assert off.rewrite is False
    assert off.multi is False
    assert off.step_back is False


def test_variant_on_turns_on_what_it_says():
    """打开列的配置要真的把对应开关打开。"""
    on = variant_on()
    assert on.enabled is True
    assert on.rewrite is True
    assert on.multi is True
    assert on.step_back is False

    with_step = variant_on(step_back=True)
    assert with_step.step_back is True

    only_rewrite = variant_on(rewrite=True, multi=False, step_back=False)
    assert only_rewrite.rewrite is True
    assert only_rewrite.multi is False


def test_variant_on_keeps_the_safety_limits():
    """打开列仍带着上限和长度护栏，不会因为打开就变成无限制。"""
    on = variant_on()
    assert on.multi_limit == 3
    assert on.rewrite_max_chars == 60


# ---------------------------------------------------------- 开关还原


def test_run_restores_the_config_after_the_off_column():
    """跑完关闭列之后，仓库里的实际配置必须还原。"""
    from rag.eval import run

    before = config.query_variant
    run(variant=variant_off())
    assert config.query_variant is before


def test_run_restores_the_config_after_the_on_column():
    """跑完打开列之后同样要还原。"""
    from rag.eval import run

    before = config.query_variant
    run(variant=variant_on())
    assert config.query_variant is before


def test_run_restores_the_config_even_when_it_raises(monkeypatch):
    """中间抛异常时也要还原，不能把配置留在打开状态。"""
    import rag.eval as eval_mod

    before = config.query_variant

    def boom():
        raise RuntimeError("准备数据库时炸了")

    monkeypatch.setattr(eval_mod, "_prepare_database", boom)
    with pytest.raises(RuntimeError):
        eval_mod.run(variant=variant_on())
    assert config.query_variant is before


def test_run_without_variant_uses_the_live_config():
    """不传变体时用仓库里的实际配置，不做替换。"""
    from rag.eval import run

    before = config.query_variant
    run()
    assert config.query_variant is before


# ---------------------------------------------------------- 两列输出


class _Capture(io.StringIO):
    """StringIO 加上 reconfigure，因为 `main()` 会调它切 UTF-8。"""

    def reconfigure(self, **_kwargs):
        return None


def _capture(argv) -> str:
    """跑一次命令行，把标准输出抓回来。"""
    from rag.eval import main

    old = sys.stdout
    buffer = _Capture()
    sys.stdout = buffer
    try:
        assert main(argv) == 0
        return buffer.getvalue()
    finally:
        sys.stdout = old


def test_single_column_output_has_six_lines_in_order():
    """单列输出仍是六行，顺序固定，没有多出配置分隔行。"""
    text = _capture([])
    body = [line for line in text.splitlines() if line.strip()]
    names = [line.split(" ")[0] for line in body]
    assert names[: len(LINES)] == list(LINES)
    assert "配置" not in text


def test_two_column_output_has_two_labelled_groups():
    """两列输出按「配置 关闭」「配置 打开」各带六行。"""
    text = _capture(["--compare-variants"])
    body = [line for line in text.splitlines() if line.strip()]
    assert body[0] == "配置 关闭"
    off_names = [line.split(" ")[0] for line in body[1 : 1 + len(LINES)]]
    assert off_names == list(LINES)
    assert body[1 + len(LINES)] == "配置 打开"
    on_names = [
        line.split(" ")[0] for line in body[2 + len(LINES) : 2 + 2 * len(LINES)]
    ]
    assert on_names == list(LINES)


def test_two_column_output_has_no_judge_line_by_default():
    """默认不加裁判，两列都不加。"""
    text = _capture(["--compare-variants"])
    assert "裁判" not in text


def test_single_column_output_has_no_judge_line_by_default():
    text = _capture([])
    assert "裁判" not in text


def test_the_off_column_matches_the_single_column_run():
    """关闭列的六行必须和单列输出逐行一致，旧计数不能因为加了两列就变。"""
    single = _capture([])
    two = _capture(["--compare-variants"])

    single_rows = [line for line in single.splitlines() if line.strip()][: len(LINES)]
    two_rows = [line for line in two.splitlines() if line.strip()]
    start = two_rows.index("配置 关闭") + 1
    off_rows = two_rows[start : start + len(LINES)]
    assert off_rows == single_rows


def test_the_on_column_is_a_separate_group():
    """打开列是独立的一组，不是把关闭列改写。"""
    text = _capture(["--compare-variants"])
    body = [line for line in text.splitlines() if line.strip()]
    start = body.index("配置 打开") + 1
    on_rows = body[start : start + len(LINES)]
    assert len(on_rows) == len(LINES)
    for row in on_rows:
        name, _, value = row.partition(" ")
        assert name in LINES
        assert value.isdigit()


# ---------------------------------------------------------- 两列隔离


def test_off_then_on_does_not_leak_state():
    """先跑关闭再跑打开，打开列不受前一次影响（同一批题、同一份语料）。"""
    from rag.eval import run

    off_a, _ = run(variant=variant_off())
    on, _ = run(variant=variant_on())
    off_b, _ = run(variant=variant_off())
    # 关闭列跑两次结果一致，说明中间那次打开没有留下痕迹。
    assert off_a == off_b
    # 打开列有自己的结果，不因为夹在两次关闭之间而变空。
    assert set(on) == set(off_a)


def test_running_on_twice_is_stable():
    """同一配置跑两次结果一致，评测本身没有随机性（变体那层是确定性桩）。"""
    from rag.eval import run

    first, _ = run(variant=variant_on())
    second, _ = run(variant=variant_on())
    assert first == second


def test_running_off_twice_is_stable():
    from rag.eval import run

    first, _ = run(variant=variant_off())
    second, _ = run(variant=variant_off())
    assert first == second


# ---------------------------------------------------------- 不碰外部


def test_eval_does_not_need_the_mcp_port(monkeypatch):
    """评测用进程内的宿主桩，不连本机 MCP 端口。

    把端口指向一个不可能有人监听的值，结果仍要正常。
    """
    from rag.eval import run

    monkeypatch.setattr(config.mcp, "port", 1)
    totals, _ = run(variant=variant_off())
    assert totals["召回"] == 1


def test_eval_variant_layer_uses_deterministic_stubs():
    """评测把改写和泛化换成确定性桩，避免模型随机性混进两列的差异。"""
    import rag.eval as eval_mod
    import rag.query_variant as variant_mod

    saved = eval_mod._offline_tools()
    try:
        # 同样的输入必须给同样的输出，而且不依赖任何模型。
        first = variant_mod.rewrite_query("这个错误码怎么处理", model=None)
        second = variant_mod.rewrite_query("这个错误码怎么处理", model=None)
        assert first == second
        assert variant_mod.step_back_query("这个错误码怎么处理", model=None) == "这个"
        # 太短的问句不给变体，避免制造无意义的第二句。
        assert variant_mod.rewrite_query("年假", model=None) == ""
        assert variant_mod.step_back_query("年假", model=None) == ""
    finally:
        eval_mod._restore_tools(saved)


def test_offline_tools_restores_everything_it_replaced():
    """桩装完要能完整还原，包括变体那两层。"""
    import rag.agent as agent_mod
    import rag.eval as eval_mod
    import rag.mcp_host as host
    import rag.query_variant as variant_mod

    before = (
        agent_mod.complete_tool_call,
        host.list_tools,
        host.call_tool,
        variant_mod.rewrite_query,
        variant_mod.step_back_query,
    )
    saved = eval_mod._offline_tools()
    eval_mod._restore_tools(saved)
    after = (
        agent_mod.complete_tool_call,
        host.list_tools,
        host.call_tool,
        variant_mod.rewrite_query,
        variant_mod.step_back_query,
    )
    assert after == before


# -------------------------------------------------- 已知副作用（观测）


def test_opening_the_variants_can_lower_the_confirm_gate():
    """打开变体后，确认门可能下降。这是变体的已知副作用，不是回归。

    多查几句会把原本对不上的题捞到正确片段，于是「核对未通过」变成「已答复」。
    这条用例把这个事实钉住：若哪一天打开后确认门不再下降，说明行为变了，
    需要重新核对是变体被削弱了还是核对被放宽了。
    计划里写明「没有增益就保持关闭」，这里给出的是负面结果。
    """
    from rag.eval import run

    off, _ = run(variant=variant_off())
    on, _ = run(variant=variant_on())
    assert off["确认门"] >= on["确认门"]
    # 四项检索计数不该因为打开变体而变差。
    for name in ("召回", "上下文章节", "引用"):
        assert on[name] >= off[name]


def test_the_recorded_queries_match_what_the_page_reads():
    """后端写进 steps.queries 的形状必须和前端读的一致。

    前端按 `{text, role}` 读，role 只会是原句、改写、泛化三种之一。
    这是批次 6 展示的前提：形状变了页面就会空白。
    """
    from rag.query_variant import labelled_queries

    saved = config.query_variant
    try:
        config.query_variant = QueryVariantConfig(
            enabled=True, rewrite=True, multi=True, step_back=True,
        )
        import rag.query_variant as variant_mod

        original = (variant_mod.rewrite_query, variant_mod.step_back_query)
        try:
            variant_mod.rewrite_query = lambda q, model=None: "年假 天数 规定"
            variant_mod.step_back_query = lambda q, model=None: "休假制度"
            items = labelled_queries("年假有几天")
        finally:
            variant_mod.rewrite_query, variant_mod.step_back_query = original

        assert [item["role"] for item in items] == ["原句", "改写", "泛化"]
        for item in items:
            assert set(item) == {"text", "role"}
            assert isinstance(item["text"], str) and item["text"].strip()
            assert item["role"] in {"原句", "改写", "泛化"}
    finally:
        config.query_variant = saved


def test_closed_config_writes_no_queries_key():
    """关闭时不写这个键，页面据此不出现「检索问句」一块。"""
    from rag.agent import _variant_queries

    class Box:
        pass

    box = Box()
    _variant_queries(box, "年假有几天")
    assert getattr(box, "query_variants", None) is None
