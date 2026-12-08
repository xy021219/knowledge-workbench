"""阶段 18 批次 1：摘要只压对话，不碰切片。

这一批不改代码，只把「摘要只含对话」这件事钉住。测四件事：

1. `chat_summary` 的内容只来自 `chat_message`，`query_trace` 里的片段一个字都不进去。
2. `trim_session` 之后，被删掉的旧消息进了摘要，最近 keep 条仍在表里。
3. `get_context_messages` 返回「摘要 + 最近 keep 条」，摘要在前、原文在后。
4. 反例：手工往会话消息里塞一段检索结果形态的长文本，摘要会带上它 ——
   这说明**防线在「片段不写进会话」那一层**，摘要本身不过滤。

第 4 条不是要改摘要去过滤，是标明责任边界。摘要只做长度约束（批次 3），
内容上不做甄别；真出现片段，那是上游把片段写进了会话。
"""

import json
import os
import time
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from config import config

FOUR_STEP = (20, 10, 0.7, 1200, 3)
CONTEXT_KEEP = 5

# 检索片段独有的标记。真实切片的正文里不会出现这种形状的串。
TRACE_MARKER = "QT-FRAG-77F3"
# 反例里模拟「有人把片段写进会话」时用的标记。
STUFFED_MARKER = "CHUNK-RAW-9911"


@pytest.fixture(scope="module")
def engine():
    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，摘要边界用例未跑：{exc}")
    yield eng
    eng.dispose()


@pytest.fixture
def degraded(monkeypatch):
    """强制走降级摘要：结果完全由本文件写入的消息决定，不经模型。"""
    monkeypatch.setattr(config.summary, "api_key", "sk-your-api-key-here")
    return None


@pytest.fixture
def workspace(engine):
    """一个库、一个用户、一个会话，外加一行带片段标记的 trace。"""
    from rag.pg_memory import PgMemoryStore
    from test_pg_store import _seed, _wipe

    user_id, kb_a, _kb_b = _seed(engine, "summary-scope")
    store = PgMemoryStore(kb_a, user_id, engine)
    session_id = store.create_session("摘要边界")
    from db.models import QueryTrace

    with Session(engine) as session:
        session.add(QueryTrace(
            kb_id=kb_a,
            session_id=session_id,
            query="年假有几天",
            steps={
                "handoffs": [{
                    "role": "检索专员",
                    "handed": [{"content": f"员工每年年假为五天。[{TRACE_MARKER}]"}],
                    "executed": True,
                }],
                "recall": [{"content": f"参数表里的片段 [{TRACE_MARKER}]"}],
            },
        ))
        session.commit()
    try:
        yield store, session_id, kb_a, user_id
    finally:
        _wipe(engine, user_id)


def _add(store, session_id, pairs):
    """逐条写入并留出时间差，让 created_at 的顺序确定。"""
    for role, content in pairs:
        store.add_message(session_id, role, content)
        time.sleep(0.005)


def _summary(engine, session_id) -> str:
    from uuid import UUID

    from db.models import ChatSummary

    with Session(engine) as session:
        row = session.get(ChatSummary, UUID(str(session_id)))
        return (row.content if row else "") or ""


def _message_contents(store, session_id):
    return [item["content"] for item in store.get_session_messages(session_id)]


# ------------------------------------------------- 1. 只来自对话


def test_the_summary_takes_nothing_from_the_trace(engine, workspace, degraded):
    """会话里那行 trace 带着片段标记，消息里没有——摘要里也不能有。"""
    store, session_id, _kb_id, _user_id = workspace

    # 先确认那行 trace 确实带着标记，否则这条用例是空的。
    from uuid import UUID

    from db.models import QueryTrace

    with Session(engine) as session:
        steps = session.execute(
            select(QueryTrace.steps).where(QueryTrace.session_id == UUID(str(session_id)))
        ).scalars().all()
    assert steps and TRACE_MARKER in json.dumps(steps, ensure_ascii=False)

    _add(store, session_id, [
        ("user", "年假有几天"),
        ("assistant", "员工每年年假为五天。"),
        ("user", "那病假呢"),
        ("assistant", "病假按工龄计算。"),
        ("user", "婚假几天"),
        ("assistant", "婚假三天。"),
        ("user", "产假呢"),
        ("assistant", "产假按当地规定。"),
    ])
    store.trim_session(session_id, keep=CONTEXT_KEEP)

    summary = _summary(engine, session_id)
    assert summary, "压缩之后应当有摘要"
    assert TRACE_MARKER not in summary, (
        "摘要里出现只有 trace 才有的片段标记，说明摘要读了 query_trace"
    )


def test_the_summary_reads_prose_not_trace_json(engine, workspace, degraded):
    """摘要的形状是聊天记录，不是 trace 的 JSON 字段。"""
    store, session_id, _kb_id, _user_id = workspace

    _add(store, session_id, [
        ("user", "年假有几天"),
        ("assistant", "员工每年年假为五天。"),
        ("user", "那病假呢"),
        ("assistant", "病假按工龄计算。"),
        ("user", "婚假几天"),
        ("assistant", "婚假三天。"),
        ("user", "产假呢"),
        ("assistant", "产假按当地规定。"),
    ])
    store.trim_session(session_id, keep=CONTEXT_KEEP)

    summary = _summary(engine, session_id)
    assert summary
    # 内容是对话里说过的。
    assert "年假" in summary
    # trace 的结构性字段名一个都不该出现。
    for field in ("not_found", "handoffs", "recall", "metadata", "score"):
        assert field not in summary, f"摘要里出现了 trace 的字段名 {field}"


# --------------------------------------- 2. trim 之后谁进摘要谁留下


def test_trim_puts_the_old_messages_into_the_summary(engine, workspace, degraded):
    """被删掉的旧消息进了摘要，最近 keep 条仍在表里。"""
    store, session_id, _kb_id, _user_id = workspace

    _add(store, session_id, [
        ("user", "OLD-1 年假有几天"),
        ("assistant", "OLD-2 员工每年年假为五天。"),
        ("user", "KEEP-1 那病假呢"),
        ("assistant", "KEEP-2 病假按工龄计算。"),
        ("user", "KEEP-3 婚假几天"),
        ("assistant", "KEEP-4 婚假三天。"),
        ("user", "KEEP-5 产假呢"),
    ])
    store.trim_session(session_id, keep=CONTEXT_KEEP)

    kept = _message_contents(store, session_id)
    assert len(kept) == CONTEXT_KEEP, "表里应只剩最近 keep 条"
    assert kept[0].startswith("KEEP-1")
    assert kept[-1].startswith("KEEP-5")
    assert not any(item.startswith("OLD-") for item in kept)

    summary = _summary(engine, session_id)
    assert "OLD-1" in summary or "年假" in summary, "旧消息的内容应当进了摘要"
    assert "KEEP-5" not in summary, "还留在表里的消息不该被压进摘要"

    # 再次压缩会把旧摘要继承下来，不是覆盖。
    store.add_message(session_id, "assistant", "KEEP-6 产假按当地规定。")
    time.sleep(0.005)
    store.add_message(session_id, "user", "KEEP-7 陪产假呢")
    store.trim_session(session_id, keep=CONTEXT_KEEP)
    again = _summary(engine, session_id)
    assert "历史摘要" in again or "年假" in again, "二次压缩应继承旧摘要"


def test_trim_does_nothing_when_the_count_fits(engine, workspace, degraded):
    """条数没超过 keep 时不该生成摘要，避免无谓的模型调用。"""
    store, session_id, _kb_id, _user_id = workspace

    _add(store, session_id, [
        ("user", "年假有几天"),
        ("assistant", "员工每年年假为五天。"),
    ])
    store.trim_session(session_id, keep=CONTEXT_KEEP)

    assert _summary(engine, session_id) == ""
    assert len(_message_contents(store, session_id)) == 2


# -------------------------------------------- 3. 上下文的组装顺序


def test_the_context_is_summary_first_then_recent(engine, workspace, degraded):
    """摘要在前、原文在后，原文是最近 keep 条且按时间正序。"""
    store, session_id, _kb_id, _user_id = workspace

    _add(store, session_id, [
        ("user", "OLD-A 年假有几天"),
        ("assistant", "OLD-B 员工每年年假为五天。"),
        ("user", "KEEP-1 那病假呢"),
        ("assistant", "KEEP-2 病假按工龄计算。"),
        ("user", "KEEP-3 婚假几天"),
        ("assistant", "KEEP-4 婚假三天。"),
        ("user", "KEEP-5 产假呢"),
    ])
    store.trim_session(session_id, keep=CONTEXT_KEEP)

    ctx = store.get_context_messages(session_id, keep=CONTEXT_KEEP)
    assert ctx[0]["role"] == "system"
    assert ctx[0]["content"].startswith("历史对话摘要：")
    assert len(ctx) == CONTEXT_KEEP + 1, "摘要 + 最近 keep 条原文"
    assert [item["content"][:6] for item in ctx[1:]] == [
        "KEEP-1", "KEEP-2", "KEEP-3", "KEEP-4", "KEEP-5",
    ]
    assert ctx[1]["role"] == "user" and ctx[2]["role"] == "assistant"


def test_no_summary_means_no_system_line(engine, workspace, degraded):
    """没有摘要时上下文就是原文，不塞一条空的 system。"""
    store, session_id, _kb_id, _user_id = workspace

    _add(store, session_id, [("user", "年假有几天")])
    ctx = store.get_context_messages(session_id, keep=CONTEXT_KEEP)
    assert [item["role"] for item in ctx] == ["user"]


def test_the_ask_path_uses_the_same_keep(engine):
    """问答取上下文和压缩用同一个 keep，两处不一致会让摘要和原文重叠。"""
    import inspect

    import rag.api as api

    assert api.CONTEXT_KEEP == CONTEXT_KEEP
    source = inspect.getsource(api)
    assert "get_context_messages(str(session_id), keep=CONTEXT_KEEP)" in source
    assert "trim_session(str(session_id), keep=CONTEXT_KEEP)" in source


# ------------------------------------------- 4. 反例：摘要不过滤


def test_a_fragment_stuffed_into_a_message_does_reach_the_summary(engine, workspace, degraded):
    """反例：片段若被写进会话，摘要会照抄它的开头。

    这说明**防线在「片段不写进 chat_message」那一层**，不在摘要。
    摘要只保证长度不放大（批次 3），内容上不做甄别——
    若在这里做内容过滤，真出问题时复盘里反而看不出来。
    """
    store, session_id, _kb_id, _user_id = workspace

    payload = (
        f'{{"frag": "{STUFFED_MARKER}", "not_found": false, '
        '"metadata": {"source": "手册.txt"}}' + "正文" * 400
    )
    _add(store, session_id, [
        ("user", "年假有几天"),
        ("assistant", payload),
        ("user", "那病假呢"),
        ("assistant", "病假按工龄计算。"),
        ("user", "婚假几天"),
        ("assistant", "婚假三天。"),
        ("user", "产假呢"),
        ("assistant", "产假按当地规定。"),
        ("user", "陪产假呢"),
    ])
    store.trim_session(session_id, keep=CONTEXT_KEEP)

    summary = _summary(engine, session_id)
    assert STUFFED_MARKER in summary, (
        "摘要应当照抄消息开头——摘要不过滤是有意为之，"
        "若这里改成过滤，说明有人把责任挪到了末端"
    )
    # 长度仍然受约束：抄的是开头，不是整段。
    assert len(summary) <= config.agent.summary_max_chars + 50
    assert "正文正文正文正文正文正文" not in summary


# ------------------------------------------------------------ 不变量


def test_four_step_and_limits_are_untouched():
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
    assert config.agent.segment_limit == 3
    assert config.agent.summary_line_chars == 80
    assert config.agent.summary_max_chars == 400
