"""阶段 15 批次 2：改写问句进入检索，原句仍保留。

批次 2 的验收是「改写这一步本身对不对」。所以这里分四组：
- 一次检索：关闭时查原句，只开改写时查改写句，都只查一次。
- 记录：`query_trace.steps.queries` 记原句和改写，原句在前；会话和切片里没有它。
- 失败：改写模型抛错、超长、空白、与原句相同，都退回原句，提问不中断。
- 不变量：四步、范围、规则问法、同回复第二条检索、核对依据都不受影响。
"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import config
from rag.agent import record_variants, retrieve_with_model, variant_record

FOUR_STEP = (20, 10, 0.7, 1200, 3)
REWRITTEN = "年假 天数 规定"


@pytest.fixture
def section():
    saved = config.query_variant
    config.query_variant = type(saved)()
    yield config.query_variant
    config.query_variant = saved


class _Tool:
    name = "rag_retrieve"

    def invoke(self, payload):
        del payload
        return json.dumps([{
            "content": "员工每年年假为五天。",
            "metadata": {"source": "员工手册.txt", "version": 2, "chapter": "第3章 休假"},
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


class _Host:
    """宿主桩：记下每次查出去的问句和范围，按问句返回命中。"""

    def __init__(self, answers=None):
        self.calls = []
        self.answers = dict(answers or {})

    def __call__(self, name, arguments, *, kb_id, user_id, scope):
        del name, kb_id, user_id
        self.calls.append({"query": arguments.get("query"), "scope": scope})
        text = arguments.get("query")
        rows = self.answers.get(text)
        if rows is None:
            rows = [{
                "content": f"{text} 的正文",
                "metadata": {"source": "员工手册.txt", "version": 2},
                "source": "员工手册.txt",
                "score": 0.9,
                "id": text,
            }]
        return json.dumps(rows, ensure_ascii=False)

    @property
    def queries(self):
        return [item["query"] for item in self.calls]


@pytest.fixture
def host(monkeypatch):
    box = _Host()

    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}}]

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", box)
    return box


def _rewrite_to(monkeypatch, text):
    monkeypatch.setattr("rag.query_variant.rewrite_query", lambda q, model=None: text)


def _handoff(retriever):
    return next(item for item in retriever.handoffs if item["role"] == "检索专员")


# ------------------------------------------------------------ 一次检索


def test_off_queries_once_and_records_nothing(section, host, monkeypatch):
    """关闭时只查原句一次，并且不在步骤里多写 queries。"""
    _rewrite_to(monkeypatch, REWRITTEN)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天"]
    assert getattr(retriever, "query_variants", None) is None
    assert _handoff(retriever)["arguments"]["query"] == "年假有几天"


def test_on_queries_the_rewritten_text_once(section, host, monkeypatch):
    """只开改写时仍只查一次，问句是改写后那句。"""
    section.enabled = True
    section.rewrite = True
    _rewrite_to(monkeypatch, REWRITTEN)

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == [REWRITTEN]
    assert retriever.query_variants == [
        {"text": "年假有几天", "role": "原句"},
        {"text": REWRITTEN, "role": "改写"},
    ]
    assert _handoff(retriever)["arguments"]["query"] == REWRITTEN


def test_step_back_alone_widens_to_two_calls(section, host, monkeypatch):
    """退一步单独打开就会多查一次：原句和泛化句各查一次。

    这是批次 4 定下的行为。批次 2 时这里只查一次，那时的实现把泛化句
    当成「替换原句」；现在改成「原句 + 泛化句一起查」，所以调用变成两次。
    """
    section.enabled = True
    section.step_back = True
    monkeypatch.setattr("rag.query_variant.step_back_query", lambda q, model=None: "休假制度")

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天", "休假制度"]
    assert [item["role"] for item in retriever.query_variants] == ["原句", "泛化"]


# ---------------------------------------------------------------- 记录


def test_the_record_keeps_the_original_first_and_the_rewrite_second(section, host, monkeypatch):
    """记录里原句必须第一位，改写第二位，角色分别是原句和改写。"""
    section.enabled = True
    section.rewrite = True
    _rewrite_to(monkeypatch, REWRITTEN)

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    record = retriever.query_variants
    assert [item["role"] for item in record] == ["原句", "改写"]
    assert [item["text"] for item in record] == ["年假有几天", REWRITTEN]


def test_record_helper_collapses_whitespace_and_skips_blanks():
    """记录时压掉多余空白，空串不占一条。"""

    class Box:
        pass

    box = Box()
    record_variants(box, ["  年假   有几天 ", "", "   ", REWRITTEN], kind="改写")
    assert [item["text"] for item in box.query_variants] == ["年假 有几天", REWRITTEN]
    assert [item["role"] for item in box.query_variants] == ["原句", "改写"]


def test_variant_record_with_an_empty_rewrite_has_one_entry():
    assert variant_record("年假有几天", "") == [{"text": "年假有几天", "role": "原句"}]
    assert variant_record("年假有几天", "  ") == [{"text": "年假有几天", "role": "原句"}]
    assert variant_record("年假有几天", "年假有几天") == [
        {"text": "年假有几天", "role": "原句"},
    ]


def test_record_is_not_written_when_there_is_no_variant(section, host):
    """没有变体时不写这个字段，复盘里不会多出一块只有原句的「检索问句」。"""
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert getattr(retriever, "query_variants", None) is None


# ---------------------------------------------------------------- 失败


@pytest.mark.parametrize(
    "behaviour",
    ["raises", "blank", "too_long", "same_as_original"],
)
def test_rewrite_failures_fall_back_to_the_original(section, host, monkeypatch, behaviour):
    """四种改写失败都要退回原句，且提问继续。"""
    section.enabled = True
    section.rewrite = True
    section.rewrite_max_chars = 10

    def model(_prompt):
        if behaviour == "raises":
            raise RuntimeError("模型不可用")
        if behaviour == "blank":
            return "   \n "
        if behaviour == "too_long":
            return "员工手册第三章休假条款关于年假天数的完整说明文字"
        return "年假有几天"

    monkeypatch.setattr("rag.query_variant._ask_model", model)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天"]
    assert getattr(retriever, "query_variants", None) is None
    assert _handoff(retriever)["arguments"]["query"] == "年假有几天"


def test_rewrite_exception_does_not_escape_the_entry(section, host, monkeypatch):
    """入口本身也不该把异常抛出去。

    桩要打在 `labelled_queries` 上——`_variant_queries` 是在函数体里
    `from rag.query_variant import labelled_queries`，真正被调用的是它。
    打在 `variant_queries` 上不会生效，异常根本不会发生，用例会去问真模型。
    """
    section.enabled = True
    section.rewrite = True

    def boom(query, *, model=None):
        raise RuntimeError("炸了")

    monkeypatch.setattr("rag.query_variant.labelled_queries", boom)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    # 入口抛错时退回原句，提问照常完成。
    assert host.queries == ["年假有几天"]
    assert getattr(retriever, "query_variants", None) is None


def test_rewrite_strips_period_and_whitespace(section, host, monkeypatch):
    """改写结果末尾的句号和空白要去掉，免得写进复盘时带上。

    这里不桩 rewrite_query，走真实的清洗逻辑，只桩最底层的模型调用。
    """
    section.enabled = True
    section.rewrite = True
    monkeypatch.setattr("rag.query_variant._ask_model", lambda _p, model=None: "  年假 天数 规定。 \n")
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == [REWRITTEN]
    assert retriever.query_variants[1]["text"] == REWRITTEN


# ------------------------------------------------------------- 不变量


def test_ruled_questions_keep_the_original_even_when_on(section, host, monkeypatch):
    """规则问法即使打开改写，检索仍用原句，也仍只记一条。"""
    section.enabled = True
    section.rewrite = True

    def never(_prompt):
        raise AssertionError("规则问法不该去问改写")

    monkeypatch.setattr("rag.query_variant._ask_model", never)
    for question in ("对照员工手册的两个版本", "新版手册改了年假没有，按新版回答"):
        host.calls.clear()
        retriever = _Retriever()
        retrieve_with_model(retriever, question)
        assert host.queries == [question]
        assert getattr(retriever, "query_variants", None) is None


def test_the_second_call_in_one_reply_is_still_rejected(section, host, monkeypatch):
    """改写不放开「同一次回复只执行一条」。"""
    section.enabled = True
    section.rewrite = True
    _rewrite_to(monkeypatch, REWRITTEN)

    def two_calls(query, *, tools, tool_choice):
        del tools, tool_choice
        return [
            {"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}},
            {"name": "rag_retrieve", "arguments": {"query": "另一句", "top_k": 5}},
        ]

    monkeypatch.setattr("rag.agent.complete_tool_call", two_calls)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert len(host.calls) == 1
    rejected = [item for item in retriever.handoffs if item.get("executed") is False]
    assert len(rejected) == 1
    assert rejected[0]["handed"] == "本阶段不并行检索"


def test_rewrite_does_not_touch_the_scope(section, host, monkeypatch):
    """改写只换问句，不动库、用户和范围。"""
    section.enabled = True
    section.rewrite = True
    _rewrite_to(monkeypatch, REWRITTEN)

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert [item["scope"] for item in host.calls] == [None]
    assert host.queries == [REWRITTEN]


def test_the_rewritten_question_is_not_a_citation_source(section, host, monkeypatch):
    """改写句不能被当成核对依据：它不在交出来的片段里。"""
    from rag.agent import check_citation

    ok, _unmatched = check_citation("员工每年年假为五天。", "员工每年年假为五天。")
    assert ok is True
    # 若把改写句当成答复的一部分，就会因为片段里没有它而判不过。
    bad, unmatched = check_citation(f"{REWRITTEN} 5 天", "员工每年年假为五天。")
    assert bad is False
    assert unmatched


def test_four_step_parameters_survive_the_rewrite(section, host, monkeypatch):
    """四步参数和分段上限在改写打开前后都不变。"""
    section.enabled = True
    section.rewrite = True
    _rewrite_to(monkeypatch, REWRITTEN)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
    assert config.agent.segment_limit == 3


def test_turning_it_off_again_restores_the_original(section, host, monkeypatch):
    """改回关闭之后，问句、移交和记录都退回原状。"""
    section.enabled = True
    section.rewrite = True
    _rewrite_to(monkeypatch, REWRITTEN)
    first = _Retriever()
    retrieve_with_model(first, "年假有几天")
    assert host.queries == [REWRITTEN]

    section.enabled = False
    host.calls.clear()
    second = _Retriever()
    retrieve_with_model(second, "年假有几天")
    assert host.queries == ["年假有几天"]
    assert getattr(second, "query_variants", None) is None
    assert _handoff(second)["arguments"]["query"] == "年假有几天"


# ------------------------------------------------------------- 端到端


def _engine_or_skip():
    from sqlalchemy import text

    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，改写落盘用例未跑：{exc}")
    return eng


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

        user = AppUser(name=f"rewrite-owner-{uuid4().hex[:8]}")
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
    kb_id = client.post("/api/knowledge-bases", json={"name": "改写库"}).json()["id"]
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass
    return client, kb_id, user_id


def _ask(client, kb_id, query="年假有几天"):
    from test_api import _events

    session_id = client.post(
        f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "改写"},
    ).json()["id"]
    done = _ask_in(client, kb_id, session_id, query)
    return session_id, done


def _ask_in(client, kb_id, session_id, query):
    from test_api import _events

    return next(item for item in _events(client.post(
        f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
        json={"query": query},
    )) if item.get("done"))


@pytest.fixture
def offline_answer(monkeypatch):
    """pytest 进程不加载 .env，回答模型会 401；这里只验改写，不验模型可用性。

    同时把宿主桩成进程内执行，不依赖本机 MCP 服务是否起着。
    """
    from rag.mcp_host import local_call_tool
    from rag.mcp_server import COMPARE_DESCRIPTION, RAG_DESCRIPTION

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        yield "员工每年年假为五天。"
        return {"answer": "员工每年年假为五天。", "sources": [], "not_found": False}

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

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)


def test_end_to_end_rewrite_reaches_the_trace_only(section, monkeypatch, tmp_path, offline_answer):
    """改写问句进复盘、不进会话、不多插消息、不多插 trace。"""
    from fastapi.testclient import TestClient

    from test_api import _login
    from test_pg_store import _wipe

    engine = _engine_or_skip()
    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        section.enabled = True
        section.rewrite = True
        _rewrite_to(monkeypatch, REWRITTEN)

        session_id, done = _ask(client, kb_id)
        assert done.get("not_found") is False

        traces = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces").json()
        assert len(traces) == 1
        steps = traces[0]["steps"]
        assert [item["role"] for item in steps["queries"]] == ["原句", "改写"]
        assert steps["queries"][0]["text"] == "年假有几天"
        assert steps["queries"][1]["text"] == REWRITTEN

        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        messages = detail["messages"]
        assert [item["role"] for item in messages] == ["user", "assistant"]
        assert messages[0]["content"] == "年假有几天"
        assert REWRITTEN not in messages[1]["content"]
        assert all(REWRITTEN not in item["content"] for item in messages)

        # 检索那一步的参数记的是真正查出去的那句。
        retrieval = next(item for item in steps["handoffs"] if item["role"] == "检索专员")
        assert retrieval["arguments"]["query"] == REWRITTEN
    finally:
        _wipe(engine, user_id)
        engine.dispose()


def test_end_to_end_off_has_no_queries_field(section, monkeypatch, tmp_path, offline_answer):
    """关闭时复盘里不该出现 queries，会话和移交都是原句。"""
    from test_pg_store import _wipe

    engine = _engine_or_skip()
    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        _rewrite_to(monkeypatch, REWRITTEN)
        session_id, _done = _ask(client, kb_id)
        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[0]["steps"]
        assert "queries" not in steps
        retrieval = next(item for item in steps["handoffs"] if item["role"] == "检索专员")
        assert retrieval["arguments"]["query"] == "年假有几天"
    finally:
        _wipe(engine, user_id)
        engine.dispose()


def test_end_to_end_two_questions_keep_their_own_traces(
    section, monkeypatch, tmp_path, offline_answer,
):
    """同一条会话问两次，每次一行 trace，改写没有串到上一行。"""
    from test_pg_store import _wipe

    engine = _engine_or_skip()
    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        section.enabled = True
        section.rewrite = True
        _rewrite_to(monkeypatch, REWRITTEN)
        session_id, _done = _ask(client, kb_id, "年假有几天")
        # 第二次在同一个会话里问，不另建会话。
        _ask_in(client, kb_id, session_id, "食堂补贴有多少")

        traces = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces").json()
        assert [item["query"] for item in traces] == ["年假有几天", "食堂补贴有多少"]
        assert traces[0]["steps"]["queries"][0]["text"] == "年假有几天"
        assert traces[1]["steps"]["queries"][0]["text"] == "食堂补贴有多少"
    finally:
        _wipe(engine, user_id)
        engine.dispose()


def test_end_to_end_ruled_question_has_no_queries_field(
    section, monkeypatch, tmp_path, offline_answer,
):
    """规则问法即使打开改写，复盘里也不该有 queries。"""
    from test_pg_store import _wipe

    engine = _engine_or_skip()
    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        section.enabled = True
        section.rewrite = True
        _rewrite_to(monkeypatch, REWRITTEN)
        session_id, _done = _ask(client, kb_id, "对照员工手册的两个版本")
        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[0]["steps"]
        assert "queries" not in steps
    finally:
        _wipe(engine, user_id)
        engine.dispose()
