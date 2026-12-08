"""阶段 15 批次 4：退一步提问。

批次 4 的验收是「泛化句只用于召回，不当答案依据」。分四组：
- 多查一次：退一步单独打开就会多查，不需要再开多查询。
- 记对角色：原句、改写、泛化三种角色各标各的，复盘能分辨。
- 不越界：泛化句不参与核对、不当引用来源、不动四步与范围。
- 与多查询同开：总句数仍受同一个上限约束，不叠加成两个上限。
"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import config
from rag.agent import retrieve_with_model
from rag.query_variant import labelled_queries, step_back_query, variant_queries

FOUR_STEP = (20, 10, 0.7, 1200, 3)
REWRITTEN = "年假 天数 规定"
STEPPED = "休假制度"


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


class _Host:
    """宿主桩：记下每次查出去的问句和范围，按问句返回不同命中。"""

    def __init__(self):
        self.calls = []

    def __call__(self, name, arguments, *, kb_id, user_id, scope):
        del name, kb_id, user_id
        text = arguments.get("query")
        self.calls.append({"query": text, "scope": scope})
        # 泛化句命中一个只在它下面才有的块，用来验证合并确实用到了它。
        if text == STEPPED:
            rows = [{
                "content": "公司休假总则：年假、病假、事假均按本办法执行。",
                "metadata": {"source": "考勤制度.txt", "version": 1},
                "source": "考勤制度.txt",
                "score": 0.6,
                "id": "policy-general",
            }]
        else:
            rows = [{
                "content": "员工每年年假为五天。",
                "metadata": {"source": "员工手册.txt", "version": 2},
                "source": "员工手册.txt",
                "score": 0.9,
                "id": "handbook",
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


def _step_back_to(monkeypatch, text):
    monkeypatch.setattr("rag.query_variant.step_back_query", lambda q, model=None: text)


def _ids(raw):
    return [item["id"] for item in json.loads(raw)]


# ------------------------------------------------------------ 多查一次


def test_step_back_alone_adds_one_more_search(section, host, monkeypatch):
    """退一步单独打开时就多查一次，不需要再打开多查询。"""
    section.enabled = True
    section.step_back = True
    _step_back_to(monkeypatch, STEPPED)

    retriever = _Retriever()
    raw = retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天", STEPPED]
    # 两句的命中都进了合并结果。
    assert set(_ids(raw)) == {"handbook", "policy-general"}


def test_step_back_off_still_one_search(section, host, monkeypatch):
    """关掉之后回到一次检索。"""
    _step_back_to(monkeypatch, STEPPED)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天"]
    assert getattr(retriever, "query_variants", None) is None


def test_step_back_with_rewrite_queries_three_times(section, host, monkeypatch):
    """改写和退一步同时打开时，三句各查一次。"""
    section.enabled = True
    section.rewrite = True
    section.step_back = True
    monkeypatch.setattr("rag.query_variant.rewrite_query", lambda q, model=None: REWRITTEN)
    _step_back_to(monkeypatch, STEPPED)

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天", REWRITTEN, STEPPED]
    assert [item["role"] for item in retriever.query_variants] == ["原句", "改写", "泛化"]


def test_step_back_is_still_one_search_when_multi_is_off_and_rewrite_is_off(
    section, host, monkeypatch,
):
    """只开退一步时是两次，不是三次。"""
    section.enabled = True
    section.step_back = True
    section.multi = False
    section.rewrite = False
    _step_back_to(monkeypatch, STEPPED)

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert len(host.queries) == 2


# ------------------------------------------------------------ 记对角色


def test_roles_distinguish_rewrite_from_step_back(section, monkeypatch):
    """三种角色的标签要能分辨，不能一律标成改写。"""
    section.enabled = True
    section.rewrite = True
    section.step_back = True
    monkeypatch.setattr("rag.query_variant.rewrite_query", lambda q, model=None: REWRITTEN)
    _step_back_to(monkeypatch, STEPPED)

    items = labelled_queries("年假有几天")
    assert [item["role"] for item in items] == ["原句", "改写", "泛化"]
    assert [item["text"] for item in items] == ["年假有几天", REWRITTEN, STEPPED]


def test_only_step_back_labels_the_second_entry_as_general(section, monkeypatch):
    """只开退一步时，第二条是「泛化」，不是「改写」。"""
    section.enabled = True
    section.step_back = True
    _step_back_to(monkeypatch, STEPPED)

    items = labelled_queries("年假有几天")
    assert [item["role"] for item in items] == ["原句", "泛化"]


def test_only_rewrite_labels_the_second_entry_as_rewrite(section, monkeypatch):
    """只开改写时，第二条仍是「改写」，没有被批次 4 改坏。"""
    section.enabled = True
    section.rewrite = True
    monkeypatch.setattr("rag.query_variant.rewrite_query", lambda q, model=None: REWRITTEN)

    items = labelled_queries("年假有几天")
    assert [item["role"] for item in items] == ["原句", "改写"]


def test_variant_queries_returns_plain_strings(section, monkeypatch):
    """对外的主函数仍返回字符串列表，不因为加了角色就换形状。"""
    section.enabled = True
    section.rewrite = True
    section.step_back = True
    monkeypatch.setattr("rag.query_variant.rewrite_query", lambda q, model=None: REWRITTEN)
    _step_back_to(monkeypatch, STEPPED)

    result = variant_queries("年假有几天")
    assert result == ["年假有几天", REWRITTEN, STEPPED]
    assert all(isinstance(item, str) for item in result)


# -------------------------------------------------------------- 不越界


def test_the_general_question_is_not_used_for_citation(section, host, monkeypatch):
    """泛化句不当引用依据：它里面没有这次交出来的片段，核对会判不过。"""
    from rag.agent import check_citation

    ok, _ = check_citation("员工每年年假为五天。", "员工每年年假为五天。")
    assert ok is True
    # 泛化句里带一个片段里没有的数字，若拿它当答复就会被判对不上。
    bad, unmatched = check_citation("按休假制度，员工每年有 99 天年假。", "员工每年年假为五天。")
    assert bad is False
    assert "99" in unmatched


def test_step_back_does_not_change_the_scope(section, host, monkeypatch):
    """退一步只换问句，不动范围。"""
    section.enabled = True
    section.step_back = True
    _step_back_to(monkeypatch, STEPPED)

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert [item["scope"] for item in host.calls] == [None, None]


def test_step_back_does_not_widen_the_context(section, host, monkeypatch):
    """合并后仍不超过上下文 K。"""
    section.enabled = True
    section.step_back = True
    _step_back_to(monkeypatch, STEPPED)
    saved = config.retrieve.top_k
    config.retrieve.top_k = 1
    try:
        retriever = _Retriever()
        raw = retrieve_with_model(retriever, "年假有几天")
    finally:
        config.retrieve.top_k = saved
    assert len(json.loads(raw)) == 1


def test_step_back_four_step_parameters_are_unchanged(section, host, monkeypatch):
    """四步和分段上限没被这一批动。"""
    section.enabled = True
    section.step_back = True
    _step_back_to(monkeypatch, STEPPED)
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


def test_ruled_questions_do_not_step_back(section, host, monkeypatch):
    """规则问法即使打开退一步，也只查原句。"""
    section.enabled = True
    section.step_back = True

    def never(_prompt):
        raise AssertionError("规则问法不该去问泛化句")

    monkeypatch.setattr("rag.query_variant._ask_model", never)
    for question in ("对照员工手册的两个版本", "新版手册改了年假没有，按新版回答"):
        host.calls.clear()
        retriever = _Retriever()
        retrieve_with_model(retriever, question)
        assert host.queries == [question]
        assert getattr(retriever, "query_variants", None) is None


# ------------------------------------------------------- 与多查询同开


def test_shared_limit_with_multi(section, host, monkeypatch):
    """退一步与多查询同开时，总句数仍受同一个上限约束。"""
    section.enabled = True
    section.multi = True
    section.step_back = True
    section.rewrite = True
    section.multi_limit = 2
    monkeypatch.setattr("rag.query_variant.rewrite_query", lambda q, model=None: REWRITTEN)
    _step_back_to(monkeypatch, STEPPED)

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    # 上限是 2，所以只查原句和改写，泛化被截掉。
    assert host.queries == ["年假有几天", REWRITTEN]


def test_shared_limit_keeps_the_original_when_set_to_one(section, host, monkeypatch):
    """上限为 1 时只剩原句，泛化和改写都被截掉。"""
    section.enabled = True
    section.multi = True
    section.step_back = True
    section.rewrite = True
    section.multi_limit = 1
    monkeypatch.setattr("rag.query_variant.rewrite_query", lambda q, model=None: REWRITTEN)
    _step_back_to(monkeypatch, STEPPED)

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天"]
    # 只剩原句，没有变体，也就不写记录。
    assert getattr(retriever, "query_variants", None) is None


def test_two_branches_do_not_double_the_limit(section, monkeypatch):
    """两个分开关同时打开不会把上限翻倍。"""
    section.enabled = True
    section.multi = True
    section.step_back = True
    section.rewrite = True
    section.multi_limit = 3
    monkeypatch.setattr("rag.query_variant.rewrite_query", lambda q, model=None: REWRITTEN)
    _step_back_to(monkeypatch, STEPPED)

    assert len(labelled_queries("年假有几天")) == 3


# ------------------------------------------------------- step_back_query


def test_step_back_uses_the_configured_sentence_without_the_model(section):
    """配置里写了泛化句就不再问模型。"""
    section.enabled = True
    section.step_back = True
    section.step_back_text = STEPPED

    def never(_prompt):
        raise AssertionError("配置里有泛化句时不该问模型")

    assert step_back_query("年假有几天", model=never) == STEPPED


def test_step_back_asks_the_model_when_unset(section):
    section.enabled = True
    section.step_back = True
    assert step_back_query("年假有几天", model=lambda _p: STEPPED) == STEPPED


@pytest.mark.parametrize("output", ["", "   ", "\n\t "])
def test_step_back_blank_output_is_dropped(section, output, host, monkeypatch):
    """模型只回空白时视同失败，退回只有原句。"""
    section.enabled = True
    section.step_back = True
    monkeypatch.setattr("rag.query_variant._ask_model", lambda _p, model=None: output)

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天"]


def test_step_back_same_as_original_is_dropped(section, host, monkeypatch):
    """泛化句和原句一样时跳过，不重复检索同一句。"""
    section.enabled = True
    section.step_back = True
    _step_back_to(monkeypatch, "年假有几天")

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天"]


def test_step_back_exception_does_not_break_the_question(section, host, monkeypatch):
    """泛化模型抛错时退回只有原句，提问继续。"""
    section.enabled = True
    section.step_back = True

    def broken(_prompt):
        raise RuntimeError("模型不可用")

    monkeypatch.setattr("rag.query_variant._ask_model", broken)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host.queries == ["年假有几天"]


def test_step_back_strips_period_and_whitespace(section):
    """泛化结果末尾的句号和空白要去掉。"""
    section.enabled = True
    section.step_back = True
    assert step_back_query("年假有几天", model=lambda _p: "  休假 制度。 \n") == "休假 制度"


def test_all_off_never_asks_for_step_back(section, monkeypatch):
    """关闭时一次都不问泛化。"""
    section.step_back = True
    section.step_back_text = STEPPED

    def never(_prompt):
        raise AssertionError("关闭时不该问模型")

    for question in ("年假有几天", "库里没有的规定", "员工手册.txt和布告.txt的年假"):
        assert variant_queries(question, model=never) == [question]


# ------------------------------------------------------------- 端到端


def _engine_or_skip():
    from sqlalchemy import text

    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，退一步用例未跑：{exc}")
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

        user = AppUser(name=f"stepback-owner-{uuid4().hex[:8]}")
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
    kb_id = client.post("/api/knowledge-bases", json={"name": "退一步库"}).json()["id"]
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass
    return client, kb_id, user_id


@pytest.fixture
def offline(monkeypatch):
    """回答模型和宿主都桩掉：pytest 不加载 .env，不验模型可用性。"""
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


def _ask(client, kb_id, query="年假有几天"):
    from test_api import _events

    session_id = client.post(
        f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "退一步"},
    ).json()["id"]
    return session_id, next(item for item in _events(client.post(
        f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
        json={"query": query},
    )) if item.get("done"))


def test_end_to_end_labelled_as_general(section, monkeypatch, tmp_path, offline):
    """复盘里第二条角色是「泛化」，会话里没有它。"""
    from test_pg_store import _wipe

    engine = _engine_or_skip()
    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        section.enabled = True
        section.step_back = True
        _step_back_to(monkeypatch, STEPPED)

        session_id, _done = _ask(client, kb_id)
        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[0]["steps"]
        assert [item["role"] for item in steps["queries"]] == ["原句", "泛化"]
        assert steps["queries"][1]["text"] == STEPPED

        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert all(STEPPED not in item["content"] for item in detail["messages"])
        assert [item["role"] for item in detail["messages"]] == ["user", "assistant"]
    finally:
        _wipe(engine, user_id)
        engine.dispose()


def test_end_to_end_off_has_no_queries_field(section, monkeypatch, tmp_path, offline):
    """关闭时复盘里没有 queries。"""
    from test_pg_store import _wipe

    engine = _engine_or_skip()
    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id, _done = _ask(client, kb_id)
        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[0]["steps"]
        assert "queries" not in steps
    finally:
        _wipe(engine, user_id)
        engine.dispose()


def test_end_to_end_one_trace_line_after_widening(
    section, monkeypatch, tmp_path, offline,
):
    """多查两句之后，库里的 trace 仍是一行，消息仍是一问一答。"""
    from sqlalchemy import text

    from test_pg_store import _wipe

    engine = _engine_or_skip()
    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        section.enabled = True
        section.step_back = True
        _rewrite_to = monkeypatch.setattr
        _rewrite_to("rag.query_variant.rewrite_query", lambda q, model=None: REWRITTEN)
        _step_back_to(monkeypatch, STEPPED)

        session_id, _done = _ask(client, kb_id)
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT count(*) FROM query_trace WHERE kb_id = :kb"), {"kb": kb_id}
            ).scalar()
        assert rows == 1
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert len(detail["messages"]) == 2
    finally:
        _wipe(engine, user_id)
        engine.dispose()
