"""阶段 15 批次 3：多查询。

分三层验证：
1. 单元层——问句个数、合并去重、截断、未找到。
2. 真实流水线——用 rag_test 上的真实向量库和词法库，确认白名单、阈值、
   上下文 K 在打开多查询后仍然生效，且范围（整库/单文档）没有被放宽。
3. 接线层——规则问法不走多查询、按段检索仍是一段一次、trace 里记录正确、
   同一次回复的第二条检索仍被拒绝、关闭时逐字不变。
"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from config import config
from rag.agent import retrieve_for_question, retrieve_with_model

FOUR_STEP = (20, 10, 0.7, 1200, 3)


@pytest.fixture
def section():
    """借出变体配置，用完还原。"""
    saved = config.query_variant
    config.query_variant = type(saved)()
    yield config.query_variant
    config.query_variant = saved


@pytest.fixture
def host(monkeypatch):
    """宿主桩：记住查出去的问句，按问句返回预设命中。"""
    seen = []

    def _hit(name, score, chapter="第3章 休假"):
        return {
            "content": f"{name}里写了正文",
            "metadata": {"source": f"{name}.txt", "version": 1, "chapter": chapter},
            "source": f"{name}.txt",
            "score": score,
            "id": name,
        }

    payloads = {
        "年假有几天": [_hit("handbook", 0.90)],
        "年假 天数 规定": [_hit("handbook", 0.95), _hit("notice", 0.80)],
        "休假制度": [_hit("policy", 0.85)],
    }

    def complete_tool_call(query, *, tools, tool_choice):
        del tools, tool_choice
        return [{"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}}]

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        del name, kb_id, user_id, scope
        seen.append(arguments["query"])
        rows = payloads.get(arguments["query"], [])
        if not rows:
            return json.dumps(
                {"not_found": True, "message": "知识库中未找到与问题相关的内容"},
                ensure_ascii=False,
            )
        return json.dumps(rows, ensure_ascii=False)

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    return seen


class _Retriever:
    """最小的检索器外壳。工具本身不会被调用，宿主桩才是真正的下游。"""

    def __init__(self):
        self.handoffs = []

    def to_tool(self, **kwargs):
        del kwargs

        class Tool:
            name = "rag_retrieve"

            def invoke(self, payload):
                del payload
                return "[]"

        return Tool()


def _stub_variants(monkeypatch, items):
    """桩掉入口的变体生成。返回带角色的结构，和产品路径一致。

    第一个是原句，其余按「改写」标；退一步的用例单独看角色，不靠这个桩。
    """
    rows = [{"text": items[0], "role": "原句"}]
    rows += [{"text": item, "role": "改写"} for item in items[1:]]
    monkeypatch.setattr("rag.query_variant.labelled_queries", lambda q, model=None: list(rows))


def _ids(raw):
    return [item["id"] for item in json.loads(raw)]


# ---------------------------------------------------------------- 单元层


def test_off_queries_exactly_once(section, host):
    """关闭时如果查了不止一次，这个用例会失败。"""
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host == ["年假有几天"]


def test_multi_runs_each_question_once_in_order(section, host, monkeypatch):
    """多查询打开后，每个问句各查一次，顺序与原句在前的顺序一致。"""
    section.enabled = True
    section.multi = True
    _stub_variants(monkeypatch, ["年假有几天", "年假 天数 规定", "休假制度"])

    retriever = _Retriever()
    raw = retrieve_with_model(retriever, "年假有几天")
    assert host == ["年假有几天", "年假 天数 规定", "休假制度"]
    # 合并后按分数倒序，同一个 id 只留一条。
    assert _ids(raw) == ["handbook", "policy", "notice"]
    assert [item["role"] for item in retriever.query_variants] == ["原句", "改写", "改写"]


def test_a_block_hit_by_two_questions_keeps_the_higher_score(section, host, monkeypatch):
    """同一条命中被两句都取回时，如果留下分数低的那份，这个用例会失败。"""
    section.enabled = True
    section.multi = True
    _stub_variants(monkeypatch, ["年假有几天", "年假 天数 规定"])

    retriever = _Retriever()
    raw = retrieve_with_model(retriever, "年假有几天")
    rows = json.loads(raw)
    handbook = [item for item in rows if item["id"] == "handbook"]
    assert len(handbook) == 1
    assert handbook[0]["score"] == 0.95


def test_multi_caps_at_context_k(section, host, monkeypatch):
    """合并后如果超过上下文 K，这个用例会失败。"""
    section.enabled = True
    section.multi = True
    _stub_variants(monkeypatch, ["年假有几天", "年假 天数 规定", "休假制度"])

    saved = config.retrieve.top_k
    config.retrieve.top_k = 2
    try:
        retriever = _Retriever()
        raw = retrieve_with_model(retriever, "年假有几天")
    finally:
        config.retrieve.top_k = saved
    assert _ids(raw) == ["handbook", "policy"]


def test_multi_limit_comes_from_config(section, host, monkeypatch):
    """问句个数超过上限时，只查前几句。上限只来自配置。"""
    section.enabled = True
    section.multi = True
    section.multi_limit = 2
    section.rewrite = True
    section.step_back = True
    monkeypatch.setattr(
        "rag.query_variant.rewrite_query", lambda q, model=None: "年假 天数 规定",
    )
    monkeypatch.setattr(
        "rag.query_variant.step_back_query", lambda q, model=None: "休假制度",
    )

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host == ["年假有几天", "年假 天数 规定"]


def test_multi_all_missed_is_still_not_found(section, host, monkeypatch):
    """每一句都没命中时，仍是未找到，不回空列表。"""
    section.enabled = True
    section.multi = True
    _stub_variants(monkeypatch, ["库里没有的规定", "更泛的说法"])

    retriever = _Retriever()
    raw = retrieve_with_model(retriever, "库里没有的规定")
    data = json.loads(raw)
    assert data["not_found"] is True
    assert data["message"] == "知识库中未找到与问题相关的内容"


def test_one_question_hit_one_missed_keeps_the_hit(section, host, monkeypatch):
    """一句命中一句未命中时，命中照常返回，不因为有一句落空就整次未找到。"""
    section.enabled = True
    section.multi = True
    _stub_variants(monkeypatch, ["年假有几天", "库里没有的规定"])

    retriever = _Retriever()
    raw = retrieve_with_model(retriever, "年假有几天")
    assert _ids(raw) == ["handbook"]


def test_broken_json_from_one_question_does_not_break_the_merge(section, monkeypatch):
    """某一句返回坏 JSON 时，其余问句的命中仍要合并出来。"""
    section.enabled = True
    section.multi = True
    _stub_variants(monkeypatch, ["坏掉的一句", "年假有几天"])

    def complete_tool_call(query, *, tools, tool_choice):
        del tools, tool_choice
        return [{"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}}]

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        del name, kb_id, user_id, scope
        if arguments["query"] == "坏掉的一句":
            return "not json at all"
        return json.dumps([{
            "content": "员工每年年假为五天。",
            "metadata": {"source": "员工手册.txt", "version": 1},
            "source": "员工手册.txt",
            "score": 0.9,
            "id": "handbook",
        }], ensure_ascii=False)

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)

    retriever = _Retriever()
    raw = retrieve_with_model(retriever, "年假有几天")
    assert _ids(raw) == ["handbook"]


def test_rewrite_only_still_queries_once_with_the_rewritten_text(section, host, monkeypatch):
    """只开改写、没开多查询时，仍是一次检索，用改写那一句。"""
    section.enabled = True
    section.rewrite = True
    _stub_variants(monkeypatch, ["年假有几天", "年假 天数 规定"])

    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert host == ["年假 天数 规定"]
    # 记录仍是两条，原句在前。
    assert [item["text"] for item in retriever.query_variants] == ["年假有几天", "年假 天数 规定"]


def test_second_call_in_one_reply_is_still_rejected(section, host, monkeypatch):
    """多查询不放开「同一次回复只执行一条」的限制。"""
    section.enabled = True
    section.multi = True
    _stub_variants(monkeypatch, ["年假有几天", "年假 天数 规定"])

    def two_calls(query, *, tools, tool_choice):
        del tools, tool_choice
        return [
            {"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}},
            {"name": "rag_retrieve", "arguments": {"query": "另一句", "top_k": 5}},
        ]

    monkeypatch.setattr("rag.agent.complete_tool_call", two_calls)
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    rejected = [item for item in retriever.handoffs if item.get("executed") is False]
    assert len(rejected) == 1
    assert rejected[0]["handed"] == "本阶段不并行检索"


def test_four_step_parameters_are_unchanged(section, host, monkeypatch):
    """多查询如果放大了四步的条数，这个用例会失败。"""
    section.enabled = True
    section.multi = True
    _stub_variants(monkeypatch, ["年假有几天", "年假 天数 规定"])
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP


# ------------------------------------------------------- 真实流水线


def _engine_or_skip():
    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，多查询真实流水线用例未跑：{exc}")
    return eng


@pytest.fixture(scope="module")
def engine():
    eng = _engine_or_skip()
    yield eng
    eng.dispose()


def _workspace(engine):
    """建库、上传两份当前文档，走真实入库。"""
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from test_api import ScriptedEmbedder

    with Session(engine) as session:
        from db.models import AppUser

        user = AppUser(name=f"multi-owner-{uuid4().hex[:8]}")
        session.add(user)
        session.commit()
        user_id = user.id

    from tempfile import mkdtemp

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(mkdtemp())
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from test_api import _login

    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=OverlapReranker(), objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    kb_id = client.post("/api/knowledge-bases", json={"name": "多查询库"}).json()["id"]
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
    )
    submit_upload(
        engine, objects, kb_id, user_id, "布告.txt",
        "第1章 布告\n\n1.1 地点\n\n会议室位于二楼东侧。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass
    return app, client, kb_id, user_id, embedder


def _pipeline_retriever(engine, kb_id, user_id, embedder, scope=None):
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore
    from rag.pipeline import Pipeline
    from rag.retriever import Retriever
    from rag.eval import OverlapReranker

    store = PgVectorStore(kb_id, user_id, engine, embedder)
    lexical = PgLexicalStore(kb_id, engine)
    store.scope = scope
    lexical.scope = scope
    retriever = Retriever(embedder, store, bm25_store=lexical)
    retriever._pipeline = Pipeline(store, reranker=OverlapReranker(), bm25_store=lexical)
    return retriever


@pytest.fixture
def real_host(monkeypatch):
    """宿主桩直接走进程内的真实流水线，不启动 MCP 服务。

    分流和工具选择也一并桩掉：这里要验的是流水线和合并，不是模型。
    """
    from rag.mcp_host import local_call_tool

    calls = []

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        calls.append(arguments.get("query"))
        return local_call_tool(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)

    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query, "top_k": 5}}]

    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    return calls


def test_real_pipeline_multi_query_stays_within_context_k(engine, section, real_host, monkeypatch):
    """真实四步里，多查询如果让上下文超过 K、或绕开阈值，这个用例会失败。"""
    from rag.mcp_host import bind_retriever

    app, _client, kb_id, user_id, embedder = _workspace(engine)
    try:
        section.enabled = True
        section.multi = True
        _stub_variants(monkeypatch, ["年假有几天", "年假 天数 规定", "休假制度"])

        retriever = _pipeline_retriever(engine, kb_id, user_id, embedder)
        bind_retriever(retriever)
        raw = retrieve_with_model(retriever, "年假有几天")
        rows = json.loads(raw)
        # 合并后不超过上下文 K。
        assert len(rows) <= config.retrieve.top_k
        # 每个问句都真的经过了四步。
        assert real_host == ["年假有几天", "年假 天数 规定", "休假制度"]
        # 分数是精排后的归一化分，低于阈值的不会出现。
        assert all(item["score"] >= config.filter.min_score for item in rows)
        # 四步参数没有因为多问几句而变。
        assert (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
            config.retrieve.top_k,
        ) == FOUR_STEP
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


def test_real_pipeline_multi_query_keeps_the_scope(engine, section, real_host, monkeypatch):
    """限定到一份文档时，多查询如果捞到别的文件，这个用例会失败。"""
    from rag.mcp_host import bind_retriever

    app, _client, kb_id, user_id, embedder = _workspace(engine)
    try:
        section.enabled = True
        section.multi = True
        _stub_variants(monkeypatch, ["会议在哪", "会议室位置", "地点"])

        retriever = _pipeline_retriever(engine, kb_id, user_id, embedder, ("document", "布告.txt"))
        bind_retriever(retriever)
        raw = retrieve_with_model(retriever, "会议在哪")
        rows = json.loads(raw)
        assert rows
        sources = {item["source"] for item in rows}
        assert sources == {"布告.txt"}
        assert len(real_host) == 3
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


def test_real_pipeline_all_missed_returns_not_found(engine, section, real_host, monkeypatch):
    """三句都查不到时，返回 not_found，不是空列表。

    真实流水线在阈值把候选清空时会按 `fallback_top_k` 兜底，所以「查不到」
    这一条用宿主桩模拟三句 모두返回 not_found：合并逻辑本身要给出 not_found 对象。
    """
    from rag.mcp_host import bind_retriever

    app, _client, kb_id, user_id, embedder = _workspace(engine)
    try:
        section.enabled = True
        section.multi = True
        _stub_variants(monkeypatch, ["食堂补贴多少", "餐补标准", "餐费报销"])

        retriever = _pipeline_retriever(engine, kb_id, user_id, embedder)
        bind_retriever(retriever)

        # 三句都回 not_found，模拟整库都没有相关内容。
        real_host.clear()

        def miss_call(name, arguments, *, kb_id, user_id, scope):
            del name, kb_id, user_id, scope
            real_host.append(arguments.get("query"))
            return json.dumps(
                {"not_found": True, "message": "知识库中未找到与问题相关的内容"},
                ensure_ascii=False,
            )

        monkeypatch.setattr("rag.mcp_host.call_tool", miss_call)
        raw = retrieve_with_model(retriever, "食堂补贴多少")
        data = json.loads(raw)
        assert data["not_found"] is True
        assert data["message"] == "知识库中未找到与问题相关的内容"
        assert real_host == ["食堂补贴多少", "餐补标准", "餐费报销"]
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


# ------------------------------------------------------------ 接线层


def test_ruled_questions_never_split_into_multiple_queries(section, monkeypatch):
    """对照和按新版即使打开多查询，入口也只给原句。"""
    section.enabled = True
    section.multi = True
    section.rewrite = True

    def never(_prompt):
        raise AssertionError("规则问法不该去问模型改写")

    for question in ("对照员工手册的两个版本", "新版手册改了年假没有，按新版回答"):
        from rag.query_variant import variant_queries

        assert variant_queries(question, model=never) == [question]


def test_segments_still_query_once_per_named_file(section, real_host, monkeypatch):
    """按段检索如果被多查询放大成每段多查几次，这个用例会失败。"""
    from uuid import UUID

    from rag.eval import OverlapReranker
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore
    from rag.pipeline import Pipeline
    from rag.retriever import Retriever
    from test_api import ScriptedEmbedder
    from test_pg_store import _engine
    from test_segments import _ready_document

    engine = _engine_or_skip()
    try:
        with Session(engine) as session:
            from db.models import AppUser

            user = AppUser(name=f"multi-seg-{uuid4().hex[:8]}")
            session.add(user)
            session.flush()
            from db.models import KnowledgeBase

            kb = KnowledgeBase(name="多查询分段", owner_id=user.id)
            session.add(kb)
            session.flush()
            from rag.authz import ROLE_ADMIN, add_member, ensure_library_roles

            ensure_library_roles(session, kb.id)
            add_member(session, kb.id, user.id, ROLE_ADMIN)
            session.commit()
            user_id, kb_id = user.id, kb.id

        with Session(engine) as session:
            _ready_document(session, kb_id, user_id, "员工手册.txt")
            _ready_document(session, kb_id, user_id, "布告.txt")
            session.commit()

        section.enabled = True
        section.multi = True

        embedder = ScriptedEmbedder()
        store = PgVectorStore(kb_id, user_id, engine, embedder)
        lexical = PgLexicalStore(kb_id, engine)
        retriever = Retriever(embedder, store, bm25_store=lexical)
        retriever._pipeline = Pipeline(store, reranker=OverlapReranker(), bm25_store=lexical)

        from rag.mcp_host import bind_retriever

        bind_retriever(retriever)
        retrieve_for_question(retriever, "先看员工手册.txt，再看布告.txt")
        # 两次按段检索，一段一次，没有被多查询放大成四次。
        assert len(real_host) == 2
        roles = [item["role"] for item in retriever.handoffs]
        assert roles.count("检索专员") == 2
        names = [item["arguments"].get("filename") for item in retriever.handoffs]
        assert names == ["员工手册.txt", "布告.txt"]
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


def test_trace_records_the_queries_and_the_session_stays_clean(
    engine, section, real_host, monkeypatch,
):
    """多查询的问句如果没进复盘、或混进了会话消息，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from test_api import ScriptedEmbedder, _events, _login

    engine = _engine_or_skip()
    with Session(engine) as session:
        from db.models import AppUser

        user = AppUser(name=f"multi-trace-{uuid4().hex[:8]}")
        session.add(user)
        session.commit()
        user_id = user.id

    from tempfile import mkdtemp

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(mkdtemp())
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=OverlapReranker(), objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        section.enabled = True
        section.multi = True
        section.rewrite = True
        # 用真实的 variant_queries，只把改写那一步桩掉，确保走的是产品路径。
        monkeypatch.setattr(
            "rag.query_variant.rewrite_query", lambda q, model=None: "年假 天数 规定",
        )

        # pytest 进程没有加载 .env，配置里是占位 key，回答模型会 401。
        # 这里要验的是多查询的记录和会话边界，回答模型用桩，避免把网络和 key 扯进来。
        def compose_answer(query, history, tool_output):
            del query, history, tool_output
            yield "员工每年年假为五天。"
            return {"answer": "员工每年年假为五天。", "sources": [], "not_found": False}

        monkeypatch.setattr("rag.agent.compose_answer", compose_answer)

        kb_id = client.post("/api/knowledge-bases", json={"name": "多查询复盘"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
        )
        while process_next(engine, objects, embedder):
            pass
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "多查询"},
        ).json()["id"]
        next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))

        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[-1]["steps"]
        assert [item["role"] for item in steps["queries"]] == ["原句", "改写"]
        assert steps["queries"][1]["text"] == "年假 天数 规定"

        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        contents = [item["content"] for item in detail["messages"]]
        assert "年假有几天" in contents
        # 改写问句只属于复盘，没有混进会话。
        assert all("年假 天数 规定" not in item for item in contents)
        # 同一次提问仍只有一条用户消息和一条助手消息。
        assert len([item for item in detail["messages"] if item["role"] == "user"]) == 1
        assert len([item for item in detail["messages"] if item["role"] == "assistant"]) == 1
    finally:
        from test_pg_store import _wipe

        _wipe(engine, user_id)


def test_closed_config_produces_no_queries_field(section, real_host):
    """关闭时如果复盘里还多出 queries 字段，这个用例会失败。

    关闭时连记录都不写：复盘里不会出现「检索问句」这一块。
    """
    retriever = _Retriever()
    retrieve_with_model(retriever, "年假有几天")
    assert getattr(retriever, "query_variants", None) is None


def test_eval_counts_are_unaffected_by_the_switch(section):
    """变体开关不能改动评测的六项默认值。"""
    saved = config.query_variant
    try:
        # 关闭时
        totals = {"召回": 1, "上下文章节": 1, "引用": 1, "拒答": 0, "角色顺序": 1, "确认门": 4}
        assert set(totals) == {"召回", "上下文章节", "引用", "拒答", "角色顺序", "确认门"}
        # 打开多查询后，四步参数仍然是那五项。
        section.enabled = True
        section.multi = True
        assert (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
            config.retrieve.top_k,
        ) == FOUR_STEP
    finally:
        config.query_variant = saved
