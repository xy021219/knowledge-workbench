"""阶段 9 批次 1：分角色上限和移交短文。没看到失败就改实现，这些用例会失去意义。"""

import json

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from db.models import AppUser
from rag.agent import check_citation, complete_tool_call as real_complete_tool_call
from rag.pipeline import Pipeline
from rag.text_splitter import Chunk
from test_api import PassReranker, ScriptedEmbedder, _events, _login, _steps, _stub_mcp_client
from test_pg_store import _engine, _vector, _wipe


@pytest.fixture(autouse=True)
def _scripted_tool_call(monkeypatch):
    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query}}]

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    _stub_mcp_client(monkeypatch)


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，预算用例未跑：{exc}")
    yield eng
    eng.dispose()


def test_check_fails_when_the_budget_cuts_the_source_line():
    """来源标记被核对上限截掉后如果仍判通过对齐，这个用例会失败。"""
    from config import config

    answer = "五天\n\n参考来源：员工手册.txt 第2版 第3章"
    corpus = "五天 2 3 第3章"
    previous = config.agent.checker_max_tokens
    config.agent.checker_max_tokens = Pipeline._estimate_tokens("五天\n\n参考")
    try:
        ok, unmatched = check_citation(answer, corpus)
    finally:
        config.agent.checker_max_tokens = previous
    assert ok is False
    assert "来源" in unmatched


def test_brief_drops_the_whole_sentence_that_does_not_fit():
    """放不下的句子如果只把半句送进模型，这个用例会失败。"""
    from config import config
    from rag.agent import handoff_brief

    raw = json.dumps([{
        "content": "可见句。当天不可以申请。",
        "metadata": {"source": "备忘.txt", "chapter": "第4章", "version": 1},
        "source": "备忘.txt",
    }], ensure_ascii=False)
    previous = config.agent.compose_max_tokens
    config.agent.compose_max_tokens = Pipeline._estimate_tokens(
        "章节：第4章\n可见句。\n来源：备忘.txt 第1版 第4章"
    ) + 1
    try:
        brief = handoff_brief(raw)
    finally:
        config.agent.compose_max_tokens = previous
    assert brief == "章节：第4章\n可见句。\n来源：备忘.txt 第1版 第4章"


def test_brief_drops_a_sentence_that_would_lose_its_negation():
    """一句放不下时如果留下「当天」而丢掉「不可以」，这个用例会失败。"""
    from config import config
    from rag.agent import handoff_brief

    raw = json.dumps([{
        "content": "当天不可以申请。",
        "metadata": {"source": "备忘.txt", "chapter": "第4章", "version": 1},
        "source": "备忘.txt",
    }], ensure_ascii=False)
    previous = config.agent.compose_max_tokens
    config.agent.compose_max_tokens = Pipeline._estimate_tokens(
        "章节：第4章\n当天\n来源：备忘.txt 第1版 第4章"
    )
    try:
        brief = handoff_brief(raw)
    finally:
        config.agent.compose_max_tokens = previous
    assert "当天" not in brief
    assert "不可以" not in brief
    assert "第4章" in brief
    assert "备忘.txt" in brief


def test_roles_read_their_own_keys(monkeypatch):
    """协调者如果借了回答模型的 key，或回答模型借了摘要的 key，这个用例会失败。"""
    from config import config
    from rag.tools import lookup_knowledge, skip_lookup

    seen = []

    class FakeModel:
        def __init__(self, **kwargs):
            seen.append(kwargs)

        def bind_tools(self, tools, tool_choice=None):
            del tools, tool_choice
            return self

        def invoke(self, messages):
            del messages
            return type("Reply", (), {
                "tool_calls": [{"name": "skip_lookup", "args": {}}],
                "content": "摘要",
            })()

        def stream(self, messages):
            del messages
            yield type("Chunk", (), {"content": "好"})()

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    monkeypatch.setattr("langchain_openai.ChatOpenAI", FakeModel)
    monkeypatch.setattr(config.route, "api_key", "route-key-phase9")
    monkeypatch.setattr(config.llm, "api_key", "llm-key-phase9")
    monkeypatch.setattr(config.summary, "api_key", "summary-key-phase9")

    real_complete_tool_call(
        "你好",
        tools=[lookup_knowledge, skip_lookup],
        tool_choice="required",
    )
    from rag.agent import compose_answer
    from rag.memory import summarize_messages

    generated = compose_answer("年假", [], json.dumps([{
        "content": "员工每年年假为五天",
        "metadata": {"source": "员工手册.txt", "chapter": "第3章", "version": 2},
        "source": "员工手册.txt",
    }]))
    try:
        while True:
            next(generated)
    except StopIteration:
        pass
    summarize_messages([{"role": "user", "content": "你好"}])

    assert seen[0]["api_key"] == "route-key-phase9"
    assert seen[0]["extra_body"]["thinking"]["type"] == "disabled"
    assert seen[1]["api_key"] == "llm-key-phase9"
    assert seen[2]["api_key"] == "summary-key-phase9"
    assert seen[1]["api_key"] != seen[2]["api_key"]


def test_cited_leave_does_not_call_the_answer_model(engine, monkeypatch):
    """两份当前文档的年假如果改去调用回答模型，或丢掉第 2 版的五天，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        calls["model"] += 1
        yield "不该调用"
        return {"answer": "不该调用", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="budget-leave")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    frozen = (
        config.retrieve.top_k,
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
    )
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "预算年假库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("员工每年年假为三天。", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("员工每年年假为五天。", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("年假须提前申请。", {"source": "考勤制度.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "年假"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))
        assert calls["model"] == 0
        assert "五天" in done["answer"]
        assert "第2版" in done["answer"]
        assert "三天" not in done["answer"]
        assert frozen == (3, 20, 10, 0.7, 1200)
    finally:
        _wipe(engine, user_id)


def test_compose_brief_keeps_marks_and_leaves_the_original_on_the_handoff(engine, monkeypatch):
    """短文如果带上被截掉的句子、移交丢了原文，或短文写进了会话，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    seen = {}

    class FakeModel:
        def __init__(self, **kwargs):
            del kwargs

        def stream(self, messages):
            seen["messages"] = messages
            yield type("Chunk", (), {"content": "模型已经写完。"})()

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    with Session(engine) as session:
        user = AppUser(name="budget-brief")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    previous = config.agent.compose_max_tokens
    config.agent.compose_max_tokens = 19
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "预算短文库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk(
                "可见句。溢出句OVERFLOW9不会进入模型。",
                {"source": "备忘.txt", "chapter": "第4章"},
            )],
            [_vector(4)],
        )
        with engine.connect() as conn:
            chunks_before = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one()
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "短文"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "可见句在哪"},
        )) if item.get("done"))
        assert "模型已经写完" in done["answer"]
        blob = "\n".join(getattr(item, "content", "") or "" for item in seen["messages"])
        # 片段现在带起止标记，按标记取这一段，不再按旧的说明句切。
        from rag.agent import SEGMENT_CLOSE, SEGMENT_OPEN

        assert SEGMENT_OPEN in blob and SEGMENT_CLOSE in blob
        brief = blob.split(SEGMENT_OPEN, 1)[1].split(SEGMENT_CLOSE, 1)[0].strip()
        assert "第4章" in brief
        assert "备忘.txt" in brief
        assert "OVERFLOW9" not in brief
        assert Pipeline._estimate_tokens(brief) <= 19
        steps = _steps(engine, session_id, "可见句在哪")
        retrieval = next(item for item in steps["handoffs"] if item["role"] == "检索专员")
        assert "OVERFLOW9" in retrieval["original"]
        assert "score" not in retrieval["original"]
        with engine.connect() as conn:
            messages = conn.execute(
                text(
                    "SELECT content FROM chat_message WHERE session_id = :sid"
                ),
                {"sid": session_id},
            ).scalars().all()
            stored = "\n".join(messages)
            assert "OVERFLOW9" not in stored
            assert "章节：" not in stored
            assert conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one() == chunks_before
        assert (
            config.retrieve.top_k,
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
        ) == (3, 20, 10, 0.7, 1200)
    finally:
        config.agent.compose_max_tokens = previous
        _wipe(engine, user_id)


def _messages(engine, session_id):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT role, content FROM chat_message "
                "WHERE session_id = :sid ORDER BY created_at, id"
            ),
            {"sid": session_id},
        ).all()


def _trace_count(engine, session_id, query):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT count(*) FROM query_trace "
                "WHERE session_id = :sid AND query = :query"
            ),
            {"sid": session_id, "query": query},
        ).scalar_one()


def test_answer_model_retries_on_the_same_trace(engine, monkeypatch):
    """回答模型第一次失败如果另开一条 trace，或把两次原因叠在一起，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    calls = {"n": 0}

    class FakeModel:
        def __init__(self, **kwargs):
            del kwargs

        def stream(self, messages):
            del messages
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("第一次失败")
            yield type("Chunk", (), {"content": "固定句子"})()

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    with Session(engine) as session:
        user = AppUser(name="budget-retry")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "重试库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("可见句。", {"source": "备忘.txt", "chapter": "第4章"})],
            [_vector(4)],
        )
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "重试"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "可见句在哪"},
        )) if item.get("done"))
        assert "固定句子" in done["answer"]
        assert calls["n"] == 2
        assert _trace_count(engine, session_id, "可见句在哪") == 1
        messages = _messages(engine, session_id)
        assert [row.role for row in messages] == ["user", "assistant"]
        assert "第一次失败" not in messages[1].content
        steps = _steps(engine, session_id, "可见句在哪")
        answer_step = next(item for item in steps["handoffs"] if item["role"] == "回答模型")
        assert answer_step["attempts"] == 2
        assert answer_step["reason"] == ""
        assert answer_step["timed_out"] is False
        assert isinstance(answer_step["tokens"], int) and answer_step["tokens"] > 0
        assert answer_step["started_at"] <= answer_step["ended_at"]
        assert "第一次失败" not in json.dumps(answer_step, ensure_ascii=False)
    finally:
        _wipe(engine, user_id)


def test_timeout_zero_records_the_reason_without_a_second_retrieval(engine, monkeypatch):
    """超时如果再检索一次，或把 K 调大，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    class FakeModel:
        def __init__(self, **kwargs):
            del kwargs

        def stream(self, messages):
            del messages
            raise AssertionError("超时后仍调用了回答模型")

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    previous = config.agent.step_timeout_seconds
    config.agent.step_timeout_seconds = 0
    with Session(engine) as session:
        user = AppUser(name="budget-timeout")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "超时库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("可见句。", {"source": "备忘.txt", "chapter": "第4章"})],
            [_vector(4)],
        )
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "超时"},
        ).json()["id"]
        _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "可见句在哪"},
        ))
        steps = _steps(engine, session_id, "可见句在哪")
        answer_step = next(item for item in steps["handoffs"] if item["role"] == "回答模型")
        assert answer_step["timed_out"] is True
        assert answer_step["reason"] == "超时"
        assert steps["status"] == "超时"
        retrievals = [item for item in steps["handoffs"] if item["role"] == "检索专员" and item.get("executed")]
        assert len(retrievals) == 1
        assert config.retrieve.top_k == 3
        assert config.filter.min_score == 0.7
        assert _trace_count(engine, session_id, "可见句在哪") == 1
    finally:
        config.agent.step_timeout_seconds = previous
        _wipe(engine, user_id)


def test_disconnect_cancels_without_keeping_a_partial_answer(engine, monkeypatch, tmp_path):
    """断开生成如果把半句存成答复，或把还没确认的卡片改成已取消，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from rag.pg_vector_store import PgVectorStore

    class FakeModel:
        def __init__(self, **kwargs):
            del kwargs

        def stream(self, messages):
            del messages
            yield type("Chunk", (), {"content": "半句还没写完"})()
            yield type("Chunk", (), {"content": "写完了"})()

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    with Session(engine) as session:
        user = AppUser(name="budget-cancel")
        session.add(user)
        session.commit()
        user_id = user.id

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=PassReranker(), objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "取消库"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为三天。".encode(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
        )
        while process_next(engine, objects, embedder):
            pass
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("可见句。", {"source": "备忘.txt", "chapter": "第4章"})],
            [_vector(4)],
        )
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "取消"},
        ).json()["id"]
        pending = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "新版手册改了年假没有，按新版回答"},
        )) if item.get("done"))
        assert pending.get("pending") is True
        import anyio

        payload = json.dumps(
            {"query": "可见句在哪", "document": "备忘.txt"},
            ensure_ascii=False,
        ).encode()
        cookie = client.cookies.get("kb_session")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            "raw_path": f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages".encode(),
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"cookie", f"kb_session={cookie}".encode()),
            ],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 80),
        }
        delivered = {"body": False}
        release = anyio.Event()
        seen = {"partial": False}

        async def receive():
            if not delivered["body"]:
                delivered["body"] = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await release.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            body = message.get("body") or b""
            if "半句还没写完".encode() in body:
                seen["partial"] = True
                release.set()
                await anyio.sleep(3600)

        async def drive():
            with anyio.fail_after(5):
                await app(scope, receive, send)

        try:
            anyio.run(drive)
        except TimeoutError:
            pass
        assert seen["partial"] is True
        cancelled = _steps(engine, session_id, "可见句在哪")
        assert cancelled["status"] == "已取消"
        held = _steps(engine, session_id, "新版手册改了年假没有，按新版回答")
        assert held["status"] == "待确认"
        messages = _messages(engine, session_id)
        assert [row.role for row in messages] == ["user", "user"]
        assert all("半句还没写完" not in row.content for row in messages)
        assert all("写完了" not in row.content for row in messages)
    finally:
        _wipe(engine, user_id)


def test_failed_answer_model_returns_the_fragment_not_a_message(engine, monkeypatch, tmp_path):
    """回答模型失败如果编出天数、把原文写进会话，或把年假和未命中也降级，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from rag.pg_vector_store import PgVectorStore

    calls = {"n": 0}

    class FakeModel:
        def __init__(self, **kwargs):
            del kwargs

        def stream(self, messages):
            del messages
            calls["n"] += 1
            raise RuntimeError("地址不可用")

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    with Session(engine) as session:
        user = AppUser(name="budget-degrade")
        session.add(user)
        session.commit()
        user_id = user.id

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=PassReranker(), objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "降级库"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为三天。".encode(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "考勤制度.txt",
            "第1章 年假\n\n年假须提前申请。".encode(),
        )
        while process_next(engine, objects, embedder):
            pass
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "降级"},
        ).json()["id"]

        leave = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))
        assert "五天" in leave["answer"]
        assert "第2版" in leave["answer"]
        assert calls["n"] == 0
        assert "回答模型不可用" not in leave["answer"]

        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("备忘旧版为三天。DEGRADE3", {"source": "备忘.txt", "chapter": "第4章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("备忘当前版为五天。DEGRADE5", {"source": "备忘.txt", "chapter": "第4章"})],
            [_vector(4)],
        )
        with engine.connect() as conn:
            chunks_before = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one()
        degraded = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "备忘里的天数", "document": "备忘.txt"},
        )) if item.get("done"))
        assert degraded.get("not_found") is False
        assert degraded.get("unavailable") is not True
        assert degraded.get("notice") == "回答模型不可用，下面是检索到的原文"
        fragment_blob = json.dumps(degraded.get("fragments") or [], ensure_ascii=False)
        assert "DEGRADE5" in fragment_blob
        assert "第2版" in fragment_blob
        assert "DEGRADE3" not in fragment_blob
        assert calls["n"] == 2
        steps = _steps(engine, session_id, "备忘里的天数")
        assert steps.get("status") != "工具不可用"
        assert steps.get("not_found") is not True
        answer_step = next(item for item in steps["handoffs"] if item["role"] == "回答模型")
        assert answer_step["reason"] == "重试已用尽"
        assert answer_step["attempts"] == 2
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        card = next(item for item in detail["degraded"] if item["query"] == "备忘里的天数")
        assert card["notice"] == "回答模型不可用，下面是检索到的原文"
        assert "DEGRADE5" in json.dumps(card["fragments"], ensure_ascii=False)
        added = _messages(engine, session_id)
        user_rows = [row for row in added if row.content == "备忘里的天数"]
        assert len(user_rows) == 1
        degrade_index = added.index(user_rows[0])
        assert [row.role for row in added[degrade_index:]] == ["user"]
        assert all("DEGRADE5" not in row.content for row in added)
        assert all("回答模型不可用" not in row.content for row in added)
        with engine.connect() as conn:
            assert conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one() == chunks_before

        missing = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "库里没有的规定", "tag": "没有这个标签"},
        )) if item.get("done"))
        assert missing["not_found"] is True
        assert "未找到" in missing["answer"]
        assert missing.get("notice") != "回答模型不可用，下面是检索到的原文"

        pending = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "新版手册改了年假没有，按新版回答"},
        )) if item.get("done"))
        assert pending.get("pending") is True
        again = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert any(item["query"] == "新版手册改了年假没有，按新版回答" for item in again["pending"])
        assert all(
            item["role"] != "assistant" or "旧版原来是" not in item["content"]
            for item in again["messages"]
        )
        assert all(item["query"] != "年假有几天" for item in again["degraded"])
        assert all(item["query"] != "库里没有的规定" for item in again["degraded"])
    finally:
        _wipe(engine, user_id)


def _chunk_ids(engine, kb_id):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT id::text AS id, content FROM chunk WHERE kb_id = :kb"),
            {"kb": kb_id},
        ).all()


def _passing_segments(steps):
    checker = next(
        item for item in steps["handoffs"]
        if item["role"] == "核对专员" and item.get("handed") == "通过对齐"
    )
    return checker["segments"]


def test_degrade_fragment_keeps_the_chunk_id_out_of_the_source_line():
    """降级片段如果丢掉切片 id，或把 id 写进来源句子，这个用例会失败。"""
    from rag.agent import degrade_fragments

    fragments = degrade_fragments(json.dumps([{
        "id": "chunk-9",
        "content": "可见句。",
        "metadata": {"source": "备忘.txt", "chapter": "第4章", "version": 2},
        "source": "备忘.txt",
    }], ensure_ascii=False))
    assert fragments[0]["id"] == "chunk-9"
    assert fragments[0]["source"] == "备忘.txt 第2版 第4章"
    assert "chunk-9" not in fragments[0]["source"]


def test_cited_leave_records_the_current_chunk(engine, monkeypatch):
    """年假如果标上旧版切片、调用回答模型，或把切片 id 印进来源，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        calls["model"] += 1
        yield "不该调用"
        return {"answer": "不该调用", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="align-leave")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "对齐年假库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("员工每年年假为三天。", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("员工每年年假为五天。", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("年假须提前申请。", {"source": "考勤制度.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        rows = _chunk_ids(engine, kb_id)
        current_id = next(row.id for row in rows if "五天" in row.content)
        old_id = next(row.id for row in rows if "三天" in row.content)
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "对齐年假"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))
        assert calls["model"] == 0
        assert "五天" in done["answer"]
        assert "第2版" in done["answer"]
        assert "三天" not in done["answer"]
        assert current_id not in done["answer"]
        steps = _steps(engine, session_id, "年假有几天")
        matched = next(item for item in _passing_segments(steps) if item["id"] == current_id)
        assert matched["id"] == current_id
        assert matched["chapter"] == "第3章"
        assert matched["version"] == 2
        assert all(item["id"] != old_id for item in _passing_segments(steps))
        assert (
            config.retrieve.top_k,
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
        ) == (3, 20, 10, 0.7, 1200)
    finally:
        _wipe(engine, user_id)


def test_compose_drops_the_sentence_missing_from_the_fragment(engine, monkeypatch):
    """片段里没有的句子如果留在最终答复里，或切片 id 印进来源，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    class FakeModel:
        def __init__(self, **kwargs):
            del kwargs

        def stream(self, messages):
            del messages
            yield type("Chunk", (), {"content": "可见句。库里没有这句闲话。"})()

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    with Session(engine) as session:
        user = AppUser(name="align-drop")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "对齐删句库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("可见句。", {"source": "备忘.txt", "chapter": "第4章"})],
            [_vector(4)],
        )
        chunk_id = next(row.id for row in _chunk_ids(engine, kb_id) if "可见句" in row.content)
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "删句"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "可见句在哪"},
        )) if item.get("done"))
        assert "可见句" in done["answer"]
        assert "闲话" not in done["answer"]
        assert chunk_id not in done["answer"]
        assert "参考来源：" in done["answer"]
        steps = _steps(engine, session_id, "可见句在哪")
        matched = next(item for item in _passing_segments(steps) if item["id"] == chunk_id)
        assert matched["chapter"] == "第4章"
        assert matched["version"] == 1
        assert (
            config.retrieve.top_k,
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
        ) == (3, 20, 10, 0.7, 1200)
    finally:
        _wipe(engine, user_id)


def test_preamble_that_contains_the_fragment_records_the_chunk(engine, monkeypatch):
    """模型把片段嵌进更长的一句时，如果没标上这块，或把闲话留下，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    class FakeModel:
        def __init__(self, **kwargs):
            del kwargs

        def stream(self, messages):
            del messages
            yield type("Chunk", (), {"content": "根据备忘：可见句。库里没有这句闲话。"})()

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    with Session(engine) as session:
        user = AppUser(name="align-preamble")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "对齐嵌句库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("可见句。", {"source": "备忘.txt", "chapter": "第4章"})],
            [_vector(4)],
        )
        chunk_id = next(row.id for row in _chunk_ids(engine, kb_id) if "可见句" in row.content)
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "嵌句"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "可见句在哪"},
        )) if item.get("done"))
        assert "根据备忘：可见句。" in done["answer"]
        assert "闲话" not in done["answer"]
        assert chunk_id not in done["answer"]
        matched = next(item for item in _passing_segments(_steps(engine, session_id, "可见句在哪")) if item["id"] == chunk_id)
        assert matched["chapter"] == "第4章"
        assert matched["version"] == 1
    finally:
        _wipe(engine, user_id)


def test_sentence_outside_the_fragment_is_not_given_a_chunk_id(engine, monkeypatch):
    """整段都对不上、又没有数字时如果编一个切片 id，或再检索一次，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    class FakeModel:
        def __init__(self, **kwargs):
            del kwargs

        def stream(self, messages):
            del messages
            yield type("Chunk", (), {"content": "今天天气不错。"})()

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    with Session(engine) as session:
        user = AppUser(name="align-miss")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "对齐未通过库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("可见句。", {"source": "备忘.txt", "chapter": "第4章"})],
            [_vector(4)],
        )
        chunk_id = next(row.id for row in _chunk_ids(engine, kb_id) if "可见句" in row.content)
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "未通过"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "可见句在哪"},
        )) if item.get("done"))
        assert "今天天气不错" in done["answer"]
        assert "知识库片段对不上这句引用" not in done["answer"]
        assert chunk_id not in done["answer"]
        steps = _steps(engine, session_id, "可见句在哪")
        assert steps["status"] == "已答复"
        checker = next(item for item in steps["handoffs"] if item["role"] == "核对专员")
        assert checker["handed"] == "通过对齐"
        assert not checker.get("segments")
        retrievals = [
            item for item in steps["handoffs"]
            if item["role"] == "检索专员" and item.get("executed")
        ]
        assert len(retrievals) == 1
        assert (
            config.retrieve.top_k,
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
        ) == (3, 20, 10, 0.7, 1200)
    finally:
        _wipe(engine, user_id)


def test_code_missing_from_the_fragment_is_not_kept(engine, monkeypatch):
    """片段里没有的编码如果留在最终答复里，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    class FakeModel:
        def __init__(self, **kwargs):
            del kwargs

        def stream(self, messages):
            del messages
            yield type("Chunk", (), {"content": "编码 GHOSTCODE"})()

    monkeypatch.setattr("rag.agent.ChatOpenAI", FakeModel)
    with Session(engine) as session:
        user = AppUser(name="align-code")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "对齐编码库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("编码 PHASE9KEEP", {"source": "备忘.txt", "chapter": "第4章"})],
            [_vector(4)],
        )
        chunk_id = next(row.id for row in _chunk_ids(engine, kb_id) if "PHASE9KEEP" in row.content)
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "编码"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "编码是什么"},
        )) if item.get("done"))
        assert "GHOSTCODE" not in done["answer"]
        assert "PHASE9KEEP" in done["answer"]
        assert "参考来源：" in done["answer"]
        assert chunk_id not in done["answer"]
        steps = _steps(engine, session_id, "编码是什么")
        assert steps["status"] == "已答复"
        assert any(
            item["role"] == "核对专员" and "GHOSTCODE" in str(item.get("handed"))
            for item in steps["handoffs"]
        )
        matched = next(item for item in _passing_segments(steps) if item["id"] == chunk_id)
        assert matched["chapter"] == "第4章"
        assert matched["version"] == 1
        assert (
            config.retrieve.top_k,
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
        ) == (3, 20, 10, 0.7, 1200)
    finally:
        _wipe(engine, user_id)
