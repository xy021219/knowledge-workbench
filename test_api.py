"""会话和问答 API。库 A 的会话不能引用库 B，采购工具不出现在这条 API 上。"""

import json
import os

import pytest

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")
from sqlalchemy import text
from sqlalchemy.orm import Session

from db.models import AppUser, KnowledgeBase, KbMember
from rag.text_splitter import Chunk
from test_pg_store import _engine, _vector, _wipe


class ScriptedEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_query(self, text: str) -> list[float]:
        del text
        self.calls += 1
        return _vector(4)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self.embed_query(text) for text in texts]


class PassReranker:
    def rerank(self, query, candidates):
        del query
        for item in candidates:
            item.score = 1.0
        return candidates


@pytest.fixture(autouse=True)
def _scripted_tool_call(monkeypatch):
    """普通提问的函数调用默认返回当前问句。单测要检查入参时再换掉这一处。"""

    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query}}]

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    _stub_mcp_client(monkeypatch)


def _stub_mcp_client(monkeypatch):
    """提问用例走宿主桩。桩按这次请求的检索器返回，不启动 MCP 服务。"""
    from rag.mcp_host import local_call_tool
    from rag.mcp_server import COMPARE_DESCRIPTION, RAG_DESCRIPTION

    def list_tools():
        return [
            {"name": "rag_retrieve", "description": RAG_DESCRIPTION},
            {"name": "compare_points", "description": COMPARE_DESCRIPTION},
        ]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        return local_call_tool(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)

    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，接口用例未跑：{exc}")
    yield eng
    eng.dispose()


def _login(client, engine, user_id, password="right-pass"):
    from rag.passwords import set_password

    with Session(engine) as session:
        user = session.get(AppUser, user_id)
        set_password(user, password)
        name = user.name
        session.commit()
    from rag.authz import ACCOUNT_CREATE, KB_CREATE, grant_global
    with Session(engine) as session:
        grant_global(session, user_id, [KB_CREATE, ACCOUNT_CREATE])
        session.commit()
    response = client.post("/api/login", json={"name": name, "password": password})
    assert response.status_code == 200, response.text
    return response


def _events(response) -> list[dict]:
    found = []
    for block in response.text.split("\n\n"):
        line = block.strip()
        if line.startswith("data:"):
            found.append(json.loads(line[len("data:"):].strip()))
    return found


def test_api_agent_excludes_procurement_tools():
    """问答 API 如果还挂着采购模拟工具，这个用例会失败。"""
    from rag.agent import Agent

    class Retriever:
        def to_tool(self, **kwargs):
            del kwargs
            from langchain.tools import tool

            @tool("rag_retrieve")
            def rag_retrieve(query: str) -> str:
                """从当前知识库检索文档。"""
                return query

            return rag_retrieve

    api_names = [item.name for item in Agent(Retriever(), include_sim_tools=False).tools()]
    assert api_names == ["rag_retrieve"]
    gradio_names = [item.name for item in Agent(Retriever()).tools()]
    assert "rag_retrieve" in gradio_names
    assert "query_material" in gradio_names


def test_not_found_marker_is_recognized():
    """工具返回 not_found 时如果被当成普通正文，这个用例会失败。"""
    from rag.agent import tool_output_is_not_found

    assert tool_output_is_not_found(
        '{"not_found": true, "message": "知识库中未找到与问题相关的内容"}'
    )
    assert not tool_output_is_not_found('[{"content": "有内容", "source": "a.txt"}]')


def test_empty_retrieval_does_not_call_the_model():
    """没有命中时如果还去调用大模型，这个用例会失败。"""
    from rag.api import agent_answerer

    class Retriever:
        def to_tool(self, **kwargs):
            del kwargs

            class Tool:
                def invoke(self, payload):
                    del payload
                    return '{"not_found": true, "message": "知识库中未找到与问题相关的内容"}'

            return Tool()

    generated = agent_answerer(Retriever(), "这里什么都没有", [{"role": "user", "content": "口令 ALPHA"}])
    pieces = []
    try:
        while True:
            pieces.append(next(generated))
    except StopIteration as stop:
        result = stop.value
    text = "".join(piece for piece in pieces if isinstance(piece, str))
    assert "未找到" in text
    assert {"status": "未找到"} in pieces
    assert result["not_found"] is True
    assert result["sources"] == []


def test_two_kbs_stay_separate_and_sessions_keep_memory_boundary(engine):
    """对库 A 提问如果出现库 B 的章节，或历史里混进了文档切片，这个用例会失败。"""
    from fastapi.testclient import TestClient
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore

    with Session(engine) as session:
        user = AppUser(name="api-owner")
        other = AppUser(name="api-other")
        session.add_all([user, other])
        session.flush()
        hidden = KnowledgeBase(name="别人的库", owner_id=other.id)
        session.add(hidden)
        session.flush()
        from rag.authz import ROLE_ADMIN, add_member, ensure_library_roles
        ensure_library_roles(session, hidden.id)
        add_member(session, hidden.id, other.id, ROLE_ADMIN)
        session.commit()
        user_id = user.id
        other_id = other.id
        hidden_id = str(hidden.id)

    seen = {}

    def answerer(retriever, query, history):
        seen["history"] = list(history)
        seen["query"] = query
        raw = retriever.to_tool().invoke({"query": query})
        data = json.loads(raw)
        if isinstance(data, dict) and data.get("not_found"):
            text = data["message"]
            yield text
            return {"answer": text, "sources": [], "not_found": True}
        text = " ".join(item["content"] for item in data)
        sources = []
        for item in data:
            if item.get("source") and item["source"] not in sources:
                sources.append(item["source"])
        yield text
        return {"answer": text, "sources": sources, "not_found": False}

    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        answerer=answerer,
        reranker=PassReranker(),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        created = client.post("/api/knowledge-bases", json={"name": "库A"})
        assert created.status_code == 200
        kb_a = created.json()["id"]
        kb_b = client.post("/api/knowledge-bases", json={"name": "库B"}).json()["id"]
        listed = client.get("/api/knowledge-bases").json()
        names = {item["name"] for item in listed}
        assert "库A" in names and "库B" in names
        assert hidden_id not in {item["id"] for item in listed}
        assert client.post("/api/knowledge-bases", json={"name": "  "}).status_code == 400

        first = client.post(f"/api/knowledge-bases/{kb_a}/sessions", json={"name": "先建"}).json()
        second = client.post(f"/api/knowledge-bases/{kb_a}/sessions", json={"name": "后建"}).json()
        assert client.patch(
            f"/api/knowledge-bases/{kb_a}/sessions/{first['id']}",
            json={"pinned": True},
        ).status_code == 200
        sessions = client.get(f"/api/knowledge-bases/{kb_a}/sessions").json()
        assert sessions[0]["id"] == first["id"]
        assert sessions[0]["pinned"] is True
        assert [item["id"] for item in sessions] == [first["id"], second["id"]]

        renamed = client.patch(
            f"/api/knowledge-bases/{kb_a}/sessions/{second['id']}",
            json={"name": "改名"},
        ).json()
        assert renamed["name"] == "改名"
        opened = client.get(f"/api/knowledge-bases/{kb_a}/sessions/{second['id']}").json()
        assert opened["name"] == "改名"
        assert opened["messages"] == []

        from rag.pg_memory import PgMemoryStore
        PgMemoryStore(kb_a, user_id, engine).add_message(second["id"], "user", "上次说到口令 ALPHA")

        PgVectorStore(kb_a, user_id, engine).write_chunks(
            [Chunk("库A独有句子 AWONLY", {"source": "a.txt", "chapter": "第9章", "section": "9.1"})],
            [_vector(4)],
        )
        PgVectorStore(kb_b, user_id, engine).write_chunks(
            [Chunk("库B独有句子 BWONLY", {"source": "b.txt", "chapter": "第8章"})],
            [_vector(4)],
        )

        denied = client.post(
            f"/api/knowledge-bases/{kb_b}/sessions/{second['id']}/messages",
            json={"query": "AWONLY 在哪一章"},
        )
        assert denied.status_code == 404

        response = client.post(
            f"/api/knowledge-bases/{kb_a}/sessions/{second['id']}/messages",
            json={"query": "AWONLY 在哪一章"},
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _events(response)
        done = events[-1]
        assert done["done"] is True
        assert done["not_found"] is False
        assert "第9章" in done["answer"]
        assert "AWONLY" in done["answer"]
        assert "BWONLY" not in done["answer"]
        assert "第8章" not in done["answer"]
        history_text = " ".join(item.get("content", "") for item in seen["history"])
        assert "ALPHA" in history_text
        assert "AWONLY" not in history_text
        assert "BWONLY" not in history_text

        messages = client.get(f"/api/knowledge-bases/{kb_a}/sessions/{second['id']}").json()["messages"]
        assert [item["role"] for item in messages] == ["user", "user", "assistant"]
        assert messages[-1]["content"] == done["answer"]

        kb_empty = client.post("/api/knowledge-bases", json={"name": "空库"}).json()["id"]
        empty_session = client.post(
            f"/api/knowledge-bases/{kb_empty}/sessions",
            json={"name": "空库会话"},
        ).json()
        empty = client.post(
            f"/api/knowledge-bases/{kb_empty}/sessions/{empty_session['id']}/messages",
            json={"query": "这里什么都没有"},
        )
        empty_done = _events(empty)[-1]
        assert empty_done["not_found"] is True
        assert "未找到" in empty_done["answer"]

        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT steps::text FROM query_trace WHERE kb_id = :kb"),
                {"kb": kb_a},
            ).scalars().all()
        assert rows
        assert all("BWONLY" not in item for item in rows)

        assert client.delete(f"/api/knowledge-bases/{kb_a}/sessions/{first['id']}").status_code == 204
        left = client.get(f"/api/knowledge-bases/{kb_a}/sessions").json()
        assert [item["id"] for item in left] == [second["id"]]
        assert client.get(f"/api/knowledge-bases/{kb_a}/sessions/{first['id']}").status_code == 404
    finally:
        _wipe(engine, user_id)
        _wipe(engine, other_id)


def test_upload_replace_and_delete_stay_on_the_api(engine, tmp_path):
    """上传如果在请求里做了向量化，或删除没有审计，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.object_store import LocalObjectStore

    with Session(engine) as session:
        user = AppUser(name="upload-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    embedder = ScriptedEmbedder()
    app = create_app(
        engine,
        user_id,
        embedding_model=embedder,
        answerer=None,
        objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "上传库"}).json()["id"]
        rejected = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.exe", b"nope", "application/octet-stream")},
        )
        assert rejected.status_code == 400

        first = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "旧标记 OLDTOKEN".encode(), "text/plain")},
        )
        assert first.status_code == 200
        assert first.json()["filename"] == "note.txt"
        assert first.json()["job_id"]
        docs = client.get(f"/api/knowledge-bases/{kb_id}/documents").json()
        assert [item["filename"] for item in docs] == ["note.txt"]
        assert docs[0]["status"] == "queued"
        jobs = client.get(f"/api/knowledge-bases/{kb_id}/jobs").json()
        assert len(jobs) == 1
        assert jobs[0]["status"] == "queued"

        second = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "新标记 NEWTOKEN".encode(), "text/plain")},
        )
        assert second.status_code == 200
        assert second.json()["job_id"] != first.json()["job_id"]
        docs = client.get(f"/api/knowledge-bases/{kb_id}/documents").json()
        assert len(docs) == 1
        assert docs[0]["version_no"] == 2
        assert embedder.calls == 0
        with engine.connect() as conn:
            chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert chunks == 0
        assert len(client.get(f"/api/knowledge-bases/{kb_id}/jobs").json()) == 2

        deleted = client.delete(f"/api/knowledge-bases/{kb_id}/documents/note.txt")
        assert deleted.status_code == 204
        assert client.get(f"/api/knowledge-bases/{kb_id}/documents").json() == []
        with engine.connect() as conn:
            action = conn.execute(
                text(
                    "SELECT action, object_type FROM audit_log "
                    "WHERE kb_id = :kb AND action = 'delete'"
                ),
                {"kb": kb_id},
            ).mappings().one()
        assert action["object_type"] == "document"
    finally:
        _wipe(engine, user_id)


def test_reader_cannot_write_and_owner_upload_stays_queued(engine, tmp_path):
    """只读成员如果能上传、删除或重试，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.object_store import LocalObjectStore

    with Session(engine) as session:
        user = AppUser(name="role-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    embedder = ScriptedEmbedder()
    app = create_app(
        engine,
        user_id,
        embedding_model=embedder,
        answerer=None,
        objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    reader_id = None
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "角色库"}).json()["id"]
        added = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": "只读甲", "role": "只读"},
        )
        assert added.status_code == 200
        reader_id = added.json()["user_id"]
        assert added.json()["role"] == "只读"
        reader = TestClient(app)
        _login(reader, engine, reader_id)

        listed = reader.get("/api/knowledge-bases").json()
        assert any(item["id"] == kb_id and item["role"] == "只读" for item in listed)

        rejected = reader.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "只读不该写入".encode(), "text/plain")},
        )
        assert rejected.status_code == 403
        assert client.get(f"/api/knowledge-bases/{kb_id}/documents").json() == []
        assert client.get(f"/api/knowledge-bases/{kb_id}/jobs").json() == []

        first = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "第一版".encode(), "text/plain")},
        )
        second = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "第二版".encode(), "text/plain")},
        )
        assert first.status_code == 200 and second.status_code == 200
        assert first.json()["job_id"] != second.json()["job_id"]
        docs = reader.get(f"/api/knowledge-bases/{kb_id}/documents").json()
        assert len(docs) == 1 and docs[0]["version_no"] == 2
        assert embedder.calls == 0

        assert reader.delete(
            f"/api/knowledge-bases/{kb_id}/documents/note.txt",
        ).status_code == 403
        assert reader.post(
            f"/api/knowledge-bases/{kb_id}/jobs/retry",
        ).status_code == 403
        assert len(client.get(f"/api/knowledge-bases/{kb_id}/documents").json()) == 1
        with engine.connect() as conn:
            jobs = conn.execute(
                text("SELECT count(*) FROM ingestion_job WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
            versions = conn.execute(
                text(
                    "SELECT count(*) FROM document_version WHERE document_id IN "
                    "(SELECT id FROM document WHERE kb_id = :kb)"
                ),
                {"kb": kb_id},
            ).scalar()
            audit = conn.execute(
                text(
                    "SELECT action, object_type FROM audit_log "
                    "WHERE kb_id = :kb AND action = 'member'"
                ),
                {"kb": kb_id},
            ).mappings().one()
        assert jobs == 2
        assert versions == 2
        assert audit["object_type"] == "kb_member"

        owner_session = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "所有者的会话"},
        ).json()["id"]
        reader_sessions = reader.get(
            f"/api/knowledge-bases/{kb_id}/sessions",
        ).json()
        assert owner_session not in {item["id"] for item in reader_sessions}
        assert reader.delete(
            f"/api/knowledge-bases/{kb_id}/sessions/{owner_session}",
        ).status_code == 404
    finally:
        _wipe(engine, user_id)
        if reader_id is not None:
            _wipe(engine, reader_id)


def test_citation_uses_current_version_chapter_and_page(engine, tmp_path):
    """来源只有文件名，或带上旧版本句子，或给没有页码的 TXT 编了页，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from test_tables import _docx

    with Session(engine) as session:
        user = AppUser(name="cite-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    seen = []

    def answerer(retriever, query, history):
        del history
        raw = retriever.to_tool().invoke({"query": query})
        data = json.loads(raw)
        if isinstance(data, dict) and data.get("not_found"):
            text = data["message"]
            yield text
            return {"answer": text, "sources": [], "not_found": True}
        assert list(data[0]) == ["content", "metadata", "score", "id", "source"]
        assert "version" in data[0]["metadata"]
        seen.append(data)
        from rag.tools import sources_from_tool_output

        yield "命中"
        return {"answer": "命中", "sources": sources_from_tool_output(raw), "not_found": False}

    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        answerer=answerer,
        reranker=PassReranker(),
        objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    objects = LocalObjectStore(tmp_path)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "引用库"}).json()["id"]
        old = tmp_path / "old.docx"
        new = tmp_path / "new.docx"
        _docx(old, "OLDCELL")
        _docx(new, "NEWCELL")
        submit_upload(engine, objects, kb_id, user_id, "sample.docx", old.read_bytes())
        while process_next(engine, objects, ScriptedEmbedder()):
            pass
        submit_upload(engine, objects, kb_id, user_id, "sample.docx", new.read_bytes())
        submit_upload(engine, objects, kb_id, user_id, "note.txt", "第1章 说明\n普通正文 TXTPAGE".encode())
        while process_next(engine, objects, ScriptedEmbedder()):
            pass

        session_id = client.post(f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "引用"}).json()["id"]
        table = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "NEWCELL 在哪一页"},
        ))[-1]
        hits = seen[0]
        matched = next(item for item in hits if "NEWCELL" in item["content"])
        assert matched["metadata"]["version"] == 2
        assert "第1章" in matched["metadata"]["chapter"]
        assert matched["metadata"]["page"] == 1
        assert all("OLDCELL" not in item["content"] for item in hits)
        joined = " ".join(table["sources"])
        assert "参考来源" in table["answer"]
        assert "sample.docx" in joined and "第2版" in joined and "第1章" in joined and "第1页" in joined
        assert "OLDCELL" not in table["answer"]

        plain = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "TXTPAGE 在哪一章"},
        ))[-1]
        text_hit = next(item for item in seen[1] if "TXTPAGE" in item["content"])
        assert text_hit["metadata"]["version"] == 1
        assert "第1章" in text_hit["metadata"]["chapter"]
        assert text_hit["metadata"].get("page") is None
        text_source = next(item for item in plain["sources"] if item.startswith("note.txt"))
        assert "第1版" in text_source and "第1章" in text_source
        assert "页" not in text_source

        empty_id = client.post("/api/knowledge-bases", json={"name": "没有文档的库"}).json()["id"]
        empty_session = client.post(
            f"/api/knowledge-bases/{empty_id}/sessions",
            json={"name": "空"},
        ).json()["id"]
        missing = _events(client.post(
            f"/api/knowledge-bases/{empty_id}/sessions/{empty_session}/messages",
            json={"query": "这里没有的规定"},
        ))[-1]
        assert missing["not_found"] is True
        assert missing["sources"] == []
        assert "参考来源" not in missing["answer"]
    finally:
        _wipe(engine, user_id)


def test_query_trace_records_hit_miss_and_keeps_kbs_apart(engine):
    """提问没有复盘，或无命中仍调用了模型，或复盘里出现另一个库，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import agent_answerer, create_app
    from rag.pg_vector_store import PgVectorStore

    with Session(engine) as session:
        user = AppUser(name="trace-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    calls = {"model": 0}

    class SplitReranker:
        def rerank(self, query, candidates):
            del query
            for item in candidates:
                if "MATTRACE9" in item.content:
                    item.score = 1.0
                elif "OTHERTRACE" in item.content:
                    item.score = 0.2
                else:
                    item.score = 0.95
            return sorted(candidates, key=lambda item: item.score, reverse=True)

    def answerer(retriever, query, history):
        del history
        raw = retriever.to_tool().invoke({"query": query})
        data = json.loads(raw)
        if isinstance(data, dict) and data.get("not_found"):
            text = data["message"]
            yield text
            return {"answer": text, "sources": [], "not_found": True}
        calls["model"] += 1
        yield "命中"
        return {"answer": "命中", "sources": [], "not_found": False}

    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        answerer=answerer,
        reranker=SplitReranker(),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    previous_k = config.retrieve.top_k
    config.retrieve.top_k = 1
    try:
        kb_a = client.post("/api/knowledge-bases", json={"name": "复盘库"}).json()["id"]
        kb_b = client.post("/api/knowledge-bases", json={"name": "另一个库"}).json()["id"]
        PgVectorStore(kb_a, user_id, engine).write_chunks(
            [Chunk("唯一编码 MATTRACE9 只在这一句", {"source": "part.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        PgVectorStore(kb_a, user_id, engine).write_chunks(
            [Chunk("同样相关 ALSOTRACE", {"source": "also.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        PgVectorStore(kb_a, user_id, engine).write_chunks(
            [Chunk("无关正文 OTHERTRACE", {"source": "noise.txt", "chapter": "第2章"})],
            [_vector(4)],
        )
        PgVectorStore(kb_b, user_id, engine).write_chunks(
            [Chunk("别库编码 OTHERKB9", {"source": "b.txt", "chapter": "第8章"})],
            [_vector(4)],
        )
        session_id = client.post(f"/api/knowledge-bases/{kb_a}/sessions", json={"name": "复盘"}).json()["id"]
        hit = _events(client.post(
            f"/api/knowledge-bases/{kb_a}/sessions/{session_id}/messages",
            json={"query": "MATTRACE9"},
        ))[-1]
        assert hit["not_found"] is False
        assert calls["model"] == 1

        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT query, steps::text AS steps FROM query_trace WHERE kb_id = :kb"),
                {"kb": kb_a},
            ).mappings().one()
        steps = json.loads(row["steps"])
        assert row["query"] == "MATTRACE9"
        assert steps["not_found"] is False
        assert any("MATTRACE9" in item["content"] for item in steps["recall"]["lexical"])
        assert all("OTHERTRACE" not in item["content"] for item in steps["recall"]["lexical"])
        assert all("ALSOTRACE" not in item["content"] for item in steps["recall"]["lexical"])
        assert any("OTHERTRACE" in item["content"] for item in steps["dropped"])
        assert steps["fused"] and "fusion_score" in steps["fused"][0]
        assert steps["reranked"] and "rerank_score" in steps["reranked"][0]
        assert len(steps["context"]) == 1
        assert "MATTRACE9" in steps["context"][0]["content"]
        blob = json.dumps(steps, ensure_ascii=False)
        assert "OTHERKB9" not in blob
        assert "第8章" not in blob

        empty_id = client.post("/api/knowledge-bases", json={"name": "空的复盘库"}).json()["id"]
        empty_session = client.post(
            f"/api/knowledge-bases/{empty_id}/sessions",
            json={"name": "空"},
        ).json()["id"]
        missing = _events(client.post(
            f"/api/knowledge-bases/{empty_id}/sessions/{empty_session}/messages",
            json={"query": "库里没有的规定"},
        ))[-1]
        assert missing["not_found"] is True
        assert calls["model"] == 1
        with engine.connect() as conn:
            miss = conn.execute(
                text("SELECT steps::text AS steps FROM query_trace WHERE kb_id = :kb"),
                {"kb": empty_id},
            ).mappings().one()
        miss_steps = json.loads(miss["steps"])
        assert miss_steps["not_found"] is True
        assert miss_steps["context"] == []

        removed = client.delete(f"/api/knowledge-bases/{kb_a}/sessions/{session_id}")
        assert removed.status_code == 204
        with engine.connect() as conn:
            left = conn.execute(
                text("SELECT count(*) FROM query_trace WHERE session_id = :sid"),
                {"sid": session_id},
            ).scalar()
        assert left == 0
        assert client.get(f"/api/knowledge-bases/{kb_a}/sessions/{session_id}").status_code == 404

        import rag.agent
        original_compose = rag.agent.compose_answer

        def explode(query, history, tool_output):
            del query, history, tool_output
            raise AssertionError("未命中仍调用了回答模型")

        rag.agent.compose_answer = explode
        try:
            generated = agent_answerer(type("R", (), {
                "to_tool": lambda self, **kwargs: type("T", (), {
                    "invoke": lambda self, payload: '{"not_found": true, "message": "知识库中未找到与问题相关的内容"}'
                })(),
            })(), "库里没有的规定", [])
            pieces = []
            try:
                while True:
                    pieces.append(next(generated))
            except StopIteration as stop:
                assert stop.value["not_found"] is True
            assert "未找到" in "".join(piece for piece in pieces if isinstance(piece, str))
            assert {"status": "未找到"} in pieces
        finally:
            rag.agent.compose_answer = original_compose
    finally:
        config.retrieve.top_k = previous_k
        _wipe(engine, user_id)


def test_document_tags_follow_the_document_not_the_version(engine, tmp_path):
    """标签如果跟着版本走、只读能改、或删除后还在，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.object_store import LocalObjectStore
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore
    from rag.pipeline import Pipeline
    from rag.retriever import Retriever
    from rag.text_splitter import Chunk

    with Session(engine) as session:
        user = AppUser(name="tag-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    reader_id = None
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "标签库"}).json()["id"]
        uploaded = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "第一版".encode(), "text/plain")},
        )
        assert uploaded.status_code == 200
        docs = client.get(f"/api/knowledge-bases/{kb_id}/documents").json()
        assert docs[0]["tags"] == []

        added = client.post(
            f"/api/knowledge-bases/{kb_id}/documents/note.txt/tags",
            json={"name": "手册"},
        )
        assert added.status_code == 200
        assert added.json()["tags"] == ["手册"]
        again = client.post(
            f"/api/knowledge-bases/{kb_id}/documents/note.txt/tags",
            json={"name": "手册"},
        )
        assert again.status_code == 200
        assert again.json()["tags"] == ["手册"]
        extra = client.post(
            f"/api/knowledge-bases/{kb_id}/documents/note.txt/tags",
            json={"name": "备忘"},
        )
        assert extra.json()["tags"] == ["手册", "备忘"]

        replaced = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "第二版".encode(), "text/plain")},
        )
        assert replaced.status_code == 200
        docs = client.get(f"/api/knowledge-bases/{kb_id}/documents").json()
        assert docs[0]["version_no"] == 2
        assert docs[0]["tags"] == ["手册", "备忘"]

        reader_id = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": "标签只读", "role": "只读"},
        ).json()["user_id"]
        reader = TestClient(app)
        _login(reader, engine, reader_id)
        visible = reader.get(f"/api/knowledge-bases/{kb_id}/documents").json()
        assert visible[0]["tags"] == ["手册", "备忘"]
        forbidden = reader.post(
            f"/api/knowledge-bases/{kb_id}/documents/note.txt/tags",
            json={"name": "制度"},
        )
        assert forbidden.status_code == 403
        forbidden_remove = reader.delete(
            f"/api/knowledge-bases/{kb_id}/documents/note.txt/tags/手册",
        )
        assert forbidden_remove.status_code == 403
        assert client.get(f"/api/knowledge-bases/{kb_id}/documents").json()[0]["tags"] == ["手册", "备忘"]

        removed = client.delete(f"/api/knowledge-bases/{kb_id}/documents/note.txt/tags/备忘")
        assert removed.status_code == 204
        assert client.get(f"/api/knowledge-bases/{kb_id}/documents").json()[0]["tags"] == ["手册"]

        store = PgVectorStore(kb_id, user_id, engine, embedding_model=ScriptedEmbedder())
        store.write_chunks(
            [Chunk("手册正文 TAGDOC", {"source": "note.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        lexical = PgLexicalStore(kb_id, engine)
        retriever = Retriever(ScriptedEmbedder(), store, bm25_store=lexical)
        retriever._pipeline = Pipeline(store, reranker=PassReranker(), bm25_store=lexical)
        found = json.loads(retriever.to_tool().invoke({"query": "TAGDOC"}))
        assert set(found[0]) == {"content", "metadata", "score", "id", "source"}

        assert client.delete(f"/api/knowledge-bases/{kb_id}/documents/note.txt").status_code == 204
        assert client.get(f"/api/knowledge-bases/{kb_id}/documents").json() == []
        with engine.connect() as conn:
            left = conn.execute(
                text("SELECT count(*) FROM document_tag WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert left == 0
    finally:
        _wipe(engine, user_id)
        if reader_id is not None:
            _wipe(engine, reader_id)


def _trace_hits(steps):
    found = []

    def walk(node):
        if isinstance(node, dict):
            if "content" in node and "source" in node:
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(steps)
    return found


def test_ask_scope_is_one_document_or_one_tag(engine):
    """限定如果还能搜到旧版本或另一份文件，或两种限定一起生效，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore
    from rag.tools import sources_from_tool_output

    with Session(engine) as session:
        user = AppUser(name="scope-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    calls = {"model": 0}

    class ScopeReranker:
        def rerank(self, query, candidates):
            score = 0.0 if "ZERO" in query else 1.0
            for item in candidates:
                item.score = score
            return candidates

    def answerer(retriever, query, history):
        del history
        tool = retriever.to_tool()
        assert tool.name == "rag_retrieve"
        raw = tool.invoke({"query": query})
        data = json.loads(raw)
        if isinstance(data, dict) and data.get("not_found"):
            text = data["message"]
            yield text
            return {"answer": text, "sources": [], "not_found": True}
        assert set(data[0]) == {"content", "metadata", "score", "id", "source"}
        calls["model"] += 1
        yield "命中"
        return {"answer": "命中", "sources": sources_from_tool_output(raw), "not_found": False}

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), answerer=answerer, reranker=ScopeReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    previous_k = config.retrieve.top_k
    frozen = (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.fallback_top_k,
    )
    config.retrieve.top_k = 1
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "限定库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("旧年假 OLDLEAVE 三天", {"source": "handbook.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [
                Chunk("新年假 NEWLEAVE 五天", {"source": "handbook.txt", "chapter": "第3章"}),
                Chunk("同一版 ALSOLEAVE", {"source": "handbook.txt", "chapter": "第4章"}),
            ],
            [_vector(4), _vector(4)],
        )
        store.write_chunks(
            [Chunk("说明 NOTEONLY 座位", {"source": "note.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        tagged = client.post(
            f"/api/knowledge-bases/{kb_id}/documents/handbook.txt/tags",
            json={"name": "手册"},
        )
        assert tagged.status_code == 200
        with engine.connect() as conn:
            chunks_before = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()

        session_id = client.post(f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "限定"}).json()["id"]
        rejected = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假", "document": "handbook.txt", "tag": "手册"},
        )
        assert rejected.status_code == 400
        assert client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["messages"] == []
        with engine.connect() as conn:
            traces = conn.execute(
                text("SELECT count(*) FROM query_trace WHERE session_id = :sid"),
                {"sid": session_id},
            ).scalar()
            chunks_after = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert traces == 0
        assert chunks_after == chunks_before

        open_hit = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "NOTEONLY NEWLEAVE"},
        ))[-1]
        assert open_hit["not_found"] is False
        open_steps = _steps(engine, session_id, "NOTEONLY NEWLEAVE")
        open_blob = json.dumps(open_steps, ensure_ascii=False)
        assert "NEWLEAVE" in open_blob
        assert "NOTEONLY" in open_blob
        assert "OLDLEAVE" not in open_blob

        scoped = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "NOTEONLY NEWLEAVE", "document": "handbook.txt"},
        ))[-1]
        assert scoped["not_found"] is False
        assert scoped["sources"]
        assert all(item.startswith("handbook.txt 第2版") for item in scoped["sources"])
        assert all("note.txt" not in item and "第1版" not in item for item in scoped["sources"])
        doc_steps = _steps(engine, session_id, "NOTEONLY NEWLEAVE")
        doc_hits = _trace_hits(doc_steps)
        assert doc_hits
        assert {item["source"] for item in doc_hits} == {"handbook.txt"}
        doc_blob = json.dumps(doc_steps, ensure_ascii=False)
        assert "NOTEONLY" not in doc_blob
        assert "OLDLEAVE" not in doc_blob
        assert "NEWLEAVE" in doc_blob
        assert len(doc_steps["context"]) == 1

        tagged_hit = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "NOTEONLY NEWLEAVE", "tag": "手册"},
        ))[-1]
        assert tagged_hit["not_found"] is False
        assert all(item.startswith("handbook.txt 第2版") for item in tagged_hit["sources"])
        tag_blob = json.dumps(_steps(engine, session_id, "NOTEONLY NEWLEAVE"), ensure_ascii=False)
        assert "NOTEONLY" not in tag_blob
        assert "OLDLEAVE" not in tag_blob

        missing = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假怎么规定", "tag": "没有这个标签"},
        ))[-1]
        assert missing["not_found"] is True
        assert "未找到" in missing["answer"]
        assert missing["sources"] == []
        miss_steps = _steps(engine, session_id, "年假怎么规定")
        assert miss_steps["not_found"] is True
        assert miss_steps["context"] == []
        assert calls["model"] == 3

        fallback = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "ZERO 年假", "document": "handbook.txt"},
        ))[-1]
        assert fallback["not_found"] is False
        assert fallback["sources"]
        assert all(item.startswith("handbook.txt 第2版") for item in fallback["sources"])
        fallback_steps = _steps(engine, session_id, "ZERO 年假")
        assert "OLDLEAVE" not in json.dumps(fallback_steps, ensure_ascii=False)
        assert "NOTEONLY" not in json.dumps(fallback_steps, ensure_ascii=False)
        assert fallback_steps["context"]
        kept = {item["id"] for item in fallback_steps["context"]}
        assert kept.isdisjoint({item["id"] for item in fallback_steps["dropped"]})

        assert (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.fallback_top_k,
        ) == frozen
    finally:
        config.retrieve.top_k = previous_k
        _wipe(engine, user_id)


def _steps(engine, session_id, query):
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT steps::text AS steps FROM query_trace "
                "WHERE session_id = :sid AND query = :query ORDER BY created_at"
            ),
            {"sid": session_id, "query": query},
        ).scalars().all()
    return json.loads(rows[-1])


def test_saved_compare_keeps_chapters_and_stays_out_of_search(engine, tmp_path):
    """对比如果编了章节、把旧版变成当前，或保存后能被问出来，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.object_store import LocalObjectStore
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore
    from rag.pipeline import Pipeline
    from rag.retriever import Retriever

    with Session(engine) as session:
        user = AppUser(name="compare-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    reader_id = None
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "对比库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [
                Chunk("总则下一条 KEEP2", {"source": "handbook.txt", "chapter": "第1章", "section": "1.1"}),
                Chunk("总则不变 SAMEKEEP", {"source": "handbook.txt", "chapter": "第1章", "section": "1.1"}),
                Chunk("旧年假三天 OLDDAYS3", {"source": "handbook.txt", "chapter": "第3章", "section": "3.1"}),
                Chunk("只在旧版 ONLYOLD", {"source": "handbook.txt", "chapter": "第2章", "section": "2.1"}),
            ],
            [_vector(4), _vector(4), _vector(4), _vector(4)],
        )
        store.write_chunks(
            [
                Chunk("总则不变 SAMEKEEP", {"source": "handbook.txt", "chapter": "第1章", "section": "1.1"}),
                Chunk("总则下一条 KEEP2", {"source": "handbook.txt", "chapter": "第1章", "section": "1.1"}),
                Chunk("新年假五天 NEWDAYS5", {"source": "handbook.txt", "chapter": "第3章", "section": "3.1"}),
                Chunk("只在新版 ONLYNEW", {"source": "handbook.txt", "chapter": "第5章", "section": "5.1"}),
            ],
            [_vector(4), _vector(4), _vector(4), _vector(4)],
        )
        store.write_chunks(
            [Chunk("另一份文件 OTHERFILE", {"source": "note.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        with engine.connect() as conn:
            chunks_before = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()

        preview = client.post(
            f"/api/knowledge-bases/{kb_id}/comparisons/preview",
            json={
                "left_filename": "handbook.txt",
                "left_version": 2,
                "right_filename": "handbook.txt",
                "right_version": 1,
            },
        )
        assert preview.status_code == 200
        body = preview.json()
        assert body["old_version"] == 1
        assert body["new_version"] == 2
        leave = _compare_point(body["points"], "OLDDAYS3")
        assert leave["old_chapter"] == "第3章"
        assert leave["new_chapter"] == "第3章"
        assert leave["old_section"] == "3.1"
        assert leave["new_section"] == "3.1"
        assert "三天" in leave["old_text"] and "OLDDAYS3" in leave["old_text"]
        assert "五天" in leave["new_text"] and "NEWDAYS5" in leave["new_text"]
        only_old = _compare_point(body["points"], "ONLYOLD")
        assert only_old["old_chapter"] == "第2章"
        assert only_old["new_chapter"] == ""
        assert only_old["new_text"] == ""
        only_new = _compare_point(body["points"], "ONLYNEW")
        assert only_new["new_chapter"] == "第5章"
        assert only_new["old_chapter"] == ""
        assert only_new["old_text"] == ""
        assert all("SAMEKEEP" not in item["old_text"] and "SAMEKEEP" not in item["new_text"] for item in body["points"])
        assert all("KEEP2" not in item["old_text"] and "KEEP2" not in item["new_text"] for item in body["points"])
        versions = client.get(f"/api/knowledge-bases/{kb_id}/documents/handbook.txt/versions")
        assert versions.status_code == 200
        assert [item["version_no"] for item in versions.json()] == [1, 2]
        assert [item["is_current"] for item in versions.json()] == [False, True]
        queued = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("handbook.txt", "还没入库".encode(), "text/plain")},
        )
        assert queued.status_code == 200
        not_ready = client.post(
            f"/api/knowledge-bases/{kb_id}/comparisons/preview",
            json={
                "left_filename": "handbook.txt",
                "left_version": 2,
                "right_filename": "handbook.txt",
                "right_version": 3,
            },
        )
        assert not_ready.status_code == 400

        different = client.post(
            f"/api/knowledge-bases/{kb_id}/comparisons/preview",
            json={
                "left_filename": "handbook.txt",
                "left_version": 1,
                "right_filename": "note.txt",
                "right_version": 1,
            },
        )
        assert different.status_code == 400
        same = client.post(
            f"/api/knowledge-bases/{kb_id}/comparisons/preview",
            json={
                "left_filename": "handbook.txt",
                "left_version": 2,
                "right_filename": "handbook.txt",
                "right_version": 2,
            },
        )
        assert same.status_code == 400

        saved = client.post(
            f"/api/knowledge-bases/{kb_id}/comparisons",
            json={
                "left_filename": "handbook.txt",
                "left_version": 1,
                "right_filename": "handbook.txt",
                "right_version": 2,
            },
        )
        assert saved.status_code == 200
        compare_id = saved.json()["id"]
        assert saved.json()["points"] == body["points"]
        listed = client.get(f"/api/knowledge-bases/{kb_id}/comparisons").json()
        assert [item["id"] for item in listed] == [compare_id]
        assert listed[0]["filename"] == "handbook.txt"
        assert listed[0]["old_version"] == 1
        assert listed[0]["new_version"] == 2
        store.write_chunks(
            [Chunk("第三版九天 V3DAYS", {"source": "handbook.txt", "chapter": "第3章", "section": "3.1"})],
            [_vector(4)],
        )
        opened = client.get(f"/api/knowledge-bases/{kb_id}/comparisons/{compare_id}")
        assert opened.status_code == 200
        again = _compare_point(opened.json()["points"], "OLDDAYS3")
        assert again == leave
        assert "V3DAYS" not in json.dumps(opened.json(), ensure_ascii=False)
        with engine.connect() as conn:
            chunks_after = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
            audits = conn.execute(
                text(
                    "SELECT action, object_type, object_id FROM audit_log WHERE kb_id = :kb"
                ),
                {"kb": kb_id},
            ).mappings().all()
            current = conn.execute(
                text(
                    "SELECT version_no FROM document_version "
                    "WHERE is_current AND document_id IN "
                    "(SELECT id FROM document WHERE kb_id = :kb AND filename = 'handbook.txt')"
                ),
                {"kb": kb_id},
            ).scalar()
        assert chunks_after == chunks_before + 1
        pairs = [(row["action"], row["object_type"]) for row in audits]
        assert ("replace", "document_version") in pairs
        compared = [row for row in audits if row["action"] == "compare"]
        assert len(compared) == 1
        assert compared[0]["object_type"] == "version_comparison"
        assert compared[0]["object_id"] == compare_id
        assert current == 4

        lexical = PgLexicalStore(kb_id, engine)
        vector = PgVectorStore(kb_id, user_id, engine, embedding_model=ScriptedEmbedder())
        retriever = Retriever(ScriptedEmbedder(), vector, bm25_store=lexical)
        retriever._pipeline = Pipeline(vector, reranker=PassReranker(), bm25_store=lexical)
        old_hit = retriever.to_tool().invoke({"query": "OLDDAYS3"})
        assert "OLDDAYS3" not in old_hit
        current_hit = json.loads(retriever.to_tool().invoke({"query": "V3DAYS"}))
        assert set(current_hit[0]) == {"content", "metadata", "score", "id", "source"}
        assert "V3DAYS" in current_hit[0]["content"]
        assert current_hit[0]["metadata"]["version"] == 4

        reader_id = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": "对比只读", "role": "只读"},
        ).json()["user_id"]
        reader = TestClient(app)
        _login(reader, engine, reader_id)
        visible = reader.get(f"/api/knowledge-bases/{kb_id}/comparisons/{compare_id}")
        assert visible.status_code == 200
        assert visible.json()["points"] == opened.json()["points"]
        rejected = reader.post(
            f"/api/knowledge-bases/{kb_id}/comparisons",
            json={
                "left_filename": "handbook.txt",
                "left_version": 1,
                "right_filename": "handbook.txt",
                "right_version": 2,
            },
        )
        assert rejected.status_code == 403
        assert client.get(f"/api/knowledge-bases/{kb_id}/comparisons/{compare_id}").json()["points"] == opened.json()["points"]
    finally:
        _wipe(engine, user_id)
        if reader_id is not None:
            _wipe(engine, reader_id)


def _compare_point(points, token):
    for item in points:
        if token in item["old_text"] or token in item["new_text"]:
            return item
    raise AssertionError(token)


def test_three_sample_sets_answer_from_the_new_handbook(engine, tmp_path):
    """样例年假如果还答出旧天数、短文档或说明，或编码没有进词法召回，这个用例会失败。"""
    from pathlib import Path

    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from rag.tools import sources_from_tool_output

    root = Path(__file__).resolve().parent
    samples = {
        "v1": root / "samples" / "handbook-v1.txt",
        "v2": root / "samples" / "handbook-v2.txt",
        "spec": root / "samples" / "spec.txt",
        "note": root / "samples" / "note.txt",
    }
    texts = {name: path.read_text(encoding="utf-8") for name, path in samples.items()}
    for text in texts.values():
        lowered = text.lower()
        assert "sk-" not in lowered
        assert "api_key" not in lowered
        assert "password" not in lowered
        assert "begin private" not in lowered
    assert "第3章" in texts["v1"] and "年假" in texts["v1"] and "三天" in texts["v1"]
    assert "第3章" in texts["v2"] and "年假" in texts["v2"] and "五天" in texts["v2"]
    assert "三天" not in texts["v2"]
    assert "PX200" in texts["spec"]
    assert "年假" not in texts["spec"] and "年假" not in texts["note"]
    assert "三天" not in texts["note"] and "五天" not in texts["note"] and "PX200" not in texts["note"]
    baseline = json.loads((root / "eval" / "baseline.json").read_text(encoding="utf-8"))
    assert [item["question"] for item in baseline["cases"]] == [
        "LEAVE9 在哪一章",
        "火星基地驻留代号 MXBASE9 怎么规定",
    ]

    with Session(engine) as session:
        user = AppUser(name="sample-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    seen = {}

    def answerer(retriever, query, history):
        del history
        raw = retriever.to_tool().invoke({"query": query})
        data = json.loads(raw)
        seen[query] = data
        if isinstance(data, dict) and data.get("not_found"):
            yield data["message"]
            return {"answer": data["message"], "sources": [], "not_found": True}
        assert set(data[0]) == {"content", "metadata", "score", "id", "source"}
        yield "命中"
        return {"answer": "命中", "sources": sources_from_tool_output(raw), "not_found": False}

    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        answerer=answerer,
        reranker=OverlapReranker(),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    objects = LocalObjectStore(tmp_path)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "样例库"}).json()["id"]
        uploads = [
            ("员工手册.txt", texts["v1"]),
            ("员工手册.txt", texts["v2"]),
            ("产品说明.txt", texts["spec"]),
            ("布告.txt", texts["note"]),
        ]
        for filename, text in uploads:
            submit_upload(engine, objects, kb_id, user_id, filename, text.encode("utf-8"))
            assert process_next(engine, objects, ScriptedEmbedder()) is True

        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "样例"},
        ).json()["id"]
        leave = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        ))
        done = next(item for item in leave if item.get("done"))
        assert done["not_found"] is False
        assert done["sources"]
        assert all(item.startswith("员工手册.txt 第2版") for item in done["sources"])
        hits = seen["年假有几天"]
        assert any("五天" in item["content"] for item in hits)
        assert all("三天" not in item["content"] for item in hits)
        assert all(item["source"] == "员工手册.txt" for item in hits)
        assert all(item["metadata"]["version"] == 2 for item in hits)
        assert all("布告.txt" not in item["source"] for item in hits)
        assert all("产品说明.txt" not in item["source"] for item in hits)

        code = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "PX200 怎么处理"},
        ))
        code_done = next(item for item in code if item.get("done"))
        assert code_done["not_found"] is False
        assert any(item.startswith("产品说明.txt") for item in code_done["sources"])
        traces = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces").json()
        lexical = next(item for item in traces if item["query"] == "PX200 怎么处理")
        assert any("PX200" in hit["content"] for hit in lexical["steps"]["recall"]["lexical"])
    finally:
        _wipe(engine, user_id)


def test_two_current_documents_are_cited_in_separate_segments(engine, monkeypatch):
    """两份当前文档如果还挤在同一行来源里，或限定后带出另一份文件，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore
    from rag.tools import sources_from_tool_output

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history
        calls["model"] += 1
        data = json.loads(tool_output)
        assert list(data[0]) == ["content", "metadata", "score", "id", "source"]
        yield "命中"
        return {"answer": "命中", "sources": sources_from_tool_output(tool_output), "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="segment-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        reranker=PassReranker(),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    frozen = (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.fallback_top_k,
        config.retrieve.top_k,
    )
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "分段库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("旧年假 OLDDAYS3 三天", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("新年假 NEWDAYS5 五天", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("说明编码 PXSEGMENT", {"source": "产品说明.txt", "chapter": "第2章"})],
            [_vector(4)],
        )
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "分段"},
        ).json()["id"]
        both = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "NEWDAYS5 PXSEGMENT"},
        ))
        done = next(item for item in both if item.get("done"))
        assert done["not_found"] is False
        assert calls["model"] == 0
        answer = done["answer"]
        assert "OLDDAYS3" not in answer
        assert "不一致" not in answer
        lines = [line for line in answer.splitlines() if line.startswith("参考来源：")]
        assert sorted(lines) == [
            "参考来源：产品说明.txt 第1版 第2章",
            "参考来源：员工手册.txt 第2版 第3章",
        ]
        assert all(line.count(".txt") == 1 for line in lines)
        for token, cite in (
            ("NEWDAYS5", "参考来源：员工手册.txt 第2版 第3章"),
            ("PXSEGMENT", "参考来源：产品说明.txt 第1版 第2章"),
        ):
            body = answer[:answer.index(cite)].rsplit("参考来源：", 1)[-1]
            assert token in body
            assert "[" not in body
            other = "PXSEGMENT" if token == "NEWDAYS5" else "NEWDAYS5"
            assert other not in body

        scoped = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假", "document": "员工手册.txt"},
        ))
        scoped_done = next(item for item in scoped if item.get("done"))
        assert calls["model"] == 1
        assert "产品说明.txt" not in scoped_done["answer"]
        assert "OLDDAYS3" not in scoped_done["answer"]
        assert "PXSEGMENT" not in scoped_done["answer"]
        assert scoped_done["answer"].count("参考来源：") == 1
        assert "员工手册.txt 第2版" in scoped_done["answer"]
        traces = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces").json()
        scoped_trace = next(item for item in traces if item["query"] == "年假")
        traced = json.dumps(scoped_trace["steps"], ensure_ascii=False)
        assert "PXSEGMENT" not in traced
        assert "OLDDAYS3" not in traced
        assert "产品说明.txt" not in traced

        missing = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "不存在的标签", "tag": "没有这个标签"},
        ))
        missing_done = next(item for item in missing if item.get("done"))
        assert missing_done["not_found"] is True
        assert "未找到" in missing_done["answer"]
        assert calls["model"] == 1
        assert frozen == (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.fallback_top_k,
            config.retrieve.top_k,
        )
    finally:
        _wipe(engine, user_id)


def test_conflicting_current_documents_are_quoted_side_by_side(engine, monkeypatch):
    """两份当前文档天数不同时如果只留一边、选边，或把冲突存成切片，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.pg_vector_store import PgVectorStore

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        calls["model"] += 1
        yield "命中"
        return {"answer": "命中", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="conflict-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        reranker=OverlapReranker(),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    frozen = (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.fallback_top_k,
        config.retrieve.top_k,
    )
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "冲突库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("员工每年年假为九天。 OLDDAYS9", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("员工每年年假为五天。", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("员工每年年假为三天。", {"source": "考勤制度.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("会议室位于二楼东侧。", {"source": "布告.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        with engine.connect() as conn:
            chunks_before = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one()
            docs_before = conn.execute(
                text("SELECT count(*) FROM document WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one()
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "冲突"},
        ).json()["id"]
        both = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        ))
        done = next(item for item in both if item.get("done"))
        answer = done["answer"]
        assert done["not_found"] is False
        assert calls["model"] == 0
        assert "员工每年年假为五天。" in answer
        assert "员工每年年假为三天。" in answer
        assert "两边不一致。" in answer
        assert "OLDDAYS9" not in answer
        assert "九天" not in answer
        lines = [line for line in answer.splitlines() if line.startswith("参考来源：")]
        assert sorted(lines) == [
            "参考来源：员工手册.txt 第2版 第3章",
            "参考来源：考勤制度.txt 第1版 第1章",
        ]
        assert answer.index("员工每年年假为五天。") < answer.index("两边不一致。")
        assert answer.index("员工每年年假为三天。") < answer.index("两边不一致。")
        assert "应以" not in answer
        assert "正确" not in answer

        alone = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "会议室在哪"},
        ))
        alone_done = next(item for item in alone if item.get("done"))
        assert calls["model"] == 1
        assert "不一致" not in alone_done["answer"]
        assert "三天" not in alone_done["answer"]
        assert "五天" not in alone_done["answer"]
        assert "九天" not in alone_done["answer"]
        with engine.connect() as conn:
            assert conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one() == chunks_before
            assert conn.execute(
                text("SELECT count(*) FROM document WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one() == docs_before
        assert frozen == (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.fallback_top_k,
            config.retrieve.top_k,
        )
    finally:
        _wipe(engine, user_id)


def _audit_rows(engine, kb_id):
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT action, object_type, object_id, user_id::text AS user_id "
                "FROM audit_log WHERE kb_id = :kb ORDER BY created_at, id"
            ),
            {"kb": kb_id},
        ).mappings().all()


def test_retry_and_saved_comparison_write_audit(engine, tmp_path):
    """重跑或保存对比没有审计、重跑新建了版本，或只读也被记上一笔，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.ingest import process_next
    from rag.object_store import LocalObjectStore
    from rag.pg_vector_store import PgVectorStore

    class FailEmbedder:
        def __init__(self):
            self.fail = True

        def embed_query(self, text):
            del text
            return _vector(4)

        def embed(self, texts):
            if self.fail:
                raise RuntimeError("嵌入服务不可用")
            return [_vector(4) for _ in texts]

    def answerer(retriever, query, history):
        del retriever, query, history
        yield "命中"
        return {"answer": "命中", "sources": [], "not_found": False}

    with Session(engine) as session:
        user = AppUser(name="audit-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    embedder = FailEmbedder()
    objects = LocalObjectStore(tmp_path)
    app = create_app(
        engine,
        user_id,
        embedding_model=embedder,
        answerer=answerer,
        objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    reader_id = None
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "审计库"}).json()["id"]
        uploaded = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("bad.txt", "失败样本 AUDITFAIL".encode(), "text/plain")},
        )
        assert uploaded.status_code == 200
        job_id = uploaded.json()["job_id"]
        with engine.connect() as conn:
            versions_before = conn.execute(
                text(
                    "SELECT count(*) FROM document_version WHERE document_id IN "
                    "(SELECT id FROM document WHERE kb_id = :kb AND filename = 'bad.txt')"
                ),
                {"kb": kb_id},
            ).scalar_one()
        assert process_next(engine, objects, embedder) is True
        assert client.get(f"/api/knowledge-bases/{kb_id}/jobs").json()[0]["status"] == "failed"
        embedder.fail = False
        retried = client.post(f"/api/knowledge-bases/{kb_id}/jobs/retry")
        assert retried.status_code == 200
        assert retried.json()["count"] == 1
        with engine.connect() as conn:
            versions_after = conn.execute(
                text(
                    "SELECT count(*) FROM document_version WHERE document_id IN "
                    "(SELECT id FROM document WHERE kb_id = :kb AND filename = 'bad.txt')"
                ),
                {"kb": kb_id},
            ).scalar_one()
        assert versions_after == versions_before == 1
        rows = _audit_rows(engine, kb_id)
        assert [(row["action"], row["object_type"]) for row in rows] == [
            ("upload", "document_version"),
            ("retry", "ingestion_job"),
        ]
        retry_row = rows[1]
        assert retry_row["object_id"] == job_id
        assert retry_row["user_id"] == str(user_id)
        assert process_next(engine, objects, embedder) is True
        assert client.get(f"/api/knowledge-bases/{kb_id}/jobs").json()[0]["status"] == "ready"
        assert [(row["action"], row["object_type"]) for row in _audit_rows(engine, kb_id)] == [
            ("upload", "document_version"),
            ("retry", "ingestion_job"),
        ]

        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("旧年假三天 AUDITOLD", {"source": "handbook.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("新年假五天 AUDITNEW", {"source": "handbook.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        with engine.connect() as conn:
            chunks_before = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one()
        saved = client.post(
            f"/api/knowledge-bases/{kb_id}/comparisons",
            json={
                "left_filename": "handbook.txt",
                "left_version": 1,
                "right_filename": "handbook.txt",
                "right_version": 2,
            },
        )
        assert saved.status_code == 200
        compare_id = saved.json()["id"]
        points = saved.json()["points"]
        compare_rows = [row for row in _audit_rows(engine, kb_id) if row["action"] == "compare"]
        assert len(compare_rows) == 1
        assert compare_rows[0]["object_type"] == "version_comparison"
        assert compare_rows[0]["object_id"] == compare_id
        assert compare_rows[0]["user_id"] == str(user_id)
        opened = client.get(f"/api/knowledge-bases/{kb_id}/comparisons/{compare_id}")
        assert opened.status_code == 200
        assert opened.json()["points"] == points
        assert len(_audit_rows(engine, kb_id)) == 3
        with engine.connect() as conn:
            assert conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar_one() == chunks_before
            assert conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb AND content LIKE :token"),
                {"kb": kb_id, "token": f"%{compare_id}%"},
            ).scalar_one() == 0

        deleted = client.delete(f"/api/knowledge-bases/{kb_id}/documents/bad.txt")
        assert deleted.status_code == 204
        actions = [(row["action"], row["object_type"]) for row in _audit_rows(engine, kb_id)]
        assert ("upload", "document_version") in actions
        assert ("delete", "document") in actions
        assert ("retry", "ingestion_job") in actions
        assert ("compare", "version_comparison") in actions

        before_quiet = len(_audit_rows(engine, kb_id))
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "审计"},
        ).json()["id"]
        asked = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假", "document": "handbook.txt"},
        )
        assert asked.status_code == 200
        messages = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}"
        ).json()["messages"]
        assistant = next(item for item in messages if item["role"] == "assistant")
        marked = client.put(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages/{assistant['id']}/mark",
            json={"label": "引用对"},
        )
        assert marked.status_code == 200
        assert len(_audit_rows(engine, kb_id)) == before_quiet

        reader_id = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": "审计只读", "role": "只读"},
        ).json()["user_id"]
        reader = TestClient(app)
        _login(reader, engine, reader_id)
        before_reader = _audit_rows(engine, kb_id)
        assert reader.post(
            f"/api/knowledge-bases/{kb_id}/jobs/retry",
        ).status_code == 403
        rejected = reader.post(
            f"/api/knowledge-bases/{kb_id}/comparisons",
            json={
                "left_filename": "handbook.txt",
                "left_version": 1,
                "right_filename": "handbook.txt",
                "right_version": 2,
            },
        )
        assert rejected.status_code == 403
        assert _audit_rows(engine, kb_id) == before_reader
        assert any(row["action"] == "member" for row in before_reader)
    finally:
        _wipe(engine, user_id)
        if reader_id is not None:
            _wipe(engine, reader_id)


def test_table_code_is_cited_on_its_page_and_txt_has_none(engine, tmp_path, monkeypatch):
    """表格编码如果被改写、来源没有页，或写进了没有页码的正文段，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.bm25_store import _tokenize
    from rag.eval import OverlapReranker
    from rag.ingest import process_next
    from rag.object_store import LocalObjectStore
    from rag.tools import sources_from_tool_output
    from test_tables import _docx

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history
        calls["model"] += 1
        data = json.loads(tool_output)
        assert list(data[0]) == ["content", "metadata", "score", "id", "source"]
        yield "命中"
        return {"answer": "命中", "sources": sources_from_tool_output(tool_output), "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="table-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    app = create_app(
        engine,
        user_id,
        embedding_model=embedder,
        reranker=OverlapReranker(),
        objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    frozen = (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.fallback_top_k,
        config.retrieve.top_k,
    )
    try:
        assert _tokenize("PHASE3CODE") == ["phase3code"]
        kb_id = client.post("/api/knowledge-bases", json={"name": "表格库"}).json()["id"]
        docx_path = tmp_path / "参数表.docx"
        _docx(docx_path, "PHASE3CODE")
        submit = process_next
        from rag.ingest import submit_upload

        submit_upload(engine, objects, kb_id, user_id, "参数表.docx", docx_path.read_bytes())
        submit_upload(
            engine, objects, kb_id, user_id, "说明.txt",
            "第1章 说明\n普通正文 TXTONLY".encode(),
        )
        while submit(engine, objects, embedder):
            pass
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "表格"},
        ).json()["id"]
        coded = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "PHASE3CODE"},
        ))
        done = next(item for item in coded if item.get("done"))
        answer = done["answer"]
        assert calls["model"] == 0
        assert "编码 | PHASE3CODE" in answer
        lines = [line for line in answer.splitlines() if line.startswith("参考来源：")]
        assert len(lines) == 1
        assert "参数表.docx" in lines[0] and "第1章" in lines[0] and "第1页" in lines[0]
        assert "TXTONLY" not in answer
        traces = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces").json()
        lexical = next(item for item in traces if item["query"] == "PHASE3CODE")
        assert any("PHASE3CODE" in hit["content"] for hit in lexical["steps"]["recall"]["lexical"])
        from rag.pg_vector_store import PgLexicalStore, PgVectorStore
        from rag.pipeline import Pipeline
        from rag.retriever import Retriever

        store = PgVectorStore(kb_id, user_id, engine, embedding_model=embedder)
        lexical_store = PgLexicalStore(kb_id, engine)
        retriever = Retriever(embedder, store, bm25_store=lexical_store)
        retriever._pipeline = Pipeline(store, reranker=OverlapReranker(), bm25_store=lexical_store)
        tool_hits = json.loads(retriever.to_tool().invoke({"query": "PHASE3CODE"}))
        assert list(tool_hits[0]) == ["content", "metadata", "score", "id", "source"]
        assert tool_hits[0]["metadata"]["content_type"] == "table"
        assert tool_hits[0]["metadata"]["page"] == 1

        plain = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "TXTONLY"},
        ))
        plain_done = next(item for item in plain if item.get("done"))
        assert calls["model"] == 1
        plain_lines = [line for line in plain_done["answer"].splitlines() if line.startswith("参考来源：")]
        assert plain_lines and all("页" not in line for line in plain_lines)
        assert "PHASE3CODE" not in plain_done["answer"]

        both = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "PHASE3CODE TXTONLY"},
        ))
        both_done = next(item for item in both if item.get("done"))
        assert calls["model"] == 1
        both_answer = both_done["answer"]
        both_lines = [line for line in both_answer.splitlines() if line.startswith("参考来源：")]
        assert len(both_lines) >= 2
        table_at = both_answer.index("编码 | PHASE3CODE")
        table_line = next(line for line in both_lines if "参数表.docx" in line and "第1页" in line)
        text_line = next(line for line in both_lines if "说明.txt" in line)
        table_body = both_answer[:both_answer.index(table_line)].rsplit("参考来源：", 1)[-1]
        text_body = both_answer[:both_answer.index(text_line)].rsplit("参考来源：", 1)[-1]
        assert "PHASE3CODE" in table_body
        assert "PHASE3CODE" not in text_body
        assert "页" not in text_line
        assert "第1章" in table_line
        assert table_at < both_answer.index("两边不一致") if "两边不一致" in both_answer else True
        assert "不一致" not in both_answer
        assert frozen == (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.fallback_top_k,
            config.retrieve.top_k,
        )
    finally:
        _wipe(engine, user_id)


def _retrieval_handoff(steps):
    handoffs = steps.get("handoffs") or []
    retrieval = [item for item in handoffs if item.get("role") == "检索专员"]
    assert retrieval, steps
    assert retrieval[0]["tool"] == "rag_retrieve"
    assert all(item.get("role") != "对照专员" for item in handoffs)
    handed = retrieval[0]["handed"]
    if handed == "not_found":
        assert all(item.get("role") != "核对专员" for item in handoffs)
    else:
        checkers = [item for item in handoffs if item.get("role") == "核对专员"]
        assert len(checkers) == 1, steps
        assert checkers[0]["tool"] == "check_citation"
        assert checkers[0]["handed"] == "通过对齐"
    assert steps.get("status") == "已答复"
    return handed


def test_retrieval_specialist_hands_current_sources_and_skips_compare(engine, tmp_path, monkeypatch):
    """普通提问如果改了年假天数、编了对照专员，或空范围仍去叫模型，这个用例会失败。"""
    from pathlib import Path

    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.bm25_store import _tokenize
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from rag.tools import sources_from_tool_output
    from test_tables import _docx

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history
        calls["model"] += 1
        data = json.loads(tool_output)
        assert list(data[0]) == ["content", "metadata", "score", "id", "source"]
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": sources_from_tool_output(tool_output), "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="retrieval-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    app = create_app(
        engine,
        user_id,
        embedding_model=embedder,
        reranker=OverlapReranker(),
        objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    root = Path(__file__).resolve().parent
    frozen = (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.fallback_top_k,
        config.retrieve.top_k,
    )
    try:
        assert _tokenize("PHASE4CODE") == ["phase4code"]
        kb_id = client.post("/api/knowledge-bases", json={"name": "检索专员库"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v1.txt").read_bytes(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v2.txt").read_bytes(),
        )
        docx_path = tmp_path / "参数表.docx"
        _docx(docx_path, "PHASE4CODE")
        submit_upload(engine, objects, kb_id, user_id, "参数表.docx", docx_path.read_bytes())
        while process_next(engine, objects, embedder):
            pass
        with engine.connect() as conn:
            before_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "检索"},
        ).json()["id"]

        leave = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        ))
        leave_done = next(item for item in leave if item.get("done"))
        assert calls["model"] == 1
        assert "五天" in leave_done["answer"]
        assert "三天" not in leave_done["answer"]
        assert leave_done["sources"]
        assert all(item.startswith("员工手册.txt 第2版") for item in leave_done["sources"])
        leave_steps = _steps(engine, session_id, "年假有几天")
        assert all("三天" not in item["content"] for item in leave_steps["context"])
        assert any("五天" in item["content"] for item in leave_steps["context"])
        leave_handed = _retrieval_handoff(leave_steps)
        assert isinstance(leave_handed, list)
        assert leave_handed
        assert all("员工手册.txt" in item and "第2版" in item for item in leave_handed)
        assert all("第1版" not in item for item in leave_handed)

        coded = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "PHASE4CODE"},
        ))
        code_done = next(item for item in coded if item.get("done"))
        assert calls["model"] == 1
        assert "编码 | PHASE4CODE" in code_done["answer"]
        assert "第1页" in code_done["answer"] and "第1章" in code_done["answer"]
        code_handed = _retrieval_handoff(_steps(engine, session_id, "PHASE4CODE"))
        assert any("参数表.docx" in item and "第1页" in item for item in code_handed)

        missing = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天", "tag": "没有这个标签"},
        ))
        missing_done = next(item for item in missing if item.get("done"))
        assert calls["model"] == 1
        assert missing_done["not_found"] is True
        assert "未找到" in missing_done["answer"]
        traces = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()
        scoped = [item for item in traces if item["query"] == "年假有几天"][-1]
        assert scoped["steps"]["not_found"] is True
        assert scoped["steps"]["context"] == []
        assert _retrieval_handoff(scoped["steps"]) == "not_found"

        messages = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}"
        ).json()["messages"]
        assert messages
        assert all(item["role"] in {"user", "assistant"} for item in messages)
        with engine.connect() as conn:
            after_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert after_chunks == before_chunks
        assert frozen == (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.fallback_top_k,
            config.retrieve.top_k,
        )
    finally:
        _wipe(engine, user_id)


def _compare_handoff(steps):
    handoffs = steps.get("handoffs") or []
    found = [item for item in handoffs if item.get("role") == "对照专员"]
    assert len(found) == 1, steps
    assert found[0]["tool"] == "compare_points"
    return found[0]["handed"]


def test_compare_specialist_lists_stored_differences_without_choosing(engine, tmp_path, monkeypatch):
    """明确要求对照时如果没列出两边原文、选了边，或普通提问也叫了对照专员，这个用例会失败。"""
    from pathlib import Path

    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from rag.tools import sources_from_tool_output

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history
        calls["model"] += 1
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": sources_from_tool_output(tool_output), "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="compare-specialist")
        session.add(user)
        session.commit()
        user_id = user.id

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    app = create_app(
        engine,
        user_id,
        embedding_model=embedder,
        reranker=OverlapReranker(),
        objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    root = Path(__file__).resolve().parent
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "对照库"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v1.txt").read_bytes(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v2.txt").read_bytes(),
        )
        while process_next(engine, objects, embedder):
            pass
        with engine.connect() as conn:
            before_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
            before_saved = conn.execute(
                text("SELECT count(*) FROM version_comparison WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        before_audit = len(_audit_rows(engine, kb_id))
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "对照"},
        ).json()["id"]

        compared = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "对照员工手册的两个版本"},
        ))
        compared_done = next(item for item in compared if item.get("done"))
        assert calls["model"] == 0
        answer = compared_done["answer"]
        assert "三天" in answer and "五天" in answer
        assert "第3章" in answer
        assert "应以" not in answer and "正确" not in answer
        handed = _compare_handoff(_steps(engine, session_id, "对照员工手册的两个版本"))
        blob = json.dumps(handed, ensure_ascii=False)
        assert "三天" in blob and "五天" in blob and "第3章" in blob

        leave = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        ))
        leave_done = next(item for item in leave if item.get("done"))
        assert "五天" in leave_done["answer"]
        assert "三天" not in leave_done["answer"]
        assert "七天" not in leave_done["answer"]
        leave_steps = _steps(engine, session_id, "年假有几天")
        assert all(item.get("role") != "对照专员" for item in leave_steps.get("handoffs") or [])
        assert all("三天" not in item["content"] for item in leave_steps["context"])
        with engine.connect() as conn:
            mid_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert mid_chunks == before_chunks
        assert len(_audit_rows(engine, kb_id)) == before_audit

        submit_upload(
            engine, objects, kb_id, user_id, "考勤制度.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为七天。".encode(),
        )
        assert process_next(engine, objects, embedder) is True
        with engine.connect() as conn:
            before_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        before_audit = len(_audit_rows(engine, kb_id))

        conflict = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天呢"},
        ))
        conflict_done = next(item for item in conflict if item.get("done"))
        assert "五天" in conflict_done["answer"] and "七天" in conflict_done["answer"]
        assert "两边不一致" in conflict_done["answer"]
        assert "三天" not in conflict_done["answer"]
        assert "应以" not in conflict_done["answer"] and "正确" not in conflict_done["answer"]
        conflict_steps = _steps(engine, session_id, "年假有几天呢")
        assert all(item.get("role") != "对照专员" for item in conflict_steps.get("handoffs") or [])

        both_docs = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "对照员工手册.txt和考勤制度.txt"},
        ))
        both_done = next(item for item in both_docs if item.get("done"))
        assert "五天" in both_done["answer"] and "七天" in both_done["answer"]
        assert "三天" not in both_done["answer"]
        assert "应以" not in both_done["answer"] and "正确" not in both_done["answer"]
        both_handed = _compare_handoff(_steps(engine, session_id, "对照员工手册.txt和考勤制度.txt"))
        both_blob = json.dumps(both_handed, ensure_ascii=False)
        assert "五天" in both_blob and "七天" in both_blob and "三天" not in both_blob
        assert calls["model"] == 1

        with engine.connect() as conn:
            after_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
            after_saved = conn.execute(
                text("SELECT count(*) FROM version_comparison WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert after_chunks == before_chunks
        assert after_saved == before_saved
        assert len(_audit_rows(engine, kb_id)) == before_audit
    finally:
        _wipe(engine, user_id)


def test_version_compare_is_not_stolen_by_a_shorter_name(engine, tmp_path, monkeypatch):
    """短文件名如果抢走两个版本的对照，或两边正文相同却交出空白回答，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from rag.tools import sources_from_tool_output

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history
        calls["model"] += 1
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": sources_from_tool_output(tool_output), "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="short-name-owner")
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
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "短名库"}).json()["id"]
        submit_upload(engine, objects, kb_id, user_id, "员工手册.txt", "第3章 休假\n\n3.1 年假\n\n员工每年年假为三天。".encode())
        submit_upload(engine, objects, kb_id, user_id, "员工手册.txt", "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode())
        submit_upload(engine, objects, kb_id, user_id, "手册.txt", "第1章 别的\n\n这里是手册独有句。".encode())
        submit_upload(engine, objects, kb_id, user_id, "说明.txt", "第1章 说明\n\n正文 SAMEBODY。".encode())
        submit_upload(engine, objects, kb_id, user_id, "说明.txt", "第1章 说明\n\n正文 SAMEBODY。".encode())
        while process_next(engine, objects, embedder):
            pass
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "短名"},
        ).json()["id"]
        compared = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "对照员工手册的两个版本"},
        ))
        answer = next(item for item in compared if item.get("done"))["answer"]
        assert "三天" in answer and "五天" in answer
        assert "手册独有句" not in answer
        assert calls["model"] == 0

        long_only = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "对照员工手册"},
        ))
        long_answer = next(item for item in long_only if item.get("done"))["answer"]
        assert "三天" in long_answer and "五天" in long_answer
        assert "手册独有句" not in long_answer
        assert calls["model"] == 0

        both_names = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "对照手册.txt和员工手册.txt"},
        ))
        both_answer = next(item for item in both_names if item.get("done"))["answer"]
        assert "五天" in both_answer and "手册独有句" in both_answer
        assert "三天" not in both_answer
        assert "应以" not in both_answer and "正确" not in both_answer
        both_handed = json.dumps(
            _compare_handoff(_steps(engine, session_id, "对照手册.txt和员工手册.txt")),
            ensure_ascii=False,
        )
        assert "五天" in both_handed and "手册独有句" in both_handed
        assert "三天" not in both_handed
        assert calls["model"] == 0

        same = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "对照说明的两个版本"},
        ))
        same_done = next(item for item in same if item.get("done"))
        assert same_done["answer"].strip()
        assert "SAMEBODY" in same_done["answer"]
        assert "应以" not in same_done["answer"] and "正确" not in same_done["answer"]
        same_steps = _steps(engine, session_id, "对照说明的两个版本")
        assert all(item.get("role") != "对照专员" for item in same_steps.get("handoffs") or [])
    finally:
        _wipe(engine, user_id)


def test_coordinator_adopts_the_new_version_and_keeps_the_old_out_of_context(engine, tmp_path, monkeypatch):
    """按新版回答如果没采用第 2 版、把旧版放进检索上下文，或限定别的文档时编出手册差异，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from rag.tools import sources_from_tool_output

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history
        calls["model"] += 1
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": sources_from_tool_output(tool_output), "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="coordinator-owner")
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
    question = "新版手册改了年假没有，按新版回答"
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "协调库"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为三天。".encode(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "手册附录.txt",
            "第9章 附录\n\n附录天数为九天。".encode(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "手册附录.txt",
            "第9章 附录\n\n附录天数为八天。".encode(),
        )
        while process_next(engine, objects, embedder):
            pass
        with engine.connect() as conn:
            before_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
            before_saved = conn.execute(
                text("SELECT count(*) FROM version_comparison WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        before_audit = len(_audit_rows(engine, kb_id))
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "协调"},
        ).json()["id"]

        adopted = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": question},
        ))
        done = next(item for item in adopted if item.get("done"))
        answer = done["answer"]
        assert done.get("pending") is True
        assert calls["model"] == 0
        assert all(not item.get("delta") for item in adopted)
        head, tail = answer.split("旧版原来是", 1)
        assert "五天" in head and "三天" not in head and "按新版" in head
        assert "九天" not in answer and "八天" not in answer
        assert "三天" in tail
        source = answer.split("参考来源：", 1)[1]
        assert "员工手册.txt" in source and "第2版" in source and "第3章" in source
        assert "第1版" not in source
        steps = _steps(engine, session_id, question)
        assert steps["status"] == "待确认"
        roles = [item.get("role") for item in steps.get("handoffs") or []]
        assert roles == ["检索专员", "对照专员", "核对专员"]
        assert steps["handoffs"][0]["tool"] == "rag_retrieve"
        assert steps["handoffs"][1]["tool"] == "compare_points"
        handed = json.dumps(steps["handoffs"][1]["handed"], ensure_ascii=False)
        assert "三天" in handed and "五天" in handed and "第3章" in handed
        assert all("三天" not in item["content"] for item in steps["context"])
        stored = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}"
        ).json()["messages"]
        assert [item["role"] for item in stored] == ["user"]
        assert stored[0]["content"] == question
        with engine.connect() as conn:
            mid_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
            mid_saved = conn.execute(
                text("SELECT count(*) FROM version_comparison WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert mid_chunks == before_chunks
        assert mid_saved == before_saved
        assert len(_audit_rows(engine, kb_id)) == before_audit

        leave = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        ))
        leave_done = next(item for item in leave if item.get("done"))
        assert "五天" in leave_done["answer"]
        assert "三天" not in leave_done["answer"]
        assert leave_done.get("pending") is not True
        leave_steps = _steps(engine, session_id, "年假有几天")
        assert leave_steps.get("status") == "已答复"
        assert all(item.get("role") != "对照专员" for item in leave_steps.get("handoffs") or [])
        assert all("三天" not in item["content"] for item in leave_steps["context"])

        submit_upload(
            engine, objects, kb_id, user_id, "考勤制度.txt",
            "第1章 出勤\n\n出勤以打卡为准。".encode(),
        )
        assert process_next(engine, objects, embedder) is True
        scoped = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": question, "document": "考勤制度.txt"},
        ))
        scoped_done = next(item for item in scoped if item.get("done"))
        assert scoped_done.get("pending") is not True
        assert "打卡" in scoped_done["answer"]
        assert "员工手册" not in scoped_done["answer"]
        assert "三天" not in scoped_done["answer"] and "五天" not in scoped_done["answer"]
        scoped_steps = _steps(engine, session_id, question)
        assert all(item.get("role") != "对照专员" for item in scoped_steps.get("handoffs") or [])

        single = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "新版考勤改了没有，按新版回答"},
        ))
        single_done = next(item for item in single if item.get("done"))
        assert "打卡" in single_done["answer"]
        assert "三天" not in single_done["answer"] and "五天" not in single_done["answer"]
        single_steps = _steps(engine, session_id, "新版考勤改了没有，按新版回答")
        assert all(item.get("role") != "对照专员" for item in single_steps.get("handoffs") or [])
    finally:
        _wipe(engine, user_id)


def test_handoffs_stay_in_the_trace_and_out_of_the_other_role(engine, tmp_path, monkeypatch):
    """移交如果写进会话或切片、检索草稿进了对照的输入，或只读不能看复盘，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.agent import retrieval_specialist
    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.mcp_host import local_call_tool
    from rag.object_store import LocalObjectStore

    question = "新版手册改了年假没有，按新版回答"
    seen = {"retrieve": None, "compare": None}

    def spy_retrieve(retriever, query):
        assert query == question
        seen["retrieve"] = query
        return retrieval_specialist(retriever, query)

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        if name == "compare_points":
            assert arguments["query"] == question
            assert scope is None
            seen["compare"] = arguments["query"]
        return local_call_tool(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)

    monkeypatch.setattr("rag.agent.retrieval_specialist", spy_retrieve)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    with Session(engine) as session:
        user = AppUser(name="handoff-owner")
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
    reader_id = None
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "移交库"}).json()["id"]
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
        with engine.connect() as conn:
            before_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
            before_saved = conn.execute(
                text("SELECT count(*) FROM version_comparison WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        before_audit = len(_audit_rows(engine, kb_id))
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "移交"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": question},
        )) if item.get("done"))
        assert seen["retrieve"] == question
        assert seen["compare"] == question
        answer = done["answer"]
        assert "五天" in answer.split("旧版原来是", 1)[0]
        source = answer.split("参考来源：", 1)[1]
        assert "第2版" in source and "第3章" in source
        steps = _steps(engine, session_id, question)
        for key in ("recall", "fused", "reranked", "dropped", "context"):
            assert key in steps
        handoffs = steps["handoffs"]
        assert [item["role"] for item in handoffs] == ["检索专员", "对照专员", "核对专员"]
        assert [item["tool"] for item in handoffs] == ["rag_retrieve", "compare_points", "check_citation"]
        retrieved = json.dumps(handoffs[0]["handed"], ensure_ascii=False)
        assert "第2版" in retrieved and "第3章" in retrieved
        assert "三天" not in retrieved and "score" not in retrieved
        compared = handoffs[1]["handed"]
        compared_blob = json.dumps(compared, ensure_ascii=False)
        assert "五天" in compared_blob and "第3章" in compared_blob
        assert any("第2版" in item and "第3章" in item for item in compared["sources"])
        assert all("三天" not in item["content"] for item in steps["context"])
        with engine.connect() as conn:
            messages = conn.execute(
                text(
                    "SELECT role, content FROM chat_message "
                    "WHERE session_id = :sid ORDER BY created_at, id"
                ),
                {"sid": session_id},
            ).all()
            bodies = conn.execute(
                text("SELECT content FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalars().all()
            after_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
            after_saved = conn.execute(
                text("SELECT count(*) FROM version_comparison WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert done.get("pending") is True
        assert steps.get("status") == "待确认"
        assert [row.role for row in messages] == ["user"]
        assert messages[0].content == question
        assert "按新版：" not in messages[0].content
        for row in messages:
            assert "检索专员" not in row.content
            assert "对照专员" not in row.content
            assert "rag_retrieve" not in row.content
        for body in bodies:
            assert "检索专员" not in body and "按新版：" not in body
        assert after_chunks == before_chunks
        assert after_saved == before_saved
        assert len(_audit_rows(engine, kb_id)) == before_audit

        added = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": "移交只读", "role": "只读"},
        )
        assert added.status_code == 200
        reader_id = added.json()["user_id"]
        reader = TestClient(app)
        _login(reader, engine, reader_id)
        rejected = reader.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "只读不该写入".encode(), "text/plain")},
        )
        assert rejected.status_code == 403
        reader_session = reader.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "只读提问"},
        ).json()["id"]
        reader_done = next(item for item in _events(reader.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{reader_session}/messages",
            json={"query": question},
        )) if item.get("done"))
        assert "五天" in reader_done["answer"] and "第2版" in reader_done["answer"]
        traces = reader.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{reader_session}/traces",
        ).json()
        roles = [item["role"] for item in traces[-1]["steps"]["handoffs"]]
        assert roles == ["检索专员", "对照专员", "核对专员"]
    finally:
        _wipe(engine, user_id)
        if reader_id is not None:
            _wipe(engine, reader_id)


def test_login_rejects_a_bad_password_and_ignores_the_user_header(engine):
    """未登录、密码错误或退出后不能读知识库；请求头不能换成另一个用户。"""
    from uuid import uuid4

    from fastapi.testclient import TestClient

    from rag.api import create_app

    with Session(engine) as session:
        owner = AppUser(name=f"login-owner-{uuid4().hex[:8]}")
        other = AppUser(name=f"login-other-{uuid4().hex[:8]}")
        session.add_all([owner, other])
        session.commit()
        owner_id = owner.id
        other_id = other.id
        owner_name = owner.name

    app = create_app(engine, owner_id, embedding_model=ScriptedEmbedder())
    guest = TestClient(app)
    try:
        assert guest.get("/api/knowledge-bases").status_code == 401
        assert guest.get("/api/users").status_code == 401
        bad = guest.post("/api/login", json={"name": owner_name, "password": "wrong-pass"})
        assert bad.status_code == 401
        _login(guest, engine, owner_id)
        assert guest.get("/api/me").json()["id"] == str(owner_id)
        created = guest.post("/api/knowledge-bases", json={"name": "登录库"})
        assert created.status_code == 200
        spoofed = guest.get("/api/me", headers={"X-User-Id": str(other_id)})
        assert spoofed.status_code == 200
        assert spoofed.json()["id"] == str(owner_id)
        assert guest.post("/api/logout").status_code == 200
        assert guest.get("/api/knowledge-bases").status_code == 401
        assert guest.post(
            "/api/knowledge-bases",
            headers={"X-User-Id": str(owner_id)},
            json={"name": "不该建成"},
        ).status_code == 401
    finally:
        _wipe(engine, owner_id)
        _wipe(engine, other_id)


def test_register_reset_and_expired_token(engine):
    """注册、重置密码，以及过期令牌不能再读知识库。"""
    from datetime import datetime, timedelta, timezone
    from uuid import UUID, uuid4

    from fastapi.testclient import TestClient

    from rag.api import create_app

    app = create_app(engine, uuid4(), embedding_model=ScriptedEmbedder())
    client = TestClient(app)
    name = f"reg-{uuid4().hex[:8]}"
    user_id = None
    invited_id = None
    try:
        assert client.post("/api/register", json={"name": name, "password": "short"}).status_code == 400
        created = client.post("/api/register", json={"name": name, "password": "right-pass"})
        assert created.status_code == 200, created.text
        user_id = UUID(created.json()["id"])
        assert client.get("/api/me").json()["name"] == name
        assert client.post(
            "/api/register", json={"name": name, "password": "right-pass"}
        ).status_code == 400
        assert client.post("/api/logout").status_code == 200
        assert client.post("/api/forgot-password", json={"name": name + "-nope"}).status_code == 404
        forgot = client.post("/api/forgot-password", json={"name": name})
        assert forgot.status_code == 200, forgot.text
        token = forgot.json()["reset_token"]
        assert token
        assert client.post(
            "/api/reset-password", json={"token": "nope", "password": "new-pass-2"}
        ).status_code == 400
        reset = client.post("/api/reset-password", json={"token": token, "password": "new-pass-2"})
        assert reset.status_code == 200, reset.text
        assert reset.json()["id"] == str(user_id)
        assert client.post(
            "/api/reset-password", json={"token": token, "password": "another-pass"}
        ).status_code == 400
        assert client.post("/api/logout").status_code == 200
        assert client.post("/api/login", json={"name": name, "password": "right-pass"}).status_code == 401
        assert client.post("/api/login", json={"name": name, "password": "new-pass-2"}).status_code == 200
        with Session(engine) as session:
            session.execute(
                text("UPDATE access_token SET created_at = :t WHERE user_id = :u"),
                {"t": datetime.now(timezone.utc) - timedelta(days=8), "u": user_id},
            )
            session.commit()
        assert client.get("/api/me").status_code == 401

        with Session(engine) as session:
            invited = AppUser(name=f"invited-{uuid4().hex[:8]}")
            session.add(invited)
            session.commit()
            invited_id = invited.id
            invited_name = invited.name
        guest = TestClient(app)
        joined = guest.post("/api/register", json={"name": invited_name, "password": "right-pass"})
        assert joined.status_code == 200, joined.text
        assert joined.json()["id"] == str(invited_id)
    finally:
        if user_id is not None:
            _wipe(engine, user_id)
        if invited_id is not None:
            _wipe(engine, invited_id)


def test_casbin_enforce_rejects_upload_even_for_admin(engine, tmp_path, monkeypatch):
    """pycasbin 的 enforce 如果被绕过，管理员上传仍会成功。"""
    from uuid import uuid4

    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.object_store import LocalObjectStore

    with Session(engine) as session:
        user = AppUser(name=f"gate-{uuid4().hex[:8]}")
        session.add(user)
        session.commit()
        user_id = user.id
    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        answerer=None,
        objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "门禁库"}).json()["id"]
        monkeypatch.setattr(
            "rag.authz.casbin.Enforcer.enforce",
            lambda self, *args, **kwargs: False,
        )
        rejected = client.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "不该写入".encode(), "text/plain")},
        )
        assert rejected.status_code == 403
        assert rejected.json()["detail"] == "没有这项权限"
    finally:
        _wipe(engine, user_id)


def test_reader_role_upload_grant_and_local_globals(engine, tmp_path):
    """只读角色不该上传或管理角色；给角色加上上传后才能传，删除仍然不行。"""
    from uuid import uuid4

    from fastapi.testclient import TestClient
    from sqlalchemy import select

    from rag.api import create_app
    from rag.object_store import LocalObjectStore

    def answerer(retriever, query, history):
        del retriever, query, history
        yield "没有"
        return {"answer": "没有", "sources": [], "not_found": True}

    with Session(engine) as session:
        user = AppUser(name=f"role-admin-{uuid4().hex[:8]}")
        session.add(user)
        session.commit()
        user_id = user.id
    app = create_app(
        engine,
        user_id,
        embedding_model=ScriptedEmbedder(),
        answerer=answerer,
        objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    reader_id = None
    created_local = False
    local_id = None
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "角色细库"}).json()["id"]
        added = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": f"细读-{uuid4().hex[:6]}", "role": "只读"},
        )
        assert added.status_code == 200, added.text
        reader_id = added.json()["user_id"]
        before_login = len(_audit_rows(engine, kb_id))
        reader = TestClient(app)
        _login(reader, engine, reader_id)
        assert len(_audit_rows(engine, kb_id)) == before_login

        assert reader.get(f"/api/knowledge-bases/{kb_id}/documents").status_code == 200
        assert reader.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "只读不该写入".encode(), "text/plain")},
        ).status_code == 403
        assert reader.get(f"/api/knowledge-bases/{kb_id}/roles").status_code == 403
        assert reader.post(
            f"/api/knowledge-bases/{kb_id}/comparisons",
            json={
                "left_filename": "note.txt",
                "left_version": 1,
                "right_filename": "note.txt",
                "right_version": 2,
            },
        ).status_code == 403

        session_id = reader.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "问"},
        ).json()["id"]
        asked = reader.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假"},
        )
        assert asked.status_code == 200, asked.text
        assert _events(asked)[-1]["not_found"] is True
        traces = reader.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces")
        assert traces.status_code == 200
        messages = reader.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["messages"]
        assistant = next(item for item in messages if item["role"] == "assistant")
        marked = reader.put(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages/{assistant['id']}/mark",
            json={"label": "引用对"},
        )
        assert marked.status_code == 200

        roles = client.get(f"/api/knowledge-bases/{kb_id}/roles").json()
        reader_role = next(item for item in roles if item["name"] == "只读")
        updated = client.put(
            f"/api/knowledge-bases/{kb_id}/roles/{reader_role['id']}",
            json={"permissions": reader_role["permissions"] + ["doc:upload"]},
        )
        assert updated.status_code == 200, updated.text
        assert "doc:upload" in updated.json()["permissions"]
        assert any(row["action"] == "role" for row in _audit_rows(engine, kb_id))
        uploaded = reader.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "现在可以".encode(), "text/plain")},
        )
        assert uploaded.status_code == 200, uploaded.text
        assert reader.delete(f"/api/knowledge-bases/{kb_id}/documents/note.txt").status_code == 403
        assert reader.put(
            f"/api/knowledge-bases/{kb_id}/roles/{reader_role['id']}",
            json={"permissions": reader_role["permissions"]},
        ).status_code == 403

        other = client.post("/api/knowledge-bases", json={"name": "旁库"}).json()["id"]
        missing = reader.get(f"/api/knowledge-bases/{other}/documents")
        assert missing.status_code == 404
        assert missing.json()["detail"] == "知识库不存在"

        with Session(engine) as session:
            local = session.scalar(select(AppUser).where(AppUser.name == "local"))
            if local is None:
                local = AppUser(name="local")
                session.add(local)
                session.commit()
                created_local = True
            local_id = local.id
        denied = client.put(
            "/api/user-permissions",
            json={"name": "local", "permissions": []},
        )
        assert denied.status_code == 400
        assert "local" in denied.json()["detail"]
    finally:
        _wipe(engine, user_id)
        if reader_id is not None:
            _wipe(engine, reader_id)
        if created_local and local_id is not None:
            _wipe(engine, local_id)


def test_confirm_writes_the_adopted_answer_and_reject_does_not(engine, tmp_path):
    """确认如果没写入新版、拒绝写出了助手消息、只读也能确认，或确认增加了审计，这个用例会失败。"""
    from uuid import uuid4

    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    question = "新版手册改了年假没有，按新版回答"
    with Session(engine) as session:
        user = AppUser(name=f"confirm-owner-{uuid4().hex[:8]}")
        outsider = AppUser(name=f"confirm-out-{uuid4().hex[:8]}")
        session.add_all([user, outsider])
        session.commit()
        user_id = user.id
        outsider_id = outsider.id

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=OverlapReranker(), objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    reader_id = None
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "确认库"}).json()["id"]
        roles = client.get(f"/api/knowledge-bases/{kb_id}/roles").json()
        admin = next(item for item in roles if item["name"] == "管理员")
        reader_role = next(item for item in roles if item["name"] == "只读")
        assert "chat:confirm" in admin["permissions"]
        assert "chat:confirm" not in reader_role["permissions"]
        assert "compare:save" not in reader_role["permissions"]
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
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "确认"},
        ).json()["id"]
        before_audit = len(_audit_rows(engine, kb_id))
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": question},
        )) if item.get("done"))
        assert done.get("pending") is True
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert [item["role"] for item in detail["messages"]] == ["user"]
        card = detail["pending"][0]
        assert "五天" in card["adopt"] and "第3章" in card["adopt"]
        assert "三天" in card["previous"]
        assert "第2版" in card["source"] and "第3章" in card["source"]
        confirmed = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )
        assert confirmed.status_code == 200, confirmed.text
        after = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert after["pending"] == []
        assistant = next(item for item in after["messages"] if item["role"] == "assistant")
        assert "五天" in assistant["content"] and "第2版" in assistant["content"]
        assert "第1版" not in assistant["content"]
        steps = _steps(engine, session_id, question)
        assert steps["status"] == "已答复"
        assert steps["handoffs"][-1]["role"] == "确认人"
        assert steps["handoffs"][-1]["tool"] == "confirm"
        assert len(_audit_rows(engine, kb_id)) == before_audit

        again = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": question},
        )) if item.get("done"))
        assert again.get("pending") is True
        second = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["pending"][0]
        rejected = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{second['id']}/reject",
        )
        assert rejected.status_code == 200, rejected.text
        held = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assert len([item for item in held["messages"] if item["role"] == "assistant"]) == 1
        assert held["pending"][0]["id"] == second["id"]
        rejected_steps = _steps(engine, session_id, question)
        assert rejected_steps["status"] == "待确认"
        assert rejected_steps["handoffs"][-1]["tool"] == "reject"
        assert len(_audit_rows(engine, kb_id)) == before_audit
        still = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{second['id']}/confirm",
        )
        assert still.status_code == 200, still.text

        added = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": f"确认只读-{uuid4().hex[:6]}", "role": "只读"},
        )
        assert added.status_code == 200
        reader_id = added.json()["user_id"]
        reader = TestClient(app)
        _login(reader, engine, reader_id)
        reader_session = reader.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "只读确认"},
        ).json()["id"]
        reader_done = next(item for item in _events(reader.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{reader_session}/messages",
            json={"query": question},
        )) if item.get("done"))
        assert reader_done.get("pending") is True
        reader_card = reader.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{reader_session}",
        ).json()["pending"][0]
        denied = reader.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{reader_session}/traces/{reader_card['id']}/confirm",
        )
        assert denied.status_code == 403
        assert denied.json()["detail"] == "没有这项权限"
        assert reader.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{reader_session}",
        ).json()["messages"][-1]["role"] == "user"
        outsider = TestClient(app)
        _login(outsider, engine, outsider_id)
        missing = outsider.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{reader_session}/traces/{reader_card['id']}/confirm",
        )
        assert missing.status_code == 404
        assert missing.json()["detail"] == "知识库不存在"
        roles = client.get(f"/api/knowledge-bases/{kb_id}/roles").json()
        reader_role = next(item for item in roles if item["name"] == "只读")
        updated = client.put(
            f"/api/knowledge-bases/{kb_id}/roles/{reader_role['id']}",
            json={"permissions": reader_role["permissions"] + ["chat:confirm"]},
        )
        assert updated.status_code == 200
        allowed = reader.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{reader_session}/traces/{reader_card['id']}/confirm",
        )
        assert allowed.status_code == 200, allowed.text
        assert "五天" in reader.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{reader_session}",
        ).json()["messages"][-1]["content"]
        assert reader.post(
            f"/api/knowledge-bases/{kb_id}/documents",
            files={"file": ("note.txt", "不能上传".encode(), "text/plain")},
        ).status_code == 403
        assert reader.put(
            f"/api/knowledge-bases/{kb_id}/roles/{reader_role['id']}",
            json={"permissions": reader_role["permissions"]},
        ).status_code == 403
    finally:
        _wipe(engine, user_id)
        _wipe(engine, outsider_id)
        if reader_id is not None:
            _wipe(engine, reader_id)


def test_ordinary_retrieval_comes_from_the_model_and_rules_do_not(engine, tmp_path, monkeypatch):
    """普通提问如果不是模型发出的 rag_retrieve，或对照和按新版被模型改判，这个用例会失败。"""
    from pathlib import Path

    from fastapi.testclient import TestClient

    from config import config
    import rag.agent as agent_module
    import rag.sim_tools as sim_tools
    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    calls = {"tool": [], "answer": 0, "sim": 0}

    def complete_tool_call(query, *, tools, tool_choice):
        names = [getattr(item, "name", "") for item in tools]
        calls["tool"].append({"query": query, "tools": names, "tool_choice": tool_choice})
        if names == ["lookup_knowledge", "skip_lookup"]:
            assert tool_choice == "required"
            return [{"name": "lookup_knowledge", "arguments": {}}]
        assert names == ["rag_retrieve"]
        assert tool_choice == "rag_retrieve"
        assert "不该" in (getattr(tools[0], "description", "") or "")
        return [{"name": "rag_retrieve", "arguments": {"query": query}}]

    def compose_answer(query, history, tool_output):
        del query, history
        calls["answer"] += 1
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": [], "not_found": False}

    def reject_sim(*args, **kwargs):
        del args, kwargs
        calls["sim"] += 1
        raise AssertionError("采购工具被调用")

    monkeypatch.setattr(agent_module, "complete_tool_call", complete_tool_call, raising=False)
    monkeypatch.setattr(agent_module, "compose_answer", compose_answer, raising=False)
    monkeypatch.setattr(sim_tools, "query_material", reject_sim)
    with Session(engine) as session:
        user = AppUser(name="tool-call-owner")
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
    frozen = (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.fallback_top_k,
        config.retrieve.top_k,
    )
    root = Path(__file__).resolve().parent
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "函数调用"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v1.txt").read_bytes(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v2.txt").read_bytes(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "甲说明.txt",
            "编码 PHASE7SEG 在甲说明。".encode(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "乙说明.txt",
            "编码 PHASE7SEG 在乙说明。".encode(),
        )
        while process_next(engine, objects, embedder):
            pass
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "函数调用"},
        ).json()["id"]

        leave = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        ))
        leave_done = next(item for item in leave if item.get("done"))
        assert calls["tool"][:2] == [
            {
                "query": "年假有几天",
                "tools": ["lookup_knowledge", "skip_lookup"],
                "tool_choice": "required",
            },
            {
                "query": "年假有几天",
                "tools": ["rag_retrieve"],
                "tool_choice": "rag_retrieve",
            },
        ]
        assert calls["answer"] == 1
        assert "五天" in leave_done["answer"]
        assert "三天" not in leave_done["answer"]
        assert leave_done.get("pending") is not True
        leave_steps = _steps(engine, session_id, "年假有几天")
        retrieval = next(item for item in leave_steps["handoffs"] if item["role"] == "检索专员")
        assert retrieval["tool"] == "rag_retrieve"
        assert retrieval["by"] == "模型"
        assert retrieval["executed"] is True
        assert retrieval["arguments"] == {"query": "年假有几天", "top_k": 5}
        assert all(item["role"] != "对照专员" for item in leave_steps["handoffs"])
        assert leave_steps["status"] == "已答复"
        assert all("三天" not in item["content"] for item in leave_steps["context"])

        before_rules = len(calls["tool"])
        before_answer = calls["answer"]
        compared = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "对照员工手册的两个版本"},
        ))
        compared_done = next(item for item in compared if item.get("done"))
        assert len(calls["tool"]) == before_rules
        assert calls["answer"] == before_answer
        assert "三天" in compared_done["answer"] and "五天" in compared_done["answer"]
        compared_steps = _steps(engine, session_id, "对照员工手册的两个版本")
        assert [item["role"] for item in compared_steps["handoffs"]] == ["检索专员", "对照专员", "核对专员"]
        assert all(item["by"] == "规则" and item["executed"] is True for item in compared_steps["handoffs"])
        assert compared_steps["status"] == "已答复"

        adopted = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "新版手册改了年假没有，按新版回答"},
        ))
        adopted_done = next(item for item in adopted if item.get("done"))
        assert adopted_done.get("pending") is True
        assert len(calls["tool"]) == before_rules
        adopted_steps = _steps(engine, session_id, "新版手册改了年假没有，按新版回答")
        assert [item["role"] for item in adopted_steps["handoffs"]] == ["检索专员", "对照专员", "核对专员"]
        assert [item["tool"] for item in adopted_steps["handoffs"]] == [
            "rag_retrieve", "compare_points", "check_citation",
        ]
        assert all(item["by"] == "规则" and item["executed"] is True for item in adopted_steps["handoffs"])
        assert adopted_steps["status"] == "待确认"

        missing = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天", "tag": "没有这个标签"},
        ))
        missing_done = next(item for item in missing if item.get("done"))
        assert missing_done["not_found"] is True
        assert "未找到" in missing_done["answer"]
        assert calls["answer"] == before_answer
        assert calls["tool"][-1]["query"] == "年假有几天"
        missing_steps = _steps(engine, session_id, "年假有几天")
        retrieval = next(item for item in missing_steps["handoffs"] if item["role"] == "检索专员")
        assert retrieval["by"] == "模型"
        assert retrieval["handed"] == "not_found"
        assert all(item["role"] != "核对专员" for item in missing_steps["handoffs"])
        assert missing_steps["status"] == "已答复"

        segmented_answer = calls["answer"]
        segmented = _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "PHASE7SEG"},
        ))
        segmented_done = next(item for item in segmented if item.get("done"))
        assert "PHASE7SEG" in segmented_done["answer"]
        assert calls["answer"] == segmented_answer
        assert calls["tool"][-1]["query"] == "PHASE7SEG"
        assert len(calls["tool"]) == before_rules + 4
        assert calls["sim"] == 0
        assert frozen == (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.fallback_top_k,
            config.retrieve.top_k,
        )
    finally:
        _wipe(engine, user_id)


def test_calls_outside_the_allow_list_are_not_executed(engine, tmp_path, monkeypatch):
    """允许列表之外的调用如果被执行、夹带库名仍去检索，或第二条检索也执行，这个用例会失败。"""
    from pathlib import Path

    from fastapi.testclient import TestClient

    import rag.sim_tools as sim_tools
    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    calls = {"answer": 0, "sim": 0, "rules": 0}

    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            if "按新版回答" in query or "对照" in query:
                calls["rules"] += 1
            return [{"name": "lookup_knowledge", "arguments": {}}]
        if query == "年假有几天":
            return [
                {"name": "rag_retrieve", "arguments": {"query": query}},
                {"name": "query_material", "arguments": {"material_code": "ABC"}},
            ]
        if query == "两条检索":
            return [
                {"name": "rag_retrieve", "arguments": {"query": "年假有几天"}},
                {"name": "rag_retrieve", "arguments": {"query": "另一句"}},
            ]
        if query == "夹带库名":
            return [{
                "name": "rag_retrieve",
                "arguments": {"query": "年假有几天", "库名": "别的库"},
            }]
        if query == "坏的条数":
            return [{"name": "rag_retrieve", "arguments": {"query": "年假有几天", "top_k": "很多"}}]
        if query == "点名工具":
            return [
                {"name": "compare_points", "arguments": {}},
                {"name": "confirm", "arguments": {}},
                {"name": "reject", "arguments": {}},
                {"name": "check_citation", "arguments": {}},
            ]
        if "按新版回答" in query or "对照" in query:
            calls["rules"] += 1
            return [{"name": "query_material", "arguments": {}}]
        return [{"name": "query_material", "arguments": {"material_code": "ABC"}}]

    def compose_answer(query, history, tool_output):
        del query, history
        calls["answer"] += 1
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": [], "not_found": False}

    def reject_sim(*args, **kwargs):
        del args, kwargs
        calls["sim"] += 1
        raise AssertionError("采购工具被调用")

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    for name in (
        "query_material",
        "query_material_price",
        "query_supplier",
        "create_quotation_request",
        "create_purchase_order",
        "list_purchase_orders",
    ):
        monkeypatch.setattr(getattr(sim_tools, name), "func", reject_sim)

    with Session(engine) as session:
        user = AppUser(name="allow-list-owner")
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
    root = Path(__file__).resolve().parent
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "允许列表"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v1.txt").read_bytes(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v2.txt").read_bytes(),
        )
        while process_next(engine, objects, embedder):
            pass
        with engine.connect() as conn:
            before_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        before_audit = len(_audit_rows(engine, kb_id))
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "允许列表"},
        ).json()["id"]

        def ask(query):
            done = next(item for item in _events(client.post(
                f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
                json={"query": query},
            )) if item.get("done"))
            return done, _steps(engine, session_id, query)

        leave, leave_steps = ask("年假有几天")
        assert "五天" in leave["answer"] and "三天" not in leave["answer"]
        assert "query_material" not in leave["answer"] and "{" not in leave["answer"]
        assert calls["sim"] == 0
        retrieval = [item for item in leave_steps["handoffs"] if item["role"] == "检索专员"]
        assert [item["tool"] for item in retrieval[:2]] == ["rag_retrieve", "query_material"]
        assert retrieval[0]["executed"] is True
        assert retrieval[1]["executed"] is False
        assert retrieval[1]["handed"].startswith("工具不在这一步的允许列表里")
        assert all(item["role"] != "对照专员" for item in leave_steps["handoffs"])

        paired, paired_steps = ask("两条检索")
        assert "五天" in paired["answer"]
        second = [item for item in paired_steps["handoffs"] if item["role"] == "检索专员"][1]
        assert second["tool"] == "rag_retrieve"
        assert second["executed"] is False
        assert second["handed"] == "本阶段不并行检索"

        blocked, blocked_steps = ask("夹带库名")
        assert blocked["answer"] == "这次工具调用没有执行。"
        assert blocked["not_found"] is False
        assert blocked.get("pending") is not True
        assert "别的库" not in blocked["answer"] and "库名" not in blocked["answer"]
        assert calls["answer"] == 2
        assert blocked_steps["status"] == "已答复"
        blocked_call = next(item for item in blocked_steps["handoffs"] if item["role"] == "检索专员")
        assert blocked_call["executed"] is False
        assert blocked_call["handed"] == "参数里有未声明的字段"
        assert blocked_call["arguments"]["库名"] == "别的库"
        assert all(item["role"] != "核对专员" for item in blocked_steps["handoffs"])
        assert blocked_steps["context"] == []

        bad_k, bad_steps = ask("坏的条数")
        assert bad_k["answer"] == "这次工具调用没有执行。"
        bad_call = next(item for item in bad_steps["handoffs"] if item["role"] == "检索专员")
        assert bad_call["executed"] is False
        # 条数不是整数属于「条数越界」，和「夹带别的键」分开报。
        assert bad_call["handed"] == "条数不在允许范围"
        assert all(item["role"] != "核对专员" for item in bad_steps["handoffs"])

        named, named_steps = ask("点名工具")
        assert named["answer"] == "这次工具调用没有执行。"
        named_calls = [item for item in named_steps["handoffs"] if item["role"] == "检索专员"]
        assert [item["tool"] for item in named_calls] == [
            "compare_points", "confirm", "reject", "check_citation",
        ]
        assert all(
            item["handed"].startswith("工具不在这一步的允许列表里") for item in named_calls
        )
        assert named_steps["status"] == "已答复"

        only_sim, _only_steps = ask("只点采购")
        assert only_sim["answer"] == "这次工具调用没有执行。"
        assert only_sim["not_found"] is False

        before_rules = calls["rules"]
        adopted, adopted_steps = ask("新版手册改了年假没有，按新版回答")
        assert calls["rules"] == before_rules
        assert adopted.get("pending") is True
        assert adopted_steps["status"] == "待确认"
        assert [item["role"] for item in adopted_steps["handoffs"]] == ["检索专员", "对照专员", "核对专员"]

        with engine.connect() as conn:
            after_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert after_chunks == before_chunks
        assert len(_audit_rows(engine, kb_id)) == before_audit
        assert calls["sim"] == 0
    finally:
        _wipe(engine, user_id)


def test_coordinator_chooses_lookup_or_skip_before_retrieval(engine, tmp_path, monkeypatch):
    """协调者如果没先选择、跳过仍去检索，或两个都选时写成没查知识库，这个用例会失败。"""
    from pathlib import Path

    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    calls = {"seen": [], "answer": 0}

    def complete_tool_call(query, *, tools, tool_choice):
        names = [getattr(item, "name", "") for item in tools]
        calls["seen"].append({"query": query, "tools": names, "tool_choice": tool_choice})
        if names == ["lookup_knowledge", "skip_lookup"]:
            assert "rag_retrieve" not in names
            descriptions = " ".join(getattr(item, "description", "") or "" for item in tools)
            assert "已入库" in descriptions and "寒暄" in descriptions
            if query == "你好":
                return [{"name": "skip_lookup", "arguments": {}}]
            if query == "两个都选":
                return [
                    {"name": "lookup_knowledge", "arguments": {}},
                    {"name": "skip_lookup", "arguments": {}},
                ]
            if query == "只回正文":
                return []
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query}}]

    def compose_answer(query, history, tool_output):
        del query, history
        calls["answer"] += 1
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="coordinator-choice")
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
    root = Path(__file__).resolve().parent
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "协调选择"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v1.txt").read_bytes(),
        )
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v2.txt").read_bytes(),
        )
        while process_next(engine, objects, embedder):
            pass
        with engine.connect() as conn:
            before_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "协调选择"},
        ).json()["id"]

        def ask(query, **extra):
            done = next(item for item in _events(client.post(
                f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
                json={"query": query, **extra},
            )) if item.get("done"))
            return done, _steps(engine, session_id, query)

        leave, leave_steps = ask("年假有几天")
        assert calls["seen"][:2] == [
            {
                "query": "年假有几天",
                "tools": ["lookup_knowledge", "skip_lookup"],
                "tool_choice": "required",
            },
            {
                "query": "年假有几天",
                "tools": ["rag_retrieve"],
                "tool_choice": "rag_retrieve",
            },
        ]
        assert calls["answer"] == 1
        assert "五天" in leave["answer"] and "三天" not in leave["answer"]
        assert [item["role"] for item in leave_steps["handoffs"][:2]] == ["协调者", "检索专员"]
        assert leave_steps["handoffs"][0]["tool"] == "lookup_knowledge"
        assert leave_steps["handoffs"][0]["by"] == "模型"
        assert leave_steps["handoffs"][0]["executed"] is True
        assert leave_steps["handoffs"][1]["tool"] == "rag_retrieve"
        assert all(item["role"] != "对照专员" for item in leave_steps["handoffs"])

        skipped, skipped_steps = ask("你好")
        assert skipped["answer"] == "这句没有查知识库。"
        assert skipped["not_found"] is False
        assert calls["answer"] == 1
        assert all(item["role"] != "检索专员" for item in skipped_steps["handoffs"])
        assert all(item["role"] != "核对专员" for item in skipped_steps["handoffs"])
        assert skipped_steps["handoffs"][0]["role"] == "协调者"
        assert skipped_steps["handoffs"][0]["tool"] == "skip_lookup"
        assert skipped_steps["handoffs"][0]["by"] == "模型"
        assert skipped_steps["status"] == "已答复"
        with engine.connect() as conn:
            after_skip = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert after_skip == before_chunks

        both, both_steps = ask("两个都选")
        assert both["answer"] == "这次工具调用没有执行。"
        assert "这句没有查知识库" not in both["answer"]
        assert calls["answer"] == 1
        assert all(item["role"] != "检索专员" for item in both_steps["handoffs"])
        assert both_steps["context"] == []

        prose, prose_steps = ask("只回正文")
        assert prose["answer"] == "这次工具调用没有执行。"
        assert "五天" not in prose["answer"]
        assert calls["answer"] == 1
        assert all(item["role"] != "检索专员" for item in prose_steps["handoffs"])

        missing, missing_steps = ask("年假有几天", tag="没有这个标签")
        assert missing["not_found"] is True
        assert "未找到" in missing["answer"]
        assert "这句没有查知识库" not in missing["answer"]
        assert calls["answer"] == 1
        retrieval = next(item for item in missing_steps["handoffs"] if item["role"] == "检索专员")
        assert retrieval["handed"] == "not_found"
        assert all(item["role"] != "核对专员" for item in missing_steps["handoffs"])

        seen_before_rules = len(calls["seen"])
        compared, compared_steps = ask("对照员工手册的两个版本")
        assert len(calls["seen"]) == seen_before_rules
        assert "三天" in compared["answer"] and "五天" in compared["answer"]
        assert all(item["by"] == "规则" for item in compared_steps["handoffs"])

        adopted, adopted_steps = ask("新版手册改了年假没有，按新版回答")
        assert len(calls["seen"]) == seen_before_rules
        assert adopted.get("pending") is True
        assert adopted_steps["status"] == "待确认"
        assert all(item["by"] == "规则" and item["executed"] is True for item in adopted_steps["handoffs"])
        assert [item["role"] for item in adopted_steps["handoffs"]] == ["检索专员", "对照专员", "核对专员"]
    finally:
        _wipe(engine, user_id)

