"""本机 MCP 服务只公布检索和对照，范围由宿主传入。"""

import asyncio
import json
import socket
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from db.models import AppUser
from rag.eval import OverlapReranker
from rag.ingest import process_next, submit_upload
from rag.object_store import LocalObjectStore
from test_api import ScriptedEmbedder, _login
from test_pg_store import _engine, _wipe


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，MCP 用例未跑：{exc}")
    yield eng
    eng.dispose()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _tool_text(result) -> str:
    chunks = []
    for block in getattr(result, "content", None) or []:
        text_value = getattr(block, "text", None)
        if text_value:
            chunks.append(text_value)
    return "\n".join(chunks)


def _schema_properties(tool) -> set[str]:
    schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
    if hasattr(schema, "model_dump"):
        schema = schema.model_dump()
    return set((schema or {}).get("properties") or {})


def test_mcp_server_lists_tools_and_keeps_the_request_scope(engine, tmp_path):
    """服务如果列出采购工具、不带范围仍返回片段，或夹带库名读到另一个库，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.mcp_server import serve_mcp

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    with Session(engine) as session:
        user = AppUser(name="mcp-owner")
        session.add(user)
        session.commit()
        user_id = user.id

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
    server = None
    try:
        kb_a = client.post("/api/knowledge-bases", json={"name": "MCP甲库"}).json()["id"]
        kb_b = client.post("/api/knowledge-bases", json={"name": "MCP乙库"}).json()["id"]
        submit_upload(
            engine, objects, kb_a, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v1.txt").read_bytes(),
        )
        submit_upload(
            engine, objects, kb_a, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v2.txt").read_bytes(),
        )
        submit_upload(
            engine, objects, kb_b, user_id, "别库.txt",
            "别库年假为九天。".encode(),
        )
        while process_next(engine, objects, embedder):
            pass

        port = _free_port()
        server = serve_mcp(
            engine,
            embedder,
            OverlapReranker(),
            port=port,
        )
        url = f"http://127.0.0.1:{port}/mcp"

        async def check():
            import httpx2
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client

            async def session_call(headers, name, arguments):
                http_client = httpx2.AsyncClient(headers=headers, timeout=30)
                async with streamable_http_client(url, http_client=http_client) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        if name is None:
                            listed = await session.list_tools()
                            return listed
                        return await session.call_tool(name, arguments)

            listed = await session_call({}, None, None)
            tools = {item.name: item for item in listed.tools}
            assert set(tools) == {"rag_retrieve", "compare_points"}
            assert "不接受库名" in (tools["rag_retrieve"].description or "")
            assert "不该用于普通提问" in (tools["compare_points"].description or "")
            assert _schema_properties(tools["rag_retrieve"]) == {"query", "top_k"}
            assert _schema_properties(tools["compare_points"]) == {"query"}
            forbidden = {
                "query_material",
                "query_material_price",
                "query_supplier",
                "create_quotation_request",
                "create_purchase_order",
                "list_purchase_orders",
                "lookup_knowledge",
                "skip_lookup",
                "check_citation",
                "confirm",
                "reject",
            }
            assert forbidden.isdisjoint(tools)

            scoped = {
                "x-kb-id": kb_a,
                "x-user-id": str(user_id),
                "x-scope": "library",
            }
            found = await session_call(scoped, "rag_retrieve", {"query": "年假有几天"})
            found_text = _tool_text(found)
            assert "五天" in found_text
            assert "三天" not in found_text

            missing = await session_call(
                {"x-kb-id": kb_a, "x-user-id": str(user_id)},
                "rag_retrieve",
                {"query": "年假有几天"},
            )
            assert "五天" not in _tool_text(missing)

            smuggled = await session_call(
                scoped,
                "rag_retrieve",
                {"query": "年假有几天", "库名": "MCP乙库"},
            )
            smuggled_text = _tool_text(smuggled)
            assert "别库年假为九天" not in smuggled_text
            if not getattr(smuggled, "isError", False):
                assert "五天" in smuggled_text

        asyncio.run(check())
        assert server.bound_host == "127.0.0.1"
    finally:
        if server is not None:
            server.stop()
        _wipe(engine, user_id)


def test_host_executes_retrieve_and_compare_through_mcp(engine, tmp_path, monkeypatch):
    """检索或对照如果没经 MCP、或夹带库名仍然去调服务，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.mcp_host import local_call_tool
    from test_api import _events, _steps

    calls = {"mcp": []}

    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        if query == "夹带库名":
            return [{"name": "rag_retrieve", "arguments": {"query": "年假有几天", "库名": "别的库"}}]
        if query == "只点采购":
            return [{"name": "query_material", "arguments": {"material_code": "ABC"}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query}}]

    def compose_answer(query, history, tool_output):
        del query, history
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": [], "not_found": False}

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        calls["mcp"].append(name)
        return local_call_tool(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    monkeypatch.setattr("rag.mcp_host.list_tools", lambda: [
        {"name": "rag_retrieve", "description": "不该用于采购"},
        {"name": "compare_points", "description": "不该用于普通提问"},
    ])

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    with Session(engine) as session:
        user = AppUser(name="mcp-host-owner")
        session.add(user)
        session.commit()
        user_id = user.id
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=OverlapReranker(), objects=objects,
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
        kb_id = client.post("/api/knowledge-bases", json={"name": "宿主库"}).json()["id"]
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
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "宿主"},
        ).json()["id"]

        def ask(query, **extra):
            done = next(item for item in _events(client.post(
                f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
                json={"query": query, **extra},
            )) if item.get("done"))
            return done, _steps(engine, session_id, query)

        leave, leave_steps = ask("年假有几天")
        assert "五天" in leave["answer"] and "三天" not in leave["answer"]
        retrieval = next(item for item in leave_steps["handoffs"] if item["role"] == "检索专员")
        coordinator = next(item for item in leave_steps["handoffs"] if item["role"] == "协调者")
        assert retrieval["via"] == "mcp"
        assert "via" not in coordinator
        assert calls["mcp"] == ["rag_retrieve"]

        compared, compared_steps = ask("对照员工手册的两个版本")
        assert "三天" in compared["answer"] and "五天" in compared["answer"]
        compared_via = {
            item["role"]: item.get("via")
            for item in compared_steps["handoffs"]
        }
        assert compared_via["检索专员"] == "mcp"
        assert compared_via["对照专员"] == "mcp"
        assert compared_via["核对专员"] is None

        adopted, adopted_steps = ask("新版手册改了年假没有，按新版回答")
        assert adopted.get("pending") is True
        adopted_via = {item["role"]: item.get("via") for item in adopted_steps["handoffs"]}
        assert adopted_via["检索专员"] == "mcp"
        assert adopted_via["对照专员"] == "mcp"
        assert adopted_via["核对专员"] is None
        assert all(item.get("role") != "协调者" for item in adopted_steps["handoffs"])

        missing, missing_steps = ask("年假有几天", tag="没有这个标签")
        assert missing["not_found"] is True
        assert all(item["role"] != "核对专员" for item in missing_steps["handoffs"])

        before_smuggle = len(calls["mcp"])
        blocked, blocked_steps = ask("夹带库名")
        assert blocked["answer"] == "这次工具调用没有执行。"
        assert len(calls["mcp"]) == before_smuggle
        rejected = next(item for item in blocked_steps["handoffs"] if item["role"] == "检索专员")
        assert rejected["executed"] is False
        assert rejected["handed"] == "参数里有未声明的字段"
        assert "via" not in rejected

        named, named_steps = ask("只点采购")
        assert named["answer"] == "这次工具调用没有执行。"
        refused = next(item for item in named_steps["handoffs"] if item["role"] == "检索专员")
        assert refused["handed"].startswith("工具不在这一步的允许列表里")
        assert len(calls["mcp"]) == before_smuggle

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


def test_live_mcp_server_marks_retrieval(engine, tmp_path, monkeypatch):
    """年假如果没经过真的 MCP 服务，或检索移交没有 via，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.mcp_host import clear_tool_cache
    from rag.mcp_server import serve_mcp
    from test_api import _events, _steps
    import rag.mcp_server as mcp_server

    served = []
    real_retrieve = mcp_server._retrieve

    def spy_retrieve(*args, **kwargs):
        served.append(True)
        return real_retrieve(*args, **kwargs)

    def complete_tool_call(query, *, tools, tool_choice):
        del query, tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": "年假有几天"}}]

    def compose_answer(query, history, tool_output):
        del query, history
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    monkeypatch.setattr(mcp_server, "_retrieve", spy_retrieve)

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    with Session(engine) as session:
        user = AppUser(name="mcp-live-owner")
        session.add(user)
        session.commit()
        user_id = user.id
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=OverlapReranker(), objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    root = Path(__file__).resolve().parent
    server = None
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "真服务库"}).json()["id"]
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            (root / "samples" / "handbook-v2.txt").read_bytes(),
        )
        while process_next(engine, objects, embedder):
            pass
        port = _free_port()
        server = serve_mcp(engine, embedder, OverlapReranker(), port=port)
        monkeypatch.setattr(config.mcp, "port", port)
        clear_tool_cache()
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "真服务"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))
        steps = _steps(engine, session_id, "年假有几天")
        retrieval = next(item for item in steps["handoffs"] if item["role"] == "检索专员")
        coordinator = next(item for item in steps["handoffs"] if item["role"] == "协调者")
        assert "五天" in done["answer"]
        assert retrieval["via"] == "mcp"
        assert "via" not in coordinator
        assert served
        assert any("五天" in item.get("content", "") for item in steps["context"])
    finally:
        clear_tool_cache()
        if server is not None:
            server.stop()
        _wipe(engine, user_id)


def test_down_server_does_not_invent_an_answer(engine, tmp_path, monkeypatch):
    """服务连不上时如果编出天数、留下空回答、或把待确认也停掉，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.mcp_host import local_call_tool
    from rag.mcp_server import COMPARE_DESCRIPTION, RAG_DESCRIPTION
    from test_api import _events, _steps

    notice = "检索没有执行，工具不可用。"
    calls = {"answer": 0, "mcp": 0, "down": False}

    def complete_tool_call(query, *, tools, tool_choice):
        del tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "skip_lookup" in names:
            if query == "你好":
                return [{"name": "skip_lookup", "arguments": {}}]
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": query}}]

    def compose_answer(query, history, tool_output):
        del query, history
        calls["answer"] += 1
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": [], "not_found": False}

    def list_tools():
        if calls["down"]:
            raise ConnectionError("连不上")
        return [
            {"name": "rag_retrieve", "description": RAG_DESCRIPTION},
            {"name": "compare_points", "description": COMPARE_DESCRIPTION},
        ]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        calls["mcp"] += 1
        if calls["down"]:
            raise ConnectionError("连不上")
        return local_call_tool(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    with Session(engine) as session:
        user = AppUser(name="mcp-down-owner")
        session.add(user)
        session.commit()
        user_id = user.id
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=OverlapReranker(), objects=objects,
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
        kb_id = client.post("/api/knowledge-bases", json={"name": "停服库"}).json()["id"]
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
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "停服"},
        ).json()["id"]

        def ask(query):
            done = next(item for item in _events(client.post(
                f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
                json={"query": query},
            )) if item.get("done"))
            detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
            return done, detail

        held, held_detail = ask("新版手册改了年假没有，按新版回答")
        assert held.get("pending") is True
        card_id = held_detail["pending"][0]["id"]

        calls["down"] = True
        before_answer = calls["answer"]
        missed, missed_detail = ask("年假有几天")
        assert missed.get("unavailable") is True
        assert missed.get("pending") is not True
        assert "五天" not in (missed.get("answer") or "")
        assert calls["answer"] == before_answer
        missed_steps = _steps(engine, session_id, "年假有几天")
        assert missed_steps["status"] == "工具不可用"
        stopped = next(item for item in missed_steps["handoffs"] if item["role"] == "检索专员")
        assert stopped["executed"] is False
        assert stopped["handed"] == notice
        assert "via" not in stopped
        assert all(item["role"] != "核对专员" for item in missed_steps["handoffs"])
        assert all(item["content"].strip() for item in missed_detail["messages"])
        assert all(item["role"] != "assistant" or "五天" not in item["content"] for item in missed_detail["messages"])
        assert missed_detail["unavailable"][0]["notice"] == notice
        assert "adopt" not in missed_detail["unavailable"][0]

        blocked, blocked_detail = ask("新版手册改了年假没有，按新版回答")
        assert blocked.get("unavailable") is True
        assert blocked.get("pending") is not True
        assert "五天" not in (blocked.get("answer") or "")
        blocked_steps = _steps(engine, session_id, "新版手册改了年假没有，按新版回答")
        assert blocked_steps["status"] == "工具不可用"
        assert all(item["role"] != "核对专员" for item in blocked_steps["handoffs"])
        assert [item["id"] for item in blocked_detail["pending"]] == [card_id]

        before_skip = calls["mcp"]
        skipped, skipped_detail = ask("你好")
        assert skipped.get("answer") == "这句没有查知识库。"
        assert skipped.get("unavailable") is not True
        assert calls["mcp"] == before_skip
        assert calls["answer"] == before_answer
        assert any(item["content"] == "这句没有查知识库。" for item in skipped_detail["messages"])
        assert any(item["notice"] == notice for item in skipped_detail["unavailable"])

        confirmed = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card_id}/confirm",
        )
        assert confirmed.status_code == 200, confirmed.text
        after = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        assistant = next(item for item in after["messages"] if item["role"] == "assistant" and "五天" in item["content"])
        assert "第2版" in assistant["content"]
        assert card_id not in [item["id"] for item in after["pending"]]
        assert any(item["notice"] == notice for item in after["unavailable"])

        calls["down"] = False
        restored, restored_detail = ask("年假有几天")
        assert "五天" in restored["answer"]
        assert restored.get("unavailable") is not True
        restored_steps = _steps(engine, session_id, "年假有几天")
        assert restored_steps["status"] == "已答复"
        assert next(item["via"] for item in restored_steps["handoffs"] if item["role"] == "检索专员") == "mcp"
        with engine.connect() as conn:
            statuses = [
                json.loads(raw)["status"]
                for raw in conn.execute(
                    text(
                        "SELECT steps::text FROM query_trace "
                        "WHERE session_id = :sid AND query = '年假有几天' ORDER BY created_at"
                    ),
                    {"sid": session_id},
                ).scalars()
            ]
            after_chunks = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb"),
                {"kb": kb_id},
            ).scalar()
        assert statuses == ["工具不可用", "已答复"]
        assert any(item["notice"] == notice for item in restored_detail["unavailable"])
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


def test_closed_port_is_tool_unavailable(monkeypatch):
    """没有进程监听时如果还抛出别的异常，提问就变不成工具不可用。"""
    from config import config
    from rag.mcp_host import ToolUnavailable, clear_tool_cache, list_tools

    monkeypatch.setattr(config.mcp, "port", _free_port())
    clear_tool_cache()
    with pytest.raises(ToolUnavailable):
        list_tools()
    clear_tool_cache()


def test_resource_lists_ready_document_names_only(engine, tmp_path):
    """资源如果带出切片正文、另一个库或范围外的文件名，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.mcp_host import scope_header
    from rag.mcp_server import serve_mcp

    embedder = ScriptedEmbedder()
    objects = LocalObjectStore(tmp_path)
    with Session(engine) as session:
        user = AppUser(name="mcp-resource-owner")
        session.add(user)
        session.commit()
        user_id = user.id
    app = create_app(
        engine, user_id, embedding_model=embedder, reranker=OverlapReranker(), objects=objects,
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    server = None
    try:
        kb_a = client.post("/api/knowledge-bases", json={"name": "资源甲库"}).json()["id"]
        kb_b = client.post("/api/knowledge-bases", json={"name": "资源乙库"}).json()["id"]
        submit_upload(
            engine, objects, kb_a, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
        )
        submit_upload(
            engine, objects, kb_a, user_id, "别的说明.txt",
            "这是另一份说明。".encode(),
        )
        submit_upload(
            engine, objects, kb_b, user_id, "别库.txt",
            "别库年假为九天。".encode(),
        )
        while process_next(engine, objects, embedder):
            pass
        tagged = client.post(
            f"/api/knowledge-bases/{kb_a}/documents/别的说明.txt/tags",
            json={"name": "制度"},
        )
        assert tagged.status_code == 200, tagged.text
        port = _free_port()
        server = serve_mcp(engine, embedder, OverlapReranker(), port=port)
        url = f"http://127.0.0.1:{port}/mcp"

        async def read_names(headers):
            import httpx2
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client

            http_client = httpx2.AsyncClient(headers=headers, timeout=30)
            async with streamable_http_client(url, http_client=http_client) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = await session.list_resources()
                    found = await session.read_resource("kb://documents")
                    return listed, found

        listed, found = asyncio.run(read_names({
            "x-kb-id": kb_a,
            "x-user-id": str(user_id),
            "x-scope": "library",
        }))
        uris = {str(item.uri) for item in listed.resources}
        assert "kb://documents" in uris
        text = "\n".join(block.text for block in found.contents if getattr(block, "text", None))
        assert "员工手册.txt" in text
        assert "别的说明.txt" in text
        assert "员工每年年假为五天" not in text
        assert "别库年假为九天" not in text
        assert "别库.txt" not in text

        _listed, scoped = asyncio.run(read_names({
            "x-kb-id": kb_a,
            "x-user-id": str(user_id),
            "x-scope": scope_header(("document", "员工手册.txt")),
        }))
        scoped_text = "\n".join(block.text for block in scoped.contents if getattr(block, "text", None))
        assert "员工手册.txt" in scoped_text
        assert "别的说明.txt" not in scoped_text

        _listed, tagged_body = asyncio.run(read_names({
            "x-kb-id": kb_a,
            "x-user-id": str(user_id),
            "x-scope": scope_header(("tag", "制度")),
        }))
        tagged_text = "\n".join(
            block.text for block in tagged_body.contents if getattr(block, "text", None)
        )
        assert "别的说明.txt" in tagged_text
        assert "员工手册.txt" not in tagged_text

        _listed, missing = asyncio.run(read_names({
            "x-kb-id": kb_a,
            "x-user-id": str(user_id),
        }))
        missing_text = "\n".join(block.text for block in missing.contents if getattr(block, "text", None))
        assert "员工手册.txt" not in missing_text
    finally:
        if server is not None:
            server.stop()
        _wipe(engine, user_id)
