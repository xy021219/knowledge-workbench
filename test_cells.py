"""阶段 10 批次 2 的表格格子，以及批次 3 的冲突分块。"""

import json
import zipfile

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from db.models import AppUser
from test_api import ScriptedEmbedder, _events, _login, _steps, _stub_mcp_client
from test_budget import _chunk_ids, _passing_segments
from test_pg_store import _engine, _wipe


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
        pytest.skip(f"连不上 PostgreSQL，格子用例未跑：{exc}")
    yield eng
    eng.dispose()


def _param_docx(path, keep="PHASE10KEEP", other="PAGE8NUM"):
    document = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>第1章 参数</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>编码</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>{keep}</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>数量</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>{other}</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p><w:r><w:br w:type="page"/></w:r></w:p>
    <w:p><w:r><w:t>第二页说明</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>编码</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>AFTERCELL</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>
"""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>
"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("word/document.xml", document)


def _load_table_library(engine, client, user_id, tmp_path, name):
    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore

    objects = LocalObjectStore(tmp_path)
    kb_id = client.post("/api/knowledge-bases", json={"name": name}).json()["id"]
    docx_path = tmp_path / "参数表.docx"
    _param_docx(docx_path)
    submit_upload(engine, objects, kb_id, user_id, "参数表.docx", docx_path.read_bytes())
    submit_upload(engine, objects, kb_id, user_id, "说明.txt", "第1章 说明\n普通正文 TXTONLY".encode())
    embedder = ScriptedEmbedder()
    while process_next(engine, objects, embedder):
        pass
    return kb_id


def _frozen():
    from config import config

    return (
        config.retrieve.top_k,
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
    ) == (3, 20, 10, 0.7, 1200)


def test_table_cell_records_the_loader_page_and_chunk(engine, monkeypatch, tmp_path):
    """表格编码如果没标上这一格的块和加载器页码，或回答模型被叫来改写，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker

    calls = {"model": 0}

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        calls["model"] += 1
        yield "不该调用"
        return {"answer": "不该调用", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="cell-page")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=OverlapReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = _load_table_library(engine, client, user_id, tmp_path, "格子页码库")
        table_id = next(row.id for row in _chunk_ids(engine, kb_id) if "PHASE10KEEP" in row.content)
        other_id = next(row.id for row in _chunk_ids(engine, kb_id) if "AFTERCELL" in row.content)
        session_id = client.post(f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "格子"}).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "PHASE10KEEP"},
        )) if item.get("done"))
        assert calls["model"] == 0
        assert "编码 | PHASE10KEEP" in done["answer"]
        assert "第1页" in done["answer"]
        assert "第2页" not in done["answer"]
        assert table_id not in done["answer"]
        matched = next(
            item for item in _passing_segments(_steps(engine, session_id, "PHASE10KEEP"))
            if item["id"] == table_id
        )
        assert matched["chapter"] == "第1章 参数"
        assert matched["version"] == 1
        assert all(item["id"] != other_id for item in _passing_segments(_steps(engine, session_id, "PHASE10KEEP")))
        assert _frozen()
    finally:
        _wipe(engine, user_id)


def test_txt_hit_has_no_invented_page(engine, monkeypatch, tmp_path):
    """没有页码的正文如果写出页，或切片 id 不属于这次命中，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.tools import sources_from_tool_output

    def compose_answer(query, history, tool_output):
        del query, history
        data = json.loads(tool_output)
        body = "\n".join(item["content"] for item in data)
        yield body
        return {"answer": body, "sources": sources_from_tool_output(tool_output), "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="txt-page")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=OverlapReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = _load_table_library(engine, client, user_id, tmp_path, "无页正文库")
        text_id = next(row.id for row in _chunk_ids(engine, kb_id) if "TXTONLY" in row.content)
        session_id = client.post(f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "无页"}).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "TXTONLY"},
        )) if item.get("done"))
        lines = [line for line in done["answer"].splitlines() if line.startswith("参考来源：")]
        assert lines
        assert all("页" not in line for line in lines)
        assert text_id not in done["answer"]
        matched = next(
            item for item in _passing_segments(_steps(engine, session_id, "TXTONLY"))
            if item["id"] == text_id
        )
        assert matched["chapter"] == "第1章 说明"
        assert matched["version"] == 1
        assert _frozen()
    finally:
        _wipe(engine, user_id)


def test_same_page_other_cell_does_not_pass(engine, monkeypatch, tmp_path):
    """同一页另一格的编码如果被当成这一格通过，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.tools import cite

    def swapped(hits):
        item = next(row for row in hits if "PHASE10KEEP" in str(row.get("content") or ""))
        meta = dict(item.get("metadata") or {})
        if not meta.get("source"):
            meta["source"] = item.get("source") or ""
        return "编码 | PAGE8NUM\n\n参考来源：" + cite(meta)

    monkeypatch.setattr("rag.tools.format_table_citation", swapped)
    with Session(engine) as session:
        user = AppUser(name="cell-swap")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=OverlapReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = _load_table_library(engine, client, user_id, tmp_path, "串格库")
        session_id = client.post(f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "串格"}).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "PHASE10KEEP"},
        )) if item.get("done"))
        assert done["answer"] == "知识库片段对不上这句引用"
        assert _steps(engine, session_id, "PHASE10KEEP")["status"] == "核对未通过"
    finally:
        _wipe(engine, user_id)


def test_code_missing_from_the_table_is_rejected(engine, monkeypatch, tmp_path):
    """表里没有的编码如果留在最终答复里，或被退回后改成已答复，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.tools import cite

    def ghost(hits):
        item = next(row for row in hits if "PHASE10KEEP" in str(row.get("content") or ""))
        meta = dict(item.get("metadata") or {})
        if not meta.get("source"):
            meta["source"] = item.get("source") or ""
        return "编码 GHOSTCODE\n\n参考来源：" + cite(meta)

    monkeypatch.setattr("rag.tools.format_table_citation", ghost)
    with Session(engine) as session:
        user = AppUser(name="cell-ghost")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=OverlapReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = _load_table_library(engine, client, user_id, tmp_path, "缺码库")
        session_id = client.post(f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "缺码"}).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "PHASE10KEEP"},
        )) if item.get("done"))
        assert "GHOSTCODE" not in done["answer"]
        assert done["answer"] == "知识库片段对不上这句引用"
        steps = _steps(engine, session_id, "PHASE10KEEP")
        assert steps["status"] == "核对未通过"
        retrievals = [
            item for item in steps["handoffs"]
            if item["role"] == "检索专员" and item.get("executed")
        ]
        assert len(retrievals) == 1
    finally:
        _wipe(engine, user_id)


def test_two_current_documents_keep_separate_chunk_ids(engine, monkeypatch):
    """两份当前文档天数不同时，如果收成一个 id、删掉一边，或把旧版年假并列进来，这个用例会失败。"""
    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.pg_vector_store import PgVectorStore
    from rag.text_splitter import Chunk
    from test_api import PassReranker
    from test_pg_store import _vector

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        yield "不该写"
        return {"answer": "不该写", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="cell-conflict")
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
        kb_id = client.post("/api/knowledge-bases", json={"name": "冲突天数库"}).json()["id"]
        store = PgVectorStore(kb_id, user_id, engine)
        store.write_chunks(
            [Chunk("员工每年年假为五天。", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        store.write_chunks(
            [Chunk("员工每年年假为九天。", {"source": "考勤制度.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "冲突"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))
        answer = done["answer"]
        assert "五天" in answer
        assert "九天" in answer
        assert "两边不一致。" in answer
        assert answer.index("五天") < answer.index("两边不一致。")
        assert answer.index("九天") < answer.index("两边不一致。")
        steps = _steps(engine, session_id, "年假有几天")
        segments = _passing_segments(steps)
        assert len(segments) == 2
        assert segments[0]["id"] != segments[1]["id"]
        assert {item["chapter"] for item in segments} == {"第3章", "第1章"}
        assert {item["version"] for item in segments} == {1}
        assert answer.count("参考来源：") == 2
        by_id = {row.id: row.content for row in _chunk_ids(engine, kb_id)}
        assert "五天" in by_id[segments[0]["id"]] or "五天" in by_id[segments[1]["id"]]
        assert "九天" in by_id[segments[0]["id"]] or "九天" in by_id[segments[1]["id"]]
        assert segments[0]["id"] not in answer
        assert segments[1]["id"] not in answer
        assert frozen == (3, 20, 10, 0.7, 1200)

        same = client.post("/api/knowledge-bases", json={"name": "只有当前版"}).json()["id"]
        same_store = PgVectorStore(same, user_id, engine)
        same_store.write_chunks(
            [Chunk("员工每年年假为三天。", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        same_store.write_chunks(
            [Chunk("员工每年年假为五天。", {"source": "员工手册.txt", "chapter": "第3章"})],
            [_vector(4)],
        )
        same_store.write_chunks(
            [Chunk("年假须提前申请。", {"source": "考勤制度.txt", "chapter": "第1章"})],
            [_vector(4)],
        )
        leave_id = client.post(f"/api/knowledge-bases/{same}/sessions", json={"name": "年假"}).json()["id"]
        leave = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{same}/sessions/{leave_id}/messages",
            json={"query": "年假有几天"},
        )) if item.get("done"))
        assert "五天" in leave["answer"]
        assert "不该写" not in leave["answer"]
        assert "三天" not in leave["answer"]
        assert "两边不一致" not in leave["answer"]
        assert "第2版" in leave["answer"]
    finally:
        _wipe(engine, user_id)


def _hit(content, chunk_id, *, source="备忘.txt", chapter="第4章", version=1, page=None):
    meta = {
        "id": chunk_id,
        "source": source,
        "chapter": chapter,
        "version": version,
        "content_type": "text",
    }
    if page is not None:
        meta["page"] = page
    return {
        "id": chunk_id,
        "content": content,
        "source": source,
        "metadata": meta,
        "score": 1,
    }


def test_review_hit_keeps_the_loader_page_and_omits_a_missing_one():
    """复盘块如果丢掉加载器页码，或给没有页的正文编一页，这个用例会失败。"""
    from rag.pipeline import _item
    from rag.vector_store import SearchResult

    paged = _item(SearchResult("编码 | PHASE10KEEP", {"id": "chunk-keep", "source": "参数表.docx", "page": 1}, 1.0))
    assert paged["page"] == 1
    plain = _item(SearchResult("会议室位于二楼东侧。", {"id": "chunk-txt", "source": "布告.txt"}, 1.0))
    assert "page" not in plain


def test_one_retry_stays_on_the_same_trace_and_scope(engine, monkeypatch):
    """退回如果另开一条 trace、换了范围、检索超过两次，或失败句写进了文档，这个用例会失败。"""
    import json

    from fastapi.testclient import TestClient

    from config import config
    from rag.api import create_app
    from rag.mcp_host import local_call_tool
    from test_api import PassReranker

    calls = []
    payloads = [
        json.dumps([_hit("这里没有那个编码。", "chunk-miss")], ensure_ascii=False),
        json.dumps([_hit("编码 PHASE10KEEP", "chunk-keep")], ensure_ascii=False),
    ]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        calls.append({"name": name, "arguments": dict(arguments), "scope": scope})
        if name != "rag_retrieve":
            return local_call_tool(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)
        return payloads[min(len(calls) - 1, len(payloads) - 1)]

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        yield "编码 GHOSTCODE"
        return {"answer": "编码 GHOSTCODE", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="cell-retry")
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
        kb_id = client.post("/api/knowledge-bases", json={"name": "退回一次库"}).json()["id"]
        session_id = client.post(f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "退回"}).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "编码是什么", "document": "备忘.txt"},
        )) if item.get("done"))
        assert "GHOSTCODE" not in done["answer"]
        assert "PHASE10KEEP" in done["answer"]
        assert "备忘.txt 第1版 第4章" in done["answer"]
        with engine.connect() as conn:
            traces = conn.execute(
                text("SELECT count(*) FROM query_trace WHERE session_id = :sid"),
                {"sid": session_id},
            ).scalar_one()
            stored = conn.execute(
                text("SELECT count(*) FROM chunk WHERE kb_id = :kb AND content LIKE '%GHOSTCODE%'"),
                {"kb": kb_id},
            ).scalar_one()
        assert traces == 1
        assert stored == 0
        assert len(calls) == 2
        assert calls[0]["scope"] == ("document", "备忘.txt")
        assert calls[1]["scope"] == calls[0]["scope"]
        assert calls[0]["arguments"]["query"] == "编码是什么"
        assert calls[1]["arguments"]["query"] == "编码是什么"
        assert calls[0]["arguments"]["top_k"] == calls[1]["arguments"]["top_k"]
        steps = _steps(engine, session_id, "编码是什么")
        assert steps["status"] == "已答复"
        checkers = [item for item in steps["handoffs"] if item["role"] == "核对专员"]
        assert checkers[0]["handed"] == "编码 GHOSTCODE"
        retrievals = [
            item for item in steps["handoffs"]
            if item["role"] == "检索专员" and item.get("executed")
        ]
        assert len(retrievals) == 2
        assert retrievals[1]["handed"] == ["备忘.txt 第1版 第4章"]
        matched = next(item for item in _passing_segments(steps) if item["id"] == "chunk-keep")
        assert matched["text"] == "编码 PHASE10KEEP"
        assert matched["chapter"] == "第4章"
        assert matched["version"] == 1
        assert frozen == (3, 20, 10, 0.7, 1200)
    finally:
        _wipe(engine, user_id)


def test_second_miss_does_not_search_a_third_time(engine, monkeypatch):
    """两次都对不上时如果再检索第三次，或状态不是核对未通过，这个用例会失败。"""
    import json

    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.mcp_host import local_call_tool
    from test_api import PassReranker

    calls = []

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        calls.append(name)
        if name != "rag_retrieve":
            return local_call_tool(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)
        if len(calls) == 1:
            return json.dumps([_hit("这里没有那个编码。", "chunk-miss")], ensure_ascii=False)
        return json.dumps({"not_found": True, "message": "知识库中未找到与问题相关的内容"}, ensure_ascii=False)

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        yield "编码 GHOSTCODE"
        return {"answer": "编码 GHOSTCODE", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    with Session(engine) as session:
        user = AppUser(name="cell-retry-miss")
        session.add(user)
        session.commit()
        user_id = user.id

    app = create_app(engine, user_id, embedding_model=ScriptedEmbedder(), reranker=PassReranker())
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "两次未过库"}).json()["id"]
        session_id = client.post(f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "未过"}).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "编码是什么", "document": "备忘.txt"},
        )) if item.get("done"))
        assert done["answer"] == "知识库片段对不上这句引用"
        assert calls.count("rag_retrieve") == 2
        steps = _steps(engine, session_id, "编码是什么")
        assert steps["status"] == "核对未通过"
        with engine.connect() as conn:
            traces = conn.execute(
                text("SELECT count(*) FROM query_trace WHERE session_id = :sid"),
                {"sid": session_id},
            ).scalar_one()
        assert traces == 1
    finally:
        _wipe(engine, user_id)
