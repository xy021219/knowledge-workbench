"""阶段 13：点名多份当前文档才拆段，再按段顺序检索。"""

import json
import os

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest
from sqlalchemy.orm import Session

from config import config
from db.models import Document, DocumentVersion
from rag.agent import plan_segments
from test_api import ScriptedEmbedder, _events, _login
from test_pg_store import _engine, _wipe


FILES = ["布告.txt", "员工手册.txt", "参数表.docx"]


def _names(result):
    return [item["filename"] for item in result["segments"]]


def test_two_named_files_keep_the_order_they_appear():
    result = plan_segments("先看员工手册.txt，再看布告.txt", FILES)
    assert _names(result) == ["员工手册.txt", "布告.txt"]
    assert [item["query"] for item in result["segments"]] == [
        "先看员工手册.txt，再看布告.txt",
        "先看员工手册.txt，再看布告.txt",
    ]
    assert result["truncated"] is False


def test_a_repeated_filename_is_one_segment():
    result = plan_segments("员工手册.txt和布告.txt，再看员工手册.txt", FILES)
    assert _names(result) == ["员工手册.txt", "布告.txt"]
    assert result["truncated"] is False


def test_a_shorter_name_inside_a_longer_filename_is_not_another_segment():
    result = plan_segments("员工手册.txt里的年假", ["员工手册.txt", "手册.txt"])
    assert result == {"segments": [], "truncated": False}


def test_a_filename_outside_the_given_list_is_not_a_segment():
    result = plan_segments("员工手册.txt和布告.txt以及参数表.docx", ["员工手册.txt", "布告.txt"])
    assert _names(result) == ["员工手册.txt", "布告.txt"]
    assert result["truncated"] is False


def test_the_limit_comes_from_config_and_marks_the_rest_unsearched():
    assert config.agent.segment_limit == 3
    previous = config.agent.segment_limit
    config.agent.segment_limit = 2
    try:
        result = plan_segments("布告.txt、员工手册.txt、参数表.docx", FILES)
    finally:
        config.agent.segment_limit = previous
    assert _names(result) == ["布告.txt", "员工手册.txt"]
    assert result["truncated"] is True
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == (20, 10, 0.7, 1200, 3)


def test_a_single_point_question_and_ruled_questions_do_not_split():
    assert plan_segments("年假有几天", FILES) == {"segments": [], "truncated": False}
    assert plan_segments("只看员工手册.txt", FILES) == {"segments": [], "truncated": False}
    assert plan_segments("对照员工手册.txt和布告.txt", FILES) == {"segments": [], "truncated": False}
    assert plan_segments("员工手册.txt和布告.txt，按新版回答", FILES) == {
        "segments": [],
        "truncated": False,
    }


@pytest.fixture(scope="module")
def engine():
    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(__import__("sqlalchemy").text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，分段检索未跑：{exc}")
    yield eng
    eng.dispose()


def _ready_document(session, kb_id, user_id, filename, *, status="ready"):
    document = Document(kb_id=kb_id, filename=filename, created_by=user_id)
    session.add(document)
    session.flush()
    session.add(DocumentVersion(
        document_id=document.id,
        version_no=1,
        object_key=f"segments/{filename}",
        checksum="a" * 64,
        status=status,
        is_current=True,
        created_by=user_id,
    ))
    return document


def test_named_documents_are_retrieved_one_by_one(engine, tmp_path, monkeypatch):
    """点名的两份如果并成一次检索、范围没分开、或写成两行 trace，这个用例会失败。"""
    from uuid import UUID

    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.object_store import LocalObjectStore

    seen = []
    choices = []

    def complete_tool_call(query, *, tools, tool_choice):
        names = [getattr(item, "name", "") for item in tools]
        choices.append(tool_choice)
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        if query == "两条检索":
            return [
                {"name": "rag_retrieve", "arguments": {"query": query, "top_k": 3}},
                {"name": "rag_retrieve", "arguments": {"query": "另一句", "top_k": 3}},
            ]
        return [{"name": "rag_retrieve", "arguments": {"query": query, "top_k": 3}}]

    def list_tools():
        return [{"name": "rag_retrieve", "description": "检索当前库"}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        del name, kb_id, user_id
        seen.append({"scope": scope, "arguments": dict(arguments)})
        filename = scope[1] if scope else "员工手册.txt"
        return json.dumps([{
            "content": f"{filename}里写了正文",
            "metadata": {"source": filename},
            "source": filename,
            "score": 1,
            "id": filename,
        }], ensure_ascii=False)

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        yield "已按检索原文回答。"
        return {"answer": "已按检索原文回答。", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)

    with Session(engine) as session:
        from db.models import AppUser

        user = AppUser(name="segment-retrieve-owner")
        session.add(user)
        session.commit()
        user_id = user.id
    app = create_app(
        engine, user_id, embedding_model=ScriptedEmbedder(),
        reranker=OverlapReranker(), objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "分段检索"}).json()["id"]
        with Session(engine) as session:
            _ready_document(session, UUID(kb_id), user_id, "员工手册.txt")
            _ready_document(session, UUID(kb_id), user_id, "布告.txt")
            _ready_document(session, UUID(kb_id), user_id, "草稿.txt", status="failed")
            session.commit()
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "分段"},
        ).json()["id"]

        def ask(query, **extra):
            seen.clear()
            choices.clear()
            done = next(item for item in _events(client.post(
                f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
                json={"query": query, **extra},
            )) if item.get("done"))
            with engine.connect() as conn:
                traces = conn.execute(
                    text(
                        "SELECT count(*) FROM query_trace "
                        "WHERE session_id = :sid AND query = :query"
                    ),
                    {"sid": session_id, "query": query},
                ).scalar()
            from test_api import _steps

            return done, _steps(engine, session_id, query), traces

        question = "先看员工手册.txt，再看布告.txt，不要看草稿.txt"
        done, steps, traces = ask(question)
        retrievals = [item for item in steps["handoffs"] if item["role"] == "检索专员"]
        assert traces == 1
        assert [item["arguments"]["filename"] for item in retrievals] == ["员工手册.txt", "布告.txt"]
        assert [item["arguments"]["query"] for item in retrievals] == [question, question]
        assert [item["scope"] for item in seen] == [
            ("document", "员工手册.txt"),
            ("document", "布告.txt"),
        ]
        assert all(item["executed"] is True and item["via"] == "mcp" for item in retrievals)
        assert all(item["tool"] == "rag_retrieve" for item in retrievals)
        assert "员工手册.txt" in retrievals[0]["handed"]
        assert "布告.txt" in retrievals[1]["handed"]
        assert steps["handoffs"][0]["role"] == "协调者"
        assert "rag_retrieve" not in choices
        messages = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["messages"]
        assert [item["role"] for item in messages] == ["user", "assistant"]

        holiday, holiday_steps, holiday_traces = ask("年假有几天")
        holiday_retrievals = [
            item for item in holiday_steps["handoffs"] if item["role"] == "检索专员" and item["executed"]
        ]
        assert holiday_traces == 1
        assert len(holiday_retrievals) == 1
        assert holiday_retrievals[0]["tool"] == "rag_retrieve"
        assert seen[0]["scope"] is None
        roles = [(item["role"], item["tool"]) for item in holiday_steps["handoffs"]]
        assert roles[0] == ("协调者", "lookup_knowledge")
        assert ("检索专员", "rag_retrieve") in roles
        assert all(item["role"] != "对照专员" for item in holiday_steps["handoffs"])

        paired, paired_steps, _paired_traces = ask("两条检索")
        rejected = [item for item in paired_steps["handoffs"] if item["role"] == "检索专员"]
        assert rejected[0]["executed"] is True
        assert rejected[1]["executed"] is False
        assert rejected[1]["handed"] == "本阶段不并行检索"
        assert len(seen) == 1

        limited, limited_steps, _limited_traces = ask(
            "员工手册.txt和布告.txt分别写了什么", document="员工手册.txt",
        )
        limited_retrievals = [
            item for item in limited_steps["handoffs"] if item["role"] == "检索专员" and item["executed"]
        ]
        assert len(limited_retrievals) == 1
        assert seen[0]["scope"] == ("document", "员工手册.txt")
        assert (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
            config.retrieve.top_k,
        ) == (20, 10, 0.7, 1200, 3)
        assert config.agent.step_timeout_seconds == 30
        assert done["not_found"] is False
        assert limited["answer"]
    finally:
        _wipe(engine, user_id)


def test_a_slow_segment_times_out_the_whole_question(engine, tmp_path, monkeypatch):
    """某一段超时如果仍交出前一段当答复，或把超时上限改大，这个用例会失败。"""
    import time
    from uuid import UUID

    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.object_store import LocalObjectStore

    composed = {"count": 0}

    def complete_tool_call(query, *, tools, tool_choice):
        del query, tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": "不应走到这里"}}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        del name, arguments, kb_id, user_id
        if scope == ("document", "布告.txt"):
            time.sleep(0.2)
        filename = scope[1] if scope else "未分段"
        return json.dumps([{
            "content": "这一段不该成为最终答复",
            "metadata": {"source": filename},
            "source": filename,
            "score": 1,
            "id": filename,
        }], ensure_ascii=False)

    def compose_answer(query, history, tool_output):
        del query, history, tool_output
        composed["count"] += 1
        yield "不该写出的答复"
        return {"answer": "不该写出的答复", "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    monkeypatch.setattr("rag.mcp_host.list_tools", lambda: [{"name": "rag_retrieve", "description": "检索"}])
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    previous = config.agent.step_timeout_seconds
    config.agent.step_timeout_seconds = 0.05
    with Session(engine) as session:
        from db.models import AppUser

        user = AppUser(name="segment-timeout-owner")
        session.add(user)
        session.commit()
        user_id = user.id
    app = create_app(
        engine, user_id, embedding_model=ScriptedEmbedder(),
        reranker=OverlapReranker(), objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "分段超时"}).json()["id"]
        with Session(engine) as session:
            _ready_document(session, UUID(kb_id), user_id, "员工手册.txt")
            _ready_document(session, UUID(kb_id), user_id, "布告.txt")
            session.commit()
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "超时"},
        ).json()["id"]
        done = next(item for item in _events(client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "员工手册.txt和布告.txt"},
        )) if item.get("done"))
        from test_api import _steps

        steps = _steps(engine, session_id, "员工手册.txt和布告.txt")
        assert done["answer"] == ""
        assert "这一段不该成为最终答复" not in done["answer"]
        assert steps["status"] == "超时"
        assert composed["count"] == 0
        assert config.agent.step_timeout_seconds == 0.05
    finally:
        config.agent.step_timeout_seconds = previous
        _wipe(engine, user_id)


def _hit(filename, content, hit_id):
    return json.dumps([{
        "content": content,
        "metadata": {"source": filename},
        "source": filename,
        "score": 1,
        "id": hit_id,
    }], ensure_ascii=False)


_NOT_FOUND = json.dumps({
    "not_found": True,
    "message": "知识库中未找到与问题相关的内容",
}, ensure_ascii=False)


def test_merged_segments_keep_their_own_sources(engine, tmp_path, monkeypatch):
    """归并如果揉成没有出处的一段、丢掉冲突的一边，或截断后仍写出没查的文件，这个用例会失败。"""
    from pathlib import Path
    from uuid import UUID

    from fastapi.testclient import TestClient

    from rag.api import create_app
    from rag.eval import OverlapReranker
    from rag.object_store import LocalObjectStore
    from test_api import _steps

    seen = []
    mode = {"name": "conflict"}

    def complete_tool_call(query, *, tools, tool_choice):
        del query, tool_choice
        names = [getattr(item, "name", "") for item in tools]
        if "lookup_knowledge" in names:
            return [{"name": "lookup_knowledge", "arguments": {}}]
        return [{"name": "rag_retrieve", "arguments": {"query": "年假有几天", "top_k": 3}}]

    def call_tool(name, arguments, *, kb_id, user_id, scope):
        del name, arguments, kb_id, user_id
        seen.append(scope)
        filename = scope[1] if scope else ""
        if mode["name"] == "holiday":
            return _hit("员工手册.txt", "员工每年年假为五天。", "holiday-5")
        if mode["name"] == "miss" and filename == "布告.txt":
            return _NOT_FOUND
        if mode["name"] == "docx" and filename == "参数表.docx":
            return _NOT_FOUND
        if mode["name"] == "none":
            return _NOT_FOUND
        if filename == "布告.txt" and mode["name"] == "other":
            return _hit("布告.txt", "食堂开放时间见布告。", "notice-canteen")
        if filename == "布告.txt":
            return _hit("布告.txt", "员工每年年假为3天。", "notice-3")
        return _hit("员工手册.txt", "员工每年年假为5天。", "handbook-5")

    def compose_answer(query, history, tool_output):
        del query, history
        text_out = "员工每年年假为五天。" if "五天" in (tool_output or "") else "已按检索原文回答。"
        yield text_out
        return {"answer": text_out, "sources": [], "not_found": False}

    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)
    monkeypatch.setattr("rag.mcp_host.list_tools", lambda: [{"name": "rag_retrieve", "description": "检索"}])
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)

    with Session(engine) as session:
        from db.models import AppUser

        user = AppUser(name="segment-merge-owner")
        session.add(user)
        session.commit()
        user_id = user.id
    app = create_app(
        engine, user_id, embedding_model=ScriptedEmbedder(),
        reranker=OverlapReranker(), objects=LocalObjectStore(tmp_path),
    )
    client = TestClient(app)
    _login(client, engine, user_id)
    previous = config.agent.segment_limit
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "分段归并"}).json()["id"]
        with Session(engine) as session:
            _ready_document(session, UUID(kb_id), user_id, "员工手册.txt")
            _ready_document(session, UUID(kb_id), user_id, "布告.txt")
            _ready_document(session, UUID(kb_id), user_id, "参数表.docx")
            session.commit()
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "归并"},
        ).json()["id"]

        def ask(query):
            seen.clear()
            done = next(item for item in _events(client.post(
                f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
                json={"query": query},
            )) if item.get("done"))
            return done, _steps(engine, session_id, query)

        config.agent.segment_limit = 1
        mode["name"] = "conflict"
        capped, _capped_steps = ask("员工手册.txt和布告.txt的年假")
        assert capped["answer"].count("员工每年年假为5天。") == 1
        assert "参考来源：员工手册.txt" in capped["answer"]
        assert "员工每年年假为3天。" not in capped["answer"]
        assert "这次只查了前几段" in capped["answer"]
        assert seen == [("document", "员工手册.txt")]

        config.agent.segment_limit = 3
        mode["name"] = "conflict"
        both, both_steps = ask("员工手册.txt和布告.txt的年假")
        assert "员工每年年假为5天。" in both["answer"]
        assert "员工每年年假为3天。" in both["answer"]
        assert "参考来源：员工手册.txt" in both["answer"]
        assert "参考来源：布告.txt" in both["answer"]
        assert "两边不一致。" in both["answer"]
        assert "这次只查了前几段" not in both["answer"]
        checkers = [item for item in both_steps["handoffs"] if item["role"] == "核对专员"]
        assert len(checkers) == 1
        assert {item["id"]: item["text"] for item in checkers[0]["segments"]} == {
            "handbook-5": "员工每年年假为5天。",
            "notice-3": "员工每年年假为3天。",
        }
        assert all(item["role"] != "冲突专员" for item in both_steps["handoffs"])
        assert len(seen) == 2
        messages = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["messages"]
        assert [item["role"] for item in messages].count("assistant") == 2
        assert "score" not in messages[-1]["content"]

        mode["name"] = "other"
        other, _other_steps = ask("员工手册.txt和布告.txt分别写什么")
        assert "两边不一致" not in other["answer"]
        assert "食堂开放时间见布告。" in other["answer"]
        assert "参考来源：布告.txt" in other["answer"]

        mode["name"] = "miss"
        missed, _missed_steps = ask("员工手册.txt和布告.txt的年假")
        assert "员工每年年假为5天。" in missed["answer"]
        assert "未找到：布告.txt" in missed["answer"]
        assert "5天" not in missed["answer"].split("未找到：", 1)[1]
        assert "参考来源：布告.txt" not in missed["answer"]

        mode["name"] = "docx"
        docx_miss, docx_steps = ask("员工手册.txt和参数表.docx的年假")
        assert "员工每年年假为5天。" in docx_miss["answer"]
        assert "未找到：参数表.docx" in docx_miss["answer"]
        assert "知识库片段对不上这句引用" not in docx_miss["answer"]
        assert "参考来源：参数表.docx" not in docx_miss["answer"]
        assert "5天" not in docx_miss["answer"].split("未找到：", 1)[1]
        assert seen == [("document", "员工手册.txt"), ("document", "参数表.docx")]
        docx_checkers = [item for item in docx_steps["handoffs"] if item["role"] == "核对专员"]
        assert len(docx_checkers) == 1

        mode["name"] = "none"
        empty, empty_steps = ask("员工手册.txt和布告.txt的年假")
        assert empty["not_found"] is True
        assert empty["answer"] == "知识库中未找到与问题相关的内容"
        assert "参考来源" not in empty["answer"]
        assert "这次只查了前几段" not in empty["answer"]
        assert all(item["role"] != "核对专员" for item in empty_steps["handoffs"])

        mode["name"] = "holiday"
        holiday, _holiday_steps = ask("年假有几天")
        assert "五天" in holiday["answer"]
        assert "这次只查了前几段" not in holiday["answer"]
        assert seen == [None]
        cases = json.loads((Path(__file__).resolve().parent / "eval" / "trajectory.json").read_text(encoding="utf-8"))
        leave = next(item for item in cases["cases"] if item["question"] == "年假有几天")
        assert leave["roles"] == [
            {"role": "协调者", "tool": "lookup_knowledge"},
            {"role": "检索专员", "tool": "rag_retrieve"},
            {"role": "核对专员", "tool": "check_citation"},
        ]
        assert (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.max_tokens,
            config.retrieve.top_k,
        ) == (20, 10, 0.7, 1200, 3)
    finally:
        config.agent.segment_limit = previous
        _wipe(engine, user_id)
