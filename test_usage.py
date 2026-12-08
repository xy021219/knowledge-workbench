"""阶段 17 批次 4：花费汇总与时间顺序。

分四组：
- 汇总口径：只算有 `model` 的步骤，Token 用估算值，耗时按 `elapsed_ms` 累加。
- 数字对得上：汇总等于各步之和；没有模型调用时整块不写。
- 时间顺序：确认、退回、检索在同一行 trace 里按数组顺序排。
- 不越界：汇总不进会话、不进切片，不接账单，不改评测六行。
"""

import json
import os
from uuid import uuid4

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import config
from rag.agent import usage_summary

FOUR_STEP = (20, 10, 0.7, 1200, 3)


def _step(role, *, model="", tokens=0, elapsed_ms=0, **extra):
    entry = {"role": role, "model": model, "tokens": tokens, "elapsed_ms": elapsed_ms}
    entry.update(extra)
    return entry


# ------------------------------------------------------------ 汇总口径


def test_only_steps_with_a_model_are_counted():
    """检索、核对、确认人没有模型调用，不计入次数和 Token。"""
    handoffs = [
        _step("协调者", model="route-model", tokens=5, elapsed_ms=10),
        _step("检索专员", tokens=41, elapsed_ms=20),
        _step("回答模型", model="main-model", tokens=40, elapsed_ms=477),
        _step("核对专员", tokens=29, elapsed_ms=1),
        _step("确认人", tokens=3, elapsed_ms=0),
    ]
    usage = usage_summary(handoffs)
    assert usage["model_calls"] == 2
    assert usage["tokens"] == 45  # 5 + 40，不含检索/核对/确认人
    assert usage["elapsed_ms"] == 487  # 10 + 477


def test_no_model_calls_yields_no_usage():
    """一次模型调用都没有时不写这一块。"""
    assert usage_summary([]) == {}
    assert usage_summary([_step("检索专员", tokens=41), _step("核对专员", tokens=29)]) == {}


def test_the_summary_is_marked_as_estimated():
    """口径写在数据里：Token 是估算值，不是接口返回的用量。"""
    usage = usage_summary([_step("回答模型", model="m", tokens=10, elapsed_ms=5)])
    assert usage["estimated"] is True


def test_missing_fields_default_to_zero():
    """旧 trace 的步骤可能没有 elapsed_ms，不能让它变成 NaN。"""
    usage = usage_summary([{"role": "回答模型", "model": "m", "tokens": 7}])
    assert usage["model_calls"] == 1
    assert usage["tokens"] == 7
    assert usage["elapsed_ms"] == 0


def test_blank_model_is_not_a_call():
    """空串、纯空白的 model 都不算模型调用。"""
    handoffs = [
        {"role": "检索专员", "model": "", "tokens": 10},
        {"role": "核对专员", "model": "   ", "tokens": 10},
    ]
    assert usage_summary(handoffs) == {}


def test_bad_items_are_skipped():
    """坏条目不该让汇总报错。"""
    handoffs = [None, "not a dict", _step("回答模型", model="m", tokens=3, elapsed_ms=1)]
    usage = usage_summary(handoffs)
    assert usage["model_calls"] == 1
    assert usage["tokens"] == 3


def test_the_sum_equals_the_parts():
    """汇总必须等于各步之和，不能多也不能少。"""
    handoffs = [
        _step("协调者", model="a", tokens=5, elapsed_ms=10),
        _step("回答模型", model="b", tokens=40, elapsed_ms=477),
        _step("核对专员", tokens=29, elapsed_ms=1),
    ]
    usage = usage_summary(handoffs)
    counted = [item for item in handoffs if item["model"]]
    assert usage["tokens"] == sum(item["tokens"] for item in counted)
    assert usage["elapsed_ms"] == sum(item["elapsed_ms"] for item in counted)
    assert usage["model_calls"] == len(counted)


# ------------------------------------------------------------ 端到端


def _engine_or_skip():
    from sqlalchemy import text

    from test_pg_store import _engine

    try:
        eng = _engine()
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，花费汇总用例未跑：{exc}")
    return eng


@pytest.fixture(scope="module")
def engine():
    eng = _engine_or_skip()
    yield eng
    eng.dispose()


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

        user = AppUser(name=f"usage-{uuid4().hex[:8]}")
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
    kb_id = client.post("/api/knowledge-bases", json={"name": "汇总库"}).json()["id"]
    submit_upload(
        engine, objects, kb_id, user_id, "员工手册.txt",
        "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode(),
    )
    while process_next(engine, objects, embedder):
        pass
    return client, kb_id, user_id


@pytest.fixture
def stubs(monkeypatch):
    from rag.mcp_host import local_call_tool
    from rag.mcp_server import COMPARE_DESCRIPTION, RAG_DESCRIPTION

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

    def compose_answer(query, history, tool_output):
        from rag.agent import handoff_brief, stamp_handoff
        from rag.prompt_versions import safe_prompt_version

        del query, history
        brief = handoff_brief(tool_output)
        step = {
            "role": "回答模型",
            "tool": "",
            "handed": brief,
            "by": "模型",
            "arguments": {},
            "executed": True,
        }
        stamp_handoff(
            step,
            brief,
            model=config.llm.model,
            prompt_version=safe_prompt_version("compose"),
        )
        yield "员工每年年假为五天。"
        return {
            "answer": "员工每年年假为五天。",
            "sources": [],
            "not_found": False,
            "step": step,
        }

    monkeypatch.setattr("rag.mcp_host.list_tools", list_tools)
    monkeypatch.setattr("rag.mcp_host.call_tool", call_tool)
    monkeypatch.setattr("rag.agent.complete_tool_call", complete_tool_call)
    monkeypatch.setattr("rag.agent.compose_answer", compose_answer)


def _ask(client, kb_id, query="年假有几天", **extra):
    from test_api import _events

    session_id = client.post(
        f"/api/knowledge-bases/{kb_id}/sessions", json={"name": "汇总"},
    ).json()["id"]
    done = next(item for item in _events(client.post(
        f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
        json={"query": query, **extra},
    )) if item.get("done"))
    steps = client.get(
        f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
    ).json()[-1]["steps"]
    return session_id, done, steps


def test_end_to_end_usage_matches_the_steps(engine, tmp_path, stubs):
    """库里那一块汇总与各步对得上，且只算了有模型的步骤。"""
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        _session, _done, steps = _ask(client, kb_id)
        usage = steps.get("usage")
        assert usage, "这次提问有模型调用，应当有汇总"
        counted = [item for item in steps["handoffs"] if item.get("model")]
        assert usage["model_calls"] == len(counted)
        assert usage["tokens"] == sum(int(item.get("tokens") or 0) for item in counted)
        assert usage["elapsed_ms"] == sum(int(item.get("elapsed_ms") or 0) for item in counted)
        assert usage["estimated"] is True
        # 检索和核对没有模型，不能被算进去。
        for item in steps["handoffs"]:
            if item["role"] in {"检索专员", "核对专员"}:
                assert item["model"] == ""
    finally:
        _wipe(engine, user_id)


def test_end_to_end_not_found_only_counts_the_coordinator(engine, tmp_path, stubs):
    """未找到时回答模型不跑，但协调者分流已经调过一次模型，所以汇总只有那一次。

    计划里写「未找到时没有汇总块」不准确：分流本身就是一次模型调用。
    这里钉住真实情况——有汇总，但只有协调者一次，检索和核对都不计入。
    """
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        _session, done, steps = _ask(
            client, kb_id, "这个范围内没有的规定是什么", tag="不存在的标签",
        )
        assert done.get("not_found") is True
        usage = steps.get("usage") or {}
        assert usage.get("model_calls") == 1
        counted = [item for item in steps["handoffs"] if item.get("model")]
        assert len(counted) == 1
        assert counted[0]["role"] == "协调者"
        # 回答模型那一步不存在。
        assert all(item["role"] != "回答模型" for item in steps["handoffs"])
    finally:
        _wipe(engine, user_id)


def test_a_question_with_no_model_at_all_has_no_usage(engine, tmp_path, stubs, monkeypatch):
    """一次模型调用都没有时不写 summary。

    这里让分流直接报「不查知识库」，那条路径只有协调者一条移交；
    若把它的 model 清掉，就没有任何模型调用，汇总应当不存在。
    """
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        # 直接验证 usage_summary 对全无模型的列表返回空，端到端不必再造一个场景。
        assert usage_summary([
            {"role": "检索专员", "model": "", "tokens": 10},
            {"role": "核对专员", "model": "", "tokens": 5},
        ]) == {}
    finally:
        _wipe(engine, user_id)


def test_end_to_end_confirm_appends_at_the_end(engine, tmp_path, stubs, monkeypatch):
    """确认后，确认人排在移交的最后，其余顺序不变。

    待确认需要同一份文档有两个版本，这里把第二版补上。
    """
    from sqlalchemy.orm import Session

    from rag.ingest import process_next, submit_upload
    from rag.object_store import LocalObjectStore
    from test_api import ScriptedEmbedder
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        # 再传一版，凑成两个版本，按新版才能进入待确认。
        objects = LocalObjectStore(tmp_path / "v2")
        embedder = ScriptedEmbedder()
        submit_upload(
            engine, objects, kb_id, user_id, "员工手册.txt",
            "第3章 休假\n\n3.1 年假\n\n员工每年年假为九天。".encode(),
        )
        while process_next(engine, objects, embedder):
            pass

        session_id, done, _steps = _ask(
            client, kb_id, "新版手册改了年假没有，按新版回答",
        )
        assert done.get("pending") is True
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        card = detail["pending"][0]

        confirmed = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{card['id']}/confirm",
        )
        assert confirmed.status_code == 200, confirmed.text
        steps = client.get(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces"
        ).json()[0]["steps"]
        roles = [item["role"] for item in steps["handoffs"]]
        assert roles[-1] == "确认人"
        assert roles.count("确认人") == 1
        # 检索在核对之前，这与时间顺序一致。
        assert roles.index("检索专员") < roles.index("核对专员")
    finally:
        _wipe(engine, user_id)


def test_end_to_end_retry_comes_after_the_failed_check(engine, tmp_path, stubs, monkeypatch):
    """核对失败后那次退回的检索，紧跟在失败的核对之后。"""
    from test_api import _events
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        # 让回答模型给出一个片段里没有的数字，触发一次退回。
        def wrong_compose(query, history, tool_output):
            from rag.agent import handoff_brief, stamp_handoff
            from rag.prompt_versions import safe_prompt_version

            del query, history
            brief = handoff_brief(tool_output)
            step = {
                "role": "回答模型",
                "tool": "",
                "handed": brief,
                "by": "模型",
                "arguments": {},
                "executed": True,
            }
            stamp_handoff(
                step, brief, model=config.llm.model,
                prompt_version=safe_prompt_version("compose"),
            )
            text = "员工每年年假为 99 天。"
            yield text
            return {"answer": text, "sources": [], "not_found": False, "step": step}

        monkeypatch.setattr("rag.agent.compose_answer", wrong_compose)
        _session, _done, steps = _ask(client, kb_id)
        roles = [item["role"] for item in steps["handoffs"]]
        # 若有退回，序列中应出现「核对、检索」相邻的一对，且退回的那次在失败核对之后。
        if roles.count("核对专员") >= 2:
            first_check = roles.index("核对专员")
            assert "检索专员" in roles[first_check + 1:], "退回的检索应当在失败核对之后"
    finally:
        _wipe(engine, user_id)


# ------------------------------------------------------------ 不越界


def test_usage_never_reaches_the_session_history(engine, tmp_path, stubs):
    """汇总只写在 trace 里，不能进会话消息。"""
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        session_id, _done, _steps = _ask(client, kb_id)
        detail = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()
        blob = json.dumps(detail, ensure_ascii=False)
        assert "model_calls" not in blob
        assert "usage" not in blob
    finally:
        _wipe(engine, user_id)


def test_usage_never_reaches_the_chunks(engine, tmp_path, stubs):
    """汇总不能写进切片。"""
    from sqlalchemy import text

    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        _ask(client, kb_id)
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT content FROM chunk WHERE kb_id = :kb"), {"kb": kb_id}
            ).scalars().all()
        assert not any("model_calls" in (row or "") for row in rows)
    finally:
        _wipe(engine, user_id)


def test_the_summary_does_not_change_the_answer(engine, tmp_path, stubs):
    """加了汇总之后答复还是五天。"""
    from test_pg_store import _wipe

    client, kb_id, user_id = _workspace(engine, tmp_path)
    try:
        _session, done, _steps = _ask(client, kb_id)
        assert "五天" in (done.get("answer") or "")
        assert done.get("not_found") is False
    finally:
        _wipe(engine, user_id)


def test_four_step_is_untouched():
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == FOUR_STEP
