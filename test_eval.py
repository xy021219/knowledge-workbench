"""评测命令。退出码不因某一项数字低而失败；拒答返回 not_found 时要记对。"""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")


ROOT = Path(__file__).resolve().parent


def test_eval_command_prints_four_counts_and_counts_refusal():
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        [sys.executable, "-m", "rag.eval"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    counts = {}
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in {"召回", "上下文章节", "引用", "拒答"}:
            counts[parts[0]] = int(parts[1])
    assert counts["召回"] == 1
    assert counts["上下文章节"] == 1
    assert counts["引用"] == 1
    assert counts["拒答"] == 0


def test_refusal_counts_only_when_the_tool_returns_not_found():
    from rag.eval import _score

    case = {
        "question": "火星基地驻留代号 MXBASE9 怎么规定",
        "document": "",
        "chapter": "",
        "not_found": True,
    }
    missed = _score(
        case,
        [{"content": "别的章节", "metadata": {"source": "note.txt", "chapter": "第1章 其它"}, "source": "note.txt"}],
        {"recall": {"vector": [], "lexical": []}, "context": []},
    )
    refused = _score(
        case,
        {"not_found": True, "message": "知识库中未找到与问题相关的内容"},
        {"recall": {"vector": [], "lexical": []}, "context": [], "not_found": True},
    )
    assert missed["拒答"] == 0
    assert refused["拒答"] == 1


def _run_eval():
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "rag.eval"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )


def _mark_lines(stdout: str) -> list[list[str]]:
    found = []
    for line in stdout.splitlines():
        if line.startswith("标记\t"):
            found.append(line.split("\t"))
    return found


def test_eval_lists_answer_marks_and_keeps_the_four_counts():
    """标记如果改了四项计数、不该答被当成必须拒答，或别人的标记也打出来，这个用例会失败。"""
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import Session

    from config import config
    from db.models import AppUser
    from rag.api import create_app
    from test_pg_store import _engine, _wipe

    engine = _engine()
    with Session(engine) as session:
        user = AppUser(name="mark-owner")
        session.add(user)
        session.commit()
        user_id = user.id

    def answerer(retriever, query, history):
        del retriever, query, history
        yield "命中"
        return {
            "answer": "命中",
            "sources": ["handbook.txt 第1版 第3章"],
            "not_found": False,
        }

    app = create_app(engine, user_id, embedding_model=None, answerer=answerer)
    client = TestClient(app)
    from test_api import _login
    _login(client, engine, user_id)
    other_id = None
    frozen = (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.fallback_top_k,
        config.retrieve.top_k,
    )
    try:
        kb_id = client.post("/api/knowledge-bases", json={"name": "评测语料"}).json()["id"]
        session_id = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions",
            json={"name": "标记"},
        ).json()["id"]
        asked = client.post(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages",
            json={"query": "MARKQ9 年假在哪"},
        )
        assert asked.status_code == 200
        messages = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["messages"]
        assistant = next(item for item in messages if item["role"] == "assistant")
        user_message = next(item for item in messages if item["role"] == "user")
        rejected_role = client.put(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages/{user_message['id']}/mark",
            json={"label": "引用错"},
        )
        assert rejected_role.status_code == 400
        rejected_label = client.put(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages/{assistant['id']}/mark",
            json={"label": "差不多"},
        )
        assert rejected_label.status_code == 400

        other = client.post(
            f"/api/knowledge-bases/{kb_id}/members",
            json={"name": "标记别人", "role": "只读"},
        ).json()
        other_id = other["user_id"]
        other_client = TestClient(app)
        _login(other_client, engine, other_id)
        assert other_client.put(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages/{assistant['id']}/mark",
            json={"label": "引用对"},
        ).status_code == 404
        other_kb = other_client.post(
            "/api/knowledge-bases",
            json={"name": "别的标记库"},
        ).json()["id"]
        other_session = other_client.post(
            f"/api/knowledge-bases/{other_kb}/sessions",
            json={"name": "别人的会话"},
        ).json()["id"]
        assert other_client.post(
            f"/api/knowledge-bases/{other_kb}/sessions/{other_session}/messages",
            json={"query": "OTHERMARK9 另一句"},
        ).status_code == 200
        other_messages = other_client.get(
            f"/api/knowledge-bases/{other_kb}/sessions/{other_session}",
        ).json()["messages"]
        other_answer = next(item for item in other_messages if item["role"] == "assistant")
        assert other_client.put(
            f"/api/knowledge-bases/{other_kb}/sessions/{other_session}/messages/{other_answer['id']}/mark",
            json={"label": "引用错"},
        ).status_code == 200

        marked = client.put(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages/{assistant['id']}/mark",
            json={"label": "引用错"},
        )
        assert marked.status_code == 200
        assert marked.json()["label"] == "引用错"
        again = client.put(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages/{assistant['id']}/mark",
            json={"label": "引用错"},
        )
        assert again.status_code == 200
        seen = client.get(f"/api/knowledge-bases/{kb_id}/sessions/{session_id}").json()["messages"]
        assert [item["mark"] for item in seen if item["role"] == "assistant"] == ["引用错"]

        baseline = (ROOT / "eval" / "baseline.json").read_text(encoding="utf-8")
        first = _run_eval()
        assert first.returncode == 0, first.stderr
        counts = _counts(first.stdout)
        assert counts == {"召回": 1, "上下文章节": 1, "引用": 1, "拒答": 0}
        assert _mark_lines(first.stdout) == [[
            "标记",
            "MARKQ9 年假在哪",
            "引用错",
            "handbook.txt 第1版 第3章",
        ]]
        assert "OTHERMARK9" not in first.stdout
        assert (ROOT / "eval" / "baseline.json").read_text(encoding="utf-8") == baseline

        changed = client.put(
            f"/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages/{assistant['id']}/mark",
            json={"label": "不该答"},
        )
        assert changed.status_code == 200
        second = _run_eval()
        assert second.returncode == 0, second.stderr
        assert _counts(second.stdout)["拒答"] == 0
        assert _mark_lines(second.stdout) == [[
            "标记",
            "MARKQ9 年假在哪",
            "不该答",
            "handbook.txt 第1版 第3章",
        ]]
        assert (
            config.recall.top_k,
            config.rerank.candidate_k,
            config.filter.min_score,
            config.filter.fallback_top_k,
            config.retrieve.top_k,
        ) == frozen
    finally:
        _wipe(engine, user_id)
        if other_id is not None:
            _wipe(engine, other_id)


def _counts(stdout: str) -> dict:
    counts = {}
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in {"召回", "上下文章节", "引用", "拒答"}:
            counts[parts[0]] = int(parts[1])
    return counts
