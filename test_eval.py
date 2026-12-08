"""评测命令。退出码不因某一项数字低而失败；拒答返回 not_found 时要记对。"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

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
    assert "年假有几天" not in completed.stdout
    assert "按新版回答" not in completed.stdout
    assert "这个范围内没有的规定是什么" not in completed.stdout
    assert _role_order_count(completed.stdout) == 1
    assert _confirm_count(completed.stdout) == 4
    assert "裁判" not in completed.stdout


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
        assert _role_order_count(first.stdout) == 1
        assert _confirm_count(first.stdout) == 4
        assert "裁判" not in first.stdout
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
        assert _role_order_count(second.stdout) == _role_order_count(first.stdout)
        assert _confirm_count(second.stdout) == _confirm_count(first.stdout)
        assert "裁判" not in second.stdout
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


def test_annual_leave_handoff_is_three_roles_and_the_current_version():
    """年假如果多了对照专员或确认人、少了核对，或正文不是第 2 版的五天，这个用例会失败。"""
    from rag.eval import _annual_leave_turn, _prepare_database, _seed, _wipe

    engine = _prepare_database()
    user_id, _corpus_id = _seed(engine)
    frozen = _frozen_k()
    try:
        turn = _annual_leave_turn(engine, user_id)
    finally:
        _wipe(engine, user_id)
        engine.dispose()
    assert [(item["role"], item["tool"]) for item in turn["handoffs"]] == [
        ("协调者", "lookup_knowledge"),
        ("检索专员", "rag_retrieve"),
        ("核对专员", "check_citation"),
    ]
    assert "五天" in turn["answer"]
    assert "第2版" in turn["answer"]
    assert "三天" not in turn["answer"]
    assert _frozen_k() == frozen


def test_swapped_role_order_counts_zero_and_does_not_raise(monkeypatch, capsys):
    """期望改成先对照后检索时如果仍算通过，或因此让命令失败退出，这个用例会失败。"""
    from rag import eval as eval_mod

    handoffs = [
        {"role": "协调者", "tool": "lookup_knowledge"},
        {"role": "检索专员", "tool": "rag_retrieve"},
        {"role": "核对专员", "tool": "check_citation"},
    ]
    swapped = [
        {"role": "对照专员", "tool": "compare_points"},
        {"role": "检索专员", "tool": "rag_retrieve"},
    ]
    assert eval_mod._count_role_order([{"roles": swapped}], [handoffs]) == 0

    def fake_run():
        return {
            "召回": 1,
            "上下文章节": 1,
            "引用": 1,
            "拒答": 0,
            "角色顺序": 0,
            "确认门": 0,
        }, []

    monkeypatch.setattr(eval_mod, "run", fake_run)
    assert eval_mod.main() == 0
    captured = capsys.readouterr().out
    assert "角色顺序 0" in captured
    assert "确认门 0" in captured


def _frozen_k():
    from config import config

    return (
        config.retrieve.top_k,
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
    )


def test_confirm_gate_pending_empty_scope_and_check():
    """按新版如果没停在待确认、空范围进了对照、或核对失败被写成已答复，这个用例会失败。"""
    from sqlalchemy import text

    from rag.eval import _confirm_turns, _prepare_database, _seed, _wipe

    engine = _prepare_database()
    user_id, _corpus_id = _seed(engine)
    frozen = _frozen_k()
    try:
        turns = _confirm_turns(engine, user_id)
        with engine.connect() as conn:
            messages = conn.execute(
                text(
                    "SELECT count(*) FROM chat_message "
                    "WHERE session_id IN ("
                    "SELECT id FROM chat_session WHERE kb_id IN ("
                    "SELECT id FROM knowledge_base WHERE owner_id = :user_id))"
                ),
                {"user_id": user_id},
            ).scalar_one()
    finally:
        _wipe(engine, user_id)
        engine.dispose()
    assert messages == 0
    adopt = turns["新版手册改了年假没有，按新版回答"]
    assert adopt["status"] == "待确认"
    assert adopt["pending"] is True
    assert [(item["role"], item["tool"]) for item in adopt["handoffs"]] == [
        ("检索专员", "rag_retrieve"),
        ("对照专员", "compare_points"),
        ("核对专员", "check_citation"),
    ]
    assert all(item["role"] != "确认人" for item in adopt["handoffs"])
    empty = turns["这个范围内没有的规定是什么"]
    assert empty["not_found"] is True
    assert empty["answer"] == "知识库中未找到与问题相关的内容"
    assert all(item["role"] != "对照专员" for item in empty["handoffs"])
    assert all(item["role"] != "核对专员" for item in empty["handoffs"])
    passed = turns["现行手册里的年假怎么写"]
    assert passed["status"] == "已答复"
    assert passed.get("pending") is not True
    checkers = [item for item in passed["handoffs"] if item["role"] == "核对专员"]
    assert checkers[-1]["handed"] == "通过对齐"
    failed = turns["PHASE11KEEP 在哪一格"]
    assert failed["status"] == "核对未通过"
    assert failed["answer"] == "知识库片段对不上这句引用"
    assert failed.get("pending") is not True
    assert _frozen_k() == frozen


def _eval_totals():
    return {"召回": 1, "上下文章节": 1, "引用": 1, "拒答": 0, "角色顺序": 1, "确认门": 4}, []


def test_opened_judge_adds_a_line_and_keeps_the_counts(monkeypatch, capsys):
    """打开裁判后如果改了前面的数字、没有单独的裁判行，或因此失败退出，这个用例会失败。"""
    from rag import eval as eval_mod

    monkeypatch.setattr(eval_mod, "run", lambda: _eval_totals())
    monkeypatch.setattr(eval_mod, "_call_judge", lambda *args, **kwargs: "清楚")
    monkeypatch.setattr(eval_mod, "_open_answer", lambda: {"年假说法好不好懂": "员工每年年假为五天。"})
    assert eval_mod.main(["--judge"]) == 0
    out = capsys.readouterr().out
    assert "召回 1" in out
    assert "拒答 0" in out
    assert "角色顺序 1" in out
    assert "确认门 4" in out
    assert "裁判 清楚" in out


def test_judge_failure_keeps_the_counts_and_exits_zero(monkeypatch, capsys):
    """裁判模型失败时如果命令失败，或前面的数字被改掉，这个用例会失败。"""
    from rag import eval as eval_mod

    def broken(*args, **kwargs):
        raise RuntimeError("模型不可用")

    monkeypatch.setattr(eval_mod, "run", lambda: _eval_totals())
    monkeypatch.setattr(eval_mod, "_call_judge", broken)
    monkeypatch.setattr(eval_mod, "_open_answer", lambda: {"年假说法好不好懂": "员工每年年假为五天。"})
    assert eval_mod.main(["--judge"]) == 0
    out = capsys.readouterr().out
    assert "裁判 没跑成" in out
    assert "召回 1" in out
    assert "角色顺序 1" in out
    assert "确认门 4" in out


def test_open_answer_comes_from_the_current_handbook():
    """开放说法如果没有用这次评测自己的当前版答复，或改了检索参数，这个用例会失败。"""
    from rag.eval import _open_answer

    frozen = _frozen_k()
    found = _open_answer()
    assert "五天" in found["年假说法好不好懂"]
    assert "三天" not in found["年假说法好不好懂"]
    assert _frozen_k() == frozen


def test_judge_reads_the_open_sample_and_does_not_rewrite_files(monkeypatch):
    """裁判如果改了样例、配置或新题文件，或看了不是开放说法的那一题，这个用例会失败。"""
    from rag import eval as eval_mod

    sample_path = ROOT / "samples" / "handbook-v2.txt"
    config_path = ROOT / "config.py"
    trajectory_path = ROOT / "eval" / "trajectory.json"
    before = {
        sample_path: sample_path.read_bytes(),
        config_path: config_path.read_bytes(),
        trajectory_path: trajectory_path.read_bytes(),
    }
    seen = {}

    def fake_judge(question, answer, sample_text):
        seen["question"] = question
        seen["answer"] = answer
        seen["sample"] = sample_text
        return "清楚"

    monkeypatch.setattr(eval_mod, "_call_judge", fake_judge)
    verdict = eval_mod._judge_verdict({"年假说法好不好懂": "员工每年年假为五天。"})
    assert verdict == "清楚"
    assert seen["question"] == "年假说法好不好懂"
    assert seen["answer"] == "员工每年年假为五天。"
    assert "五天" in seen["sample"]
    assert "三天" not in seen["sample"]
    for path, content in before.items():
        assert path.read_bytes() == content


def test_confirm_mismatch_counts_zero():
    """不该停住的题如果被算成待确认通过，或退回后已换成原文的题被算成核对失败，这个用例会失败。"""
    from rag.eval import _count_confirm

    stayed = {
        "status": "已答复",
        "pending": False,
        "not_found": False,
        "answer": "员工每年年假为五天。",
        "handoffs": [{"role": "核对专员", "tool": "check_citation", "handed": "通过对齐"}],
    }
    assert _count_confirm(
        [{"confirm": {"status": "待确认", "pending": True}}],
        [stayed],
    ) == 0
    assert _count_confirm(
        [{"confirm": {"status": "核对未通过", "answer": "知识库片段对不上这句引用"}}],
        [stayed],
    ) == 0


def _confirm_count(stdout: str) -> int:
    found = [
        int(line.split()[1])
        for line in stdout.splitlines()
        if line.startswith("确认门 ")
    ]
    assert len(found) == 1
    return found[0]


def _role_order_count(stdout: str) -> int:
    found = [
        int(line.split()[1])
        for line in stdout.splitlines()
        if line.startswith("角色顺序 ")
    ]
    assert len(found) == 1
    return found[0]


def test_eval_reads_trajectory_questions_and_stops_when_they_are_missing(tmp_path, monkeypatch):
    """新题没被命令读到，或三问被拿掉仍继续计分时，这个用例会失败。"""
    from rag import eval as eval_mod

    loaded = eval_mod._load_trajectory()
    assert [item["question"] for item in loaded["cases"]][:3] == [
        "年假有几天",
        "新版手册改了年假没有，按新版回答",
        "这个范围内没有的规定是什么",
    ]
    empty = tmp_path / "trajectory.json"
    empty.write_text('{"cases": []}', encoding="utf-8")
    monkeypatch.setattr(eval_mod, "TRAJECTORY", empty)
    with pytest.raises(RuntimeError, match="轨迹"):
        eval_mod.run()


def _counts(stdout: str) -> dict:
    counts = {}
    for line in stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in {"召回", "上下文章节", "引用", "拒答"}:
            counts[parts[0]] = int(parts[1])
    return counts
