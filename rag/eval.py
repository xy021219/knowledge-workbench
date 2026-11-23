"""评测基线。

在测试库上用假向量跑评测集，打印召回、上下文章节、引用、拒答四项计数。
某一项为 0 也正常结束。不调用嵌入接口和回答模型。
"""

import json
import os
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from config import config
from db.models import AppUser, KnowledgeBase
from db.urls import assert_distinct_databases, database_name
from rag.bm25_store import _tokenize
from rag.pg_vector_store import PgLexicalStore, PgVectorStore
from rag.pipeline import Pipeline
from rag.retriever import Retriever
from rag.text_splitter import Chunk
from rag.tools import cite


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "eval" / "baseline.json"
CORPUS_NAME = "评测语料"


class ScriptedEmbedder:
    """和自动测试一样，按槽位生成向量，不访问嵌入接口。"""

    def embed_query(self, text: str) -> list[float]:
        del text
        return _vector(4)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class OverlapReranker:
    """按问题里的编码打分，避免评测去调用精排模型。"""

    def rerank(self, query, candidates):
        codes = [token for token in _tokenize(query) if len(token) >= 3 and token.isascii()]
        for item in candidates:
            have = set(_tokenize(item.content))
            if codes:
                item.score = 1.0 if any(code in have for code in codes) else 0.0
            else:
                item.score = 1.0 if set(_tokenize(query)) & have else 0.0
        return sorted(candidates, key=lambda item: item.score, reverse=True)


def _vector(slot: int) -> list[float]:
    dim = config.embedding.dimensions
    values = [0.0] * dim
    values[slot % dim] = 1.0
    values[(slot * 17) % dim] = 0.25
    norm = sum(value * value for value in values) ** 0.5
    return [value / norm for value in values]


def _load_baseline() -> dict:
    payload = json.loads(BASELINE.read_text(encoding="utf-8"))
    if not payload.get("cases"):
        raise RuntimeError("评测集至少要有一条")
    return payload


def _prepare_database():
    assert_distinct_databases(config.database_url, config.test_database_url)
    if database_name(config.test_database_url) != "rag_test":
        raise RuntimeError("评测必须落在 rag_test")
    os.environ["MIGRATION_DATABASE_URL"] = config.test_database_url
    try:
        command.upgrade(Config(str(ROOT / "alembic.ini")), "head")
    finally:
        os.environ.pop("MIGRATION_DATABASE_URL", None)
    return create_engine(config.test_database_url, poolclass=NullPool)


def _seed(engine) -> tuple:
    with Session(engine) as session:
        user = AppUser(name="eval-baseline")
        session.add(user)
        session.flush()
        corpus = KnowledgeBase(name=CORPUS_NAME, owner_id=user.id)
        session.add(corpus)
        session.flush()
        from rag.authz import ROLE_ADMIN, add_member, ensure_library_roles
        ensure_library_roles(session, corpus.id)
        add_member(session, corpus.id, user.id, ROLE_ADMIN)
        session.commit()
        return user.id, corpus.id


def _write_corpus(engine, user_id, kb_id, documents: list[dict]) -> None:
    embedder = ScriptedEmbedder()
    store = PgVectorStore(kb_id, user_id, engine, embedding_model=embedder)
    chunks = [
        Chunk(
            item["content"],
            {
                "source": item["source"],
                "chapter": item.get("chapter") or "",
                "section": item.get("section") or "",
            },
        )
        for item in documents
    ]
    store.write_chunks(chunks, [embedder.embed_query(chunk.content) for chunk in chunks])


def _ask(engine, user_id, kb_id, question: str):
    embedder = ScriptedEmbedder()
    store = PgVectorStore(kb_id, user_id, engine, embedding_model=embedder)
    lexical = PgLexicalStore(kb_id, engine)
    retriever = Retriever(embedder, store, bm25_store=lexical)
    retriever._pipeline = Pipeline(store, reranker=OverlapReranker(), bm25_store=lexical)
    raw = retriever.to_tool().invoke({"query": question})
    return json.loads(raw), retriever.trace_steps() or {}


def _score(case: dict, tool_data, steps: dict) -> dict:
    if case["not_found"]:
        refused = isinstance(tool_data, dict) and bool(tool_data.get("not_found"))
        return {"召回": 0, "上下文章节": 0, "引用": 0, "拒答": int(refused)}
    recalled = []
    for lane in ("vector", "lexical"):
        recalled.extend(steps.get("recall", {}).get(lane) or [])
    recall_ok = any(item.get("source") == case["document"] for item in recalled)
    context_ok = any(
        item.get("chapter") == case["chapter"]
        for item in (steps.get("context") or [])
    )
    labels = []
    if isinstance(tool_data, list):
        for item in tool_data:
            meta = dict(item.get("metadata") or {})
            if not meta.get("source"):
                meta["source"] = item.get("source") or ""
            labels.append(cite(meta))
    cite_ok = any(
        case["document"] in label and case["chapter"] in label
        for label in labels
    )
    return {
        "召回": int(recall_ok),
        "上下文章节": int(context_ok),
        "引用": int(cite_ok),
        "拒答": 0,
    }


def _wipe(engine, user_id) -> None:
    with engine.begin() as conn:
        kb_ids = conn.execute(
            text("SELECT id FROM knowledge_base WHERE owner_id = :u"),
            {"u": user_id},
        ).scalars().all()
        for kb in kb_ids:
            params = {"kb": kb}
            conn.execute(text(
                "DELETE FROM chunk_term WHERE chunk_id IN (SELECT id FROM chunk WHERE kb_id = :kb)"
            ), params)
            conn.execute(text("DELETE FROM chunk WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM ingestion_job WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM query_trace WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM audit_log WHERE kb_id = :kb"), params)
            conn.execute(text(
                "DELETE FROM answer_mark WHERE session_id IN (SELECT id FROM chat_session WHERE kb_id = :kb)"
            ), params)
            conn.execute(text(
                "DELETE FROM chat_message WHERE session_id IN (SELECT id FROM chat_session WHERE kb_id = :kb)"
            ), params)
            conn.execute(text(
                "DELETE FROM chat_summary WHERE session_id IN (SELECT id FROM chat_session WHERE kb_id = :kb)"
            ), params)
            conn.execute(text("DELETE FROM chat_session WHERE kb_id = :kb"), params)
            conn.execute(text(
                "DELETE FROM document_version WHERE document_id IN (SELECT id FROM document WHERE kb_id = :kb)"
            ), params)
            conn.execute(text("DELETE FROM version_comparison WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM document_tag WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM document WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM kb_member WHERE kb_id = :kb"), params)
            conn.execute(text(
                "DELETE FROM kb_role_permission WHERE role_id IN (SELECT id FROM kb_role WHERE kb_id = :kb)"
            ), params)
            conn.execute(text("DELETE FROM kb_role WHERE kb_id = :kb"), params)
            conn.execute(text("DELETE FROM knowledge_base WHERE id = :kb"), params)
        conn.execute(text("DELETE FROM kb_member WHERE user_id = :u"), {"u": user_id})
        conn.execute(text("DELETE FROM user_permission WHERE user_id = :u"), {"u": user_id})
        conn.execute(text("DELETE FROM access_token WHERE user_id = :u"), {"u": user_id})
        conn.execute(text("DELETE FROM app_user WHERE id = :u"), {"u": user_id})


def _feedback(engine) -> list[dict]:
    """只读评测语料上的标记。别的库、开发库都不在这里。"""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT answer_mark.question, answer_mark.label, answer_mark.sources "
                "FROM answer_mark "
                "JOIN knowledge_base ON knowledge_base.id = answer_mark.kb_id "
                "WHERE knowledge_base.name = :name "
                "ORDER BY answer_mark.created_at, answer_mark.id"
            ),
            {"name": CORPUS_NAME},
        ).mappings().all()
    return [dict(row) for row in rows]


def run() -> tuple[dict, list[dict]]:
    baseline = _load_baseline()
    engine = _prepare_database()
    totals = {"召回": 0, "上下文章节": 0, "引用": 0, "拒答": 0}
    marks: list[dict] = []
    user_id = None
    try:
        user_id, corpus_id = _seed(engine)
        _write_corpus(engine, user_id, corpus_id, baseline["documents"])
        for case in baseline["cases"]:
            tool_data, steps = _ask(engine, user_id, corpus_id, case["question"])
            scored = _score(case, tool_data, steps)
            for key, value in scored.items():
                totals[key] += value
        marks = _feedback(engine)
    finally:
        if user_id is not None:
            _wipe(engine, user_id)
        engine.dispose()
    return totals, marks


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    totals, marks = run()
    print(f"召回 {totals['召回']}")
    print(f"上下文章节 {totals['上下文章节']}")
    print(f"引用 {totals['引用']}")
    print(f"拒答 {totals['拒答']}")
    for item in marks:
        question = item["question"].replace("\t", " ").replace("\r", " ").replace("\n", " ")
        sources = item["sources"].replace("\t", " ").replace("\r", " ").replace("\n", " ")
        print(f"标记\t{question}\t{item['label']}\t{sources}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
