"""阶段 14：按步骤重放。

输入是这一步当时交出来的内容和参数，用同一个工具再跑一次。
重放不改原来的答复和状态，不写会话消息，也不新插 `query_trace`。
版本已经失效时直接说明失效，不把旧切片召回进新回答。
"""

import json

REPLAYABLE_ROLES = {"检索专员", "对照专员"}
STALE_REPLAY = "这一步引用的版本已失效，没有重放。"
NO_CONTENT = "这一步没有可重放的内容。"


def replayable(handoff: dict) -> bool:
    """只有真正执行过的检索和对照能重放。协调者只是选了一个方向，核对没有自己的工具。"""
    if not isinstance(handoff, dict):
        return False
    return handoff.get("role") in REPLAYABLE_ROLES and handoff.get("executed") is True


def replay_handoff(engine, kb_id, user_id, scope, handoff: dict, *, retriever=None) -> dict:
    """重跑一步。参数和内容都取自这一步，不重新解释问句。

    retriever 由调用方给：产品路径按这次请求建一个，测试沿用当时那个桩。
    """
    from rag.compare import still_current
    from rag.mcp_host import bind_retriever, call_tool

    if not replayable(handoff):
        return _out(handoff, error=NO_CONTENT)

    role = handoff.get("role")
    tool = handoff.get("tool") or ""
    arguments = dict(handoff.get("arguments") or {})
    if role == "检索专员" and "filename" in arguments:
        # 按段检索时这一步只查这一份文件，重放也收成同一份。
        scope = ("document", arguments["filename"])

    original = _sources(handoff.get("handed"))
    stale = still_current(engine, kb_id, original)
    if stale:
        return _out(handoff, stale=stale)

    built = retriever or _retriever(engine, kb_id, user_id, scope)
    saved = getattr(getattr(built, "vector_store", None), "scope", None)
    lexical = getattr(built, "bm25_store", None)
    saved_lexical = getattr(lexical, "scope", None)
    try:
        if getattr(built, "vector_store", None) is not None:
            built.vector_store.scope = scope
        if lexical is not None:
            lexical.scope = scope
        # 宿主桩按当前绑定的检索器执行，和一次普通提问走同一条路。
        bind_retriever(built)
        raw = call_tool(tool, arguments, kb_id=kb_id, user_id=user_id, scope=scope)
    except Exception as exc:
        return _out(handoff, error=str(exc) or "重放失败。")
    finally:
        if getattr(built, "vector_store", None) is not None:
            built.vector_store.scope = saved
        if lexical is not None:
            lexical.scope = saved_lexical

    replayed = _sources(raw)
    return _out(handoff, replayed=replayed)

def _retriever(engine, kb_id, user_id, scope):
    """按这次请求的库、用户和范围建一个检索器，工具和流水线与产品一致。"""
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore
    from rag.pipeline import Pipeline
    from rag.retriever import Retriever

    store = PgVectorStore(kb_id, user_id, engine, None)
    lexical = PgLexicalStore(kb_id, engine)
    store.scope = scope
    lexical.scope = scope
    retriever = Retriever(None, store, bm25_store=lexical)
    retriever._pipeline = Pipeline(store, bm25_store=lexical)
    return retriever


def _out(handoff: dict, *, replayed=None, stale=None, error: str = "") -> dict:
    original = _sources(handoff.get("handed")) if isinstance(handoff, dict) else []
    same = None
    if replayed is not None:
        same = sorted(replayed) == sorted(original)
    return {
        "role": (handoff or {}).get("role") or "",
        "tool": (handoff or {}).get("tool") or "",
        "via": (handoff or {}).get("via") or "",
        "original": original,
        "replayed": list(replayed or []),
        "same": same,
        "stale": list(stale or []),
        "error": error,
    }


def _sources(handed) -> list[str]:
    """把这一步交出来的内容摊成一行一条来源。

    检索交的是列表，对照交的是 dict，也可能是一段原始 JSON。用现有的来源格式化，
    和复盘里显示的写法保持一致。
    """
    from rag.tools import sources_from_tool_output

    if isinstance(handed, list):
        return [str(item) for item in handed if isinstance(item, str) and item.strip()]
    if isinstance(handed, dict):
        sources = handed.get("sources")
        if isinstance(sources, list):
            return [str(item) for item in sources if isinstance(item, str) and item.strip()]
        return []
    text = str(handed or "").strip()
    if not text:
        return []
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return [text]
    if isinstance(data, list):
        try:
            found = sources_from_tool_output(text)
        except Exception:
            return []
        return [str(item) for item in (found or []) if str(item).strip()]
    return _sources(data)
