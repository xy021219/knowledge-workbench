"""问答进程作为 MCP 宿主。检索和对照只经本机服务执行。"""

import json
from contextvars import ContextVar

_current_retriever: ContextVar = ContextVar("mcp_retriever", default=None)
_listed = None
UNAVAILABLE_NOTICE = "检索没有执行，工具不可用。"
FAILED_NOTICE = "检索没有完成，工具执行失败。"


class ToolUnavailable(ConnectionError):
    """本机 MCP 服务连不上。不改回进程内检索。"""

    def __init__(self, tool: str = "rag_retrieve"):
        super().__init__(UNAVAILABLE_NOTICE)
        self.tool = tool


class ToolFailed(RuntimeError):
    """服务在，但工具内部执行失败（例如 embedding 接口断了）。

    和 ToolUnavailable 分开：那个是「连不上」，这个是「连上了但执行出错」。
    两者都要让这次提问有一个明确的结局，不能把异常漏到流里让页面卡住。
    """

    def __init__(self, tool: str = "rag_retrieve", reason: str = ""):
        self.tool = tool
        self.reason = (reason or "").strip()
        super().__init__(self.reason or FAILED_NOTICE)


def bind_retriever(retriever) -> None:
    """这次问答的检索器。测试桩用它执行，正式客户端只用它带回复盘。"""
    _current_retriever.set(retriever)


def clear_tool_cache() -> None:
    global _listed
    _listed = None


def scope_header(scope) -> str:
    from urllib.parse import quote

    if not scope:
        return "library"
    return f"{scope[0]}:{quote(scope[1], safe='')}"


def list_tools() -> list[dict]:
    """拉取服务公布的工具。成功之后沿用这一份，直到缓存被清掉。"""
    global _listed
    if _listed is None:
        try:
            _listed = _run(_fetch_tools)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            _raise_if_down(exc, "rag_retrieve")
    return _listed


def call_tool(name: str, arguments: dict, *, kb_id, user_id, scope) -> str:
    """执行服务上的工具。库、用户和范围走请求头，不放进参数。"""
    async def _call():
        return await _fetch_call(name, arguments, kb_id=kb_id, user_id=user_id, scope=scope)

    try:
        result = _run(_call)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        _raise_if_down(exc, name)
    text = _result_text(result)
    if getattr(result, "is_error", False):
        # 服务在、但工具内部执行失败。抛明确的 ToolFailed，让这一层和
        # 「服务连不上」区分开；上层据此给出一次可解释的结局，不让异常漏出去。
        raise ToolFailed(name, text)
    trace = _result_trace(result)
    if trace:
        retriever = _current_retriever.get()
        if retriever is not None:
            retriever.recorded_trace = trace
    return text


def fetch_compare(retriever, query: str):
    """对照或按新版经服务取回移交。没有可交的差异时返回 None。"""
    store = retriever.vector_store
    raw = call_tool(
        "compare_points",
        {"query": query},
        kb_id=store.kb_id,
        user_id=store.user_id,
        scope=getattr(store, "scope", None),
    )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(raw) from exc
    if not isinstance(data, dict) or not data.get("ready"):
        return None
    handoff = dict(data.get("handoff") or {})
    handoff["via"] = "mcp"
    return data.get("kind"), data.get("answer"), handoff


def local_call_tool(name: str, arguments: dict, *, kb_id, user_id, scope) -> str:
    """测试桩。用这次请求的检索器得到和服务相同的结果，不另开一条产品路径。"""
    retriever = _current_retriever.get()
    if retriever is None:
        raise RuntimeError("这次问答没有绑定检索器")
    if name == "rag_retrieve":
        payload = {"query": arguments["query"]}
        if "top_k" in arguments:
            payload["top_k"] = arguments["top_k"]
        return retriever.to_tool().invoke(payload)
    if name == "compare_points":
        engine = retriever.vector_store.engine
        return compare_payload(engine, kb_id, arguments["query"], scope)
    raise RuntimeError(f"宿主没有这个工具：{name}")


def compare_payload(engine, kb_id, query: str, scope) -> str:
    """对照工具的正文。按新版优先，对不上再看是不是明确对照。"""
    from rag.compare import compare_specialist, version_differences

    if "按新版回答" in (query or ""):
        handoff = version_differences(engine, kb_id, query, scope)
        if handoff:
            return json.dumps(
                {"ready": True, "kind": "adopt", "answer": None, "handoff": handoff},
                ensure_ascii=False,
            )
    compared = compare_specialist(engine, kb_id, query, scope)
    if not compared:
        return json.dumps({"ready": False}, ensure_ascii=False)
    answer, handoff = compared
    return json.dumps(
        {"ready": True, "kind": "compare", "answer": answer, "handoff": handoff},
        ensure_ascii=False,
    )


def _raise_if_down(exc: BaseException, tool: str):
    import httpx2
    from mcp.shared.exceptions import MCPError

    if isinstance(exc, ToolUnavailable):
        raise exc
    down = (ConnectionError, TimeoutError, OSError, httpx2.TransportError, MCPError)
    if any(isinstance(item, down) for item in _leaves(exc)):
        raise ToolUnavailable(tool) from exc
    raise exc


def _leaves(exc: BaseException):
    if isinstance(exc, BaseExceptionGroup):
        for item in exc.exceptions:
            yield from _leaves(item)
        return
    yield exc


def _run(async_fn, *args):
    import anyio

    return anyio.run(async_fn, *args)


def _endpoint() -> str:
    from config import config

    return f"http://127.0.0.1:{config.mcp.port}/mcp"


async def _with_session(headers: dict, action):
    import httpx2
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    http_client = httpx2.AsyncClient(headers=headers, timeout=30)
    try:
        async with streamable_http_client(_endpoint(), http_client=http_client) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await action(session)
    finally:
        await http_client.aclose()


async def _fetch_tools() -> list[dict]:
    async def action(session):
        listed = await session.list_tools()
        return [
            {"name": item.name, "description": item.description or ""}
            for item in listed.tools
        ]

    return await _with_session({}, action)


async def _fetch_call(name: str, arguments: dict, *, kb_id, user_id, scope):
    headers = {
        "x-kb-id": str(kb_id),
        "x-user-id": str(user_id),
        "x-scope": scope_header(scope),
    }

    async def action(session):
        return await session.call_tool(name, arguments)

    return await _with_session(headers, action)


def _result_text(result) -> str:
    chunks = []
    for block in getattr(result, "content", None) or []:
        text_value = getattr(block, "text", None)
        if text_value:
            chunks.append(text_value)
    return "\n".join(chunks)


def _result_trace(result):
    meta = getattr(result, "meta", None) or {}
    if hasattr(meta, "model_dump"):
        meta = meta.model_dump()
    if not isinstance(meta, dict):
        return None
    trace = meta.get("trace")
    return trace if isinstance(trace, dict) else None
