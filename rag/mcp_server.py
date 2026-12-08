"""本机 MCP 服务。只公布检索和对照，范围由宿主在请求头里传入。"""

import threading
import time
from contextvars import ContextVar
from uuid import UUID

import anyio
import uvicorn
from mcp.server.mcpserver import Context, MCPServer
from sqlalchemy import select
from sqlalchemy.orm import Session

from db.models import Document, DocumentTag, DocumentVersion, KbMember
from mcp_types import CallToolResult, TextContent

MCP_HOST = "127.0.0.1"
MISSING_CONTEXT = "缺少库、用户或范围，没有检索。"
DOCUMENT_URI = "kb://documents"
_request_headers: ContextVar = ContextVar("mcp_request_headers", default=None)
RAG_DESCRIPTION = (
    "从当前知识库检索文档。该用于要查已入库文档；不该用于采购、询价、订单，"
    "也不该用于已经由规则命中的对照和按新版。参数只有 query 和可选的 top_k，不接受库名。"
    "返回按相关度排序的文本块。没有命中时返回 not_found，不要编造。"
)
COMPARE_DESCRIPTION = (
    "明确要求对照时，列出已入库正文的差异。不该用于普通提问，不该改写天数，不该选边，不接受库名。"
)


class McpHandle:
    def __init__(self, server, thread):
        self._server = server
        self._thread = thread
        self.bound_host = ""

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=8)


def serve_mcp(engine, embedding_model, reranker, *, port: int, host: str = MCP_HOST) -> McpHandle:
    """在后台线程启动服务。host 只能是 127.0.0.1。"""
    if host != MCP_HOST:
        raise RuntimeError("MCP 服务只监听 127.0.0.1")
    app = _app(engine, embedding_model, reranker)
    holder: dict = {}

    async def _serve():
        config = uvicorn.Config(app, host=host, port=port, log_level="error")
        server = uvicorn.Server(config)
        holder["server"] = server
        await server.serve()

    thread = threading.Thread(target=lambda: anyio.run(_serve), daemon=True)
    thread.start()
    deadline = time.time() + 10
    while time.time() < deadline:
        server = holder.get("server")
        sockets = []
        for item in getattr(server, "servers", []) or []:
            sockets.extend(getattr(item, "sockets", []) or [])
        if sockets:
            handle = McpHandle(server, thread)
            handle.bound_host = sockets[0].getsockname()[0]
            return handle
        time.sleep(0.05)
    raise RuntimeError("MCP 服务没有在 127.0.0.1 上起来")


def _app(engine, embedding_model, reranker):
    server = MCPServer("知识库工具")

    def context_of(ctx: Context):
        headers = {str(key).lower(): value for key, value in (ctx.headers or {}).items()}
        kb_raw = headers.get("x-kb-id")
        user_raw = headers.get("x-user-id")
        scope_raw = headers.get("x-scope")
        if not kb_raw or not user_raw or not scope_raw:
            return None
        try:
            kb_id = UUID(str(kb_raw))
            user_id = UUID(str(user_raw))
        except ValueError:
            return None
        scope = _scope(scope_raw)
        if scope is False:
            return None
        if not _member(engine, kb_id, user_id):
            return None
        return kb_id, user_id, scope

    @server.tool(name="rag_retrieve", description=RAG_DESCRIPTION, structured_output=False)
    def rag_retrieve(query: str, top_k: int | None = None, ctx: Context = None) -> str:
        parsed = context_of(ctx)
        if parsed is None:
            return MISSING_CONTEXT
        kb_id, user_id, scope = parsed
        raw, trace = _retrieve(engine, embedding_model, reranker, kb_id, user_id, scope, query, top_k)
        return CallToolResult(
            content=[TextContent(type="text", text=raw)],
            meta={"trace": trace} if trace else None,
        )

    @server.tool(name="compare_points", description=COMPARE_DESCRIPTION, structured_output=False)
    def compare_points(query: str, ctx: Context = None) -> str:
        parsed = context_of(ctx)
        if parsed is None:
            return MISSING_CONTEXT
        kb_id, user_id, scope = parsed
        from rag.mcp_host import compare_payload

        return compare_payload(engine, kb_id, query, scope)

    @server.resource(
        DOCUMENT_URI,
        name="文档名",
        description="只列出当前库已经入库的文档名。不含切片正文、章节和年假天数。",
        mime_type="text/plain",
    )
    async def document_names() -> str:
        return _document_names(engine, _request_headers.get() or {})

    return _carry_headers(server.streamable_http_app(stateless_http=True, host=MCP_HOST))


def _carry_headers(app):
    async def wrapped(scope, receive, send):
        if scope.get("type") != "http":
            await app(scope, receive, send)
            return
        headers = {}
        for key, value in scope.get("headers") or []:
            headers[key.decode("latin1").lower()] = value.decode("latin1")
        token = _request_headers.set(headers)
        try:
            await app(scope, receive, send)
        finally:
            _request_headers.reset(token)

    return wrapped


def _document_names(engine, headers: dict) -> str:
    parsed = _from_headers(engine, headers)
    if parsed is None:
        return ""
    kb_id, _user_id, scope = parsed
    with Session(engine) as session:
        rows = session.scalars(
            select(Document).where(Document.kb_id == kb_id, Document.deleted_at.is_(None))
        ).all()
        if scope and scope[0] == "document":
            rows = [row for row in rows if row.filename == scope[1]]
        elif scope and scope[0] == "tag":
            tagged = set(session.scalars(
                select(DocumentTag.document_id).where(
                    DocumentTag.kb_id == kb_id,
                    DocumentTag.name == scope[1],
                )
            ).all())
            rows = [row for row in rows if row.id in tagged]
        if not rows:
            return ""
        ready = set(session.scalars(
            select(DocumentVersion.document_id).where(
                DocumentVersion.document_id.in_([row.id for row in rows]),
                DocumentVersion.status == "ready",
            )
        ).all())
    return "\n".join(sorted(row.filename for row in rows if row.id in ready))


def _from_headers(engine, headers: dict):
    kb_raw = headers.get("x-kb-id")
    user_raw = headers.get("x-user-id")
    scope_raw = headers.get("x-scope")
    if not kb_raw or not user_raw or not scope_raw:
        return None
    try:
        kb_id = UUID(str(kb_raw))
        user_id = UUID(str(user_raw))
    except ValueError:
        return None
    scope = _scope(scope_raw)
    if scope is False or not _member(engine, kb_id, user_id):
        return None
    return kb_id, user_id, scope


def _scope(raw: str):
    from urllib.parse import unquote

    if raw == "library":
        return None
    if raw.startswith("document:") and raw.removeprefix("document:"):
        return ("document", unquote(raw.removeprefix("document:")))
    if raw.startswith("tag:") and raw.removeprefix("tag:"):
        return ("tag", unquote(raw.removeprefix("tag:")))
    return False


def _member(engine, kb_id: UUID, user_id: UUID) -> bool:
    with Session(engine) as session:
        found = session.scalar(
            select(KbMember.id).where(KbMember.kb_id == kb_id, KbMember.user_id == user_id)
        )
    return found is not None


def _retrieve(engine, embedding_model, reranker, kb_id, user_id, scope, query: str, top_k):
    from rag.pg_vector_store import PgLexicalStore, PgVectorStore
    from rag.pipeline import Pipeline
    from rag.retriever import Retriever

    store = PgVectorStore(kb_id, user_id, engine, embedding_model)
    lexical = PgLexicalStore(kb_id, engine)
    store.scope = scope
    lexical.scope = scope
    retriever = Retriever(embedding_model, store, bm25_store=lexical)
    retriever._pipeline = Pipeline(store, reranker=reranker, bm25_store=lexical)
    payload = {"query": query}
    if isinstance(top_k, int):
        payload["top_k"] = top_k
    raw = retriever.to_tool().invoke(payload)
    trace = None
    pipeline = getattr(retriever, "_pipeline", None)
    if pipeline is not None:
        trace = getattr(pipeline, "last_trace", None)
    return raw, trace


def main() -> None:
    from sqlalchemy import create_engine

    from config import config
    from rag.embedding import EmbeddingModel

    handle = serve_mcp(
        create_engine(config.database_url),
        EmbeddingModel(),
        None,
        port=config.mcp.port,
    )
    handle._thread.join()


if __name__ == "__main__":
    main()
