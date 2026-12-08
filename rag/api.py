"""知识库、会话和流式问答的 HTTP 接口。

采购模拟工具不在这里注册。检索范围是会话所属的知识库。
"""

import asyncio
import json
from datetime import datetime, timezone

import anyio
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi_users.exceptions import InvalidPasswordException, InvalidResetPasswordToken
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from db.models import (
    AnswerMark,
    AppUser,
    AuditLog,
    Chunk,
    Document,
    DocumentTag,
    DocumentVersion,
    IngestionJob,
    KbMember,
    KbRole,
    KbRolePermission,
    KnowledgeBase,
    QueryTrace,
    UserPermission,
    VersionComparison,
)
from rag.authz import (
    ACCOUNT_CREATE,
    CHAT_ASK,
    CHAT_CONFIRM,
    CHAT_MARK,
    COMPARE_SAVE,
    COMPARE_VIEW,
    DOC_DELETE,
    DOC_RETRY,
    DOC_TAG,
    DOC_UPLOAD,
    DOC_VIEW,
    GLOBAL_DOMAIN,
    KB_CREATE,
    KB_DELETE,
    PAGE_CHAT,
    PAGE_COMPARE,
    PAGE_DOCUMENTS,
    PAGE_REVIEW,
    REVIEW_VIEW,
    ROLE_ADMIN,
    ROLE_MANAGE,
    add_member,
    allows,
    catalog,
    ensure_library_roles,
    global_codes,
    library_has_manager,
    managers_remain,
    replace_global,
    role_codes,
    set_role_codes,
)
from rag.accounts import (
    COOKIE_NAME,
    authenticate,
    close_login,
    ensure_password,
    find_account,
    finish_reset,
    open_login,
    start_reset,
    user_from_cookie,
)
from rag.compare import compare_points
from rag.document_loader import DocumentLoader
from rag.ingest import delete_document, list_jobs, retry_failed, retry_job, submit_upload
from rag.mcp_host import ToolFailed
from rag.passwords import hash_password
from rag.pg_memory import PgMemoryStore
from rag.pg_vector_store import PgLexicalStore, PgVectorStore
from rag.pipeline import Pipeline
from rag.retriever import Retriever

CONTEXT_KEEP = 5


class KnowledgeBaseCreate(BaseModel):
    name: str


class SessionCreate(BaseModel):
    name: str = "新对话"


class SessionPatch(BaseModel):
    name: str | None = None
    pinned: bool | None = None


class TagCreate(BaseModel):
    name: str


class CompareBody(BaseModel):
    left_filename: str
    left_version: int
    right_filename: str
    right_version: int


class MarkBody(BaseModel):
    label: str


MARK_LABELS = {"引用对", "引用错", "不该答"}
SOURCE_MARKER = "\n\n参考来源："
STALE_NOTICE = "版本已变，请重新提问。"


TAG_NAME_LIMIT = 32


class AskBody(BaseModel):
    query: str
    document: str | None = None
    tag: str | None = None


class MemberBody(BaseModel):
    name: str
    role: str


class RoleBody(BaseModel):
    name: str


class RolePermissionsBody(BaseModel):
    permissions: list[str]


class AccountBody(BaseModel):
    name: str
    password: str


class GlobalPermissionsBody(BaseModel):
    name: str
    permissions: list[str]


def _tool_failed_result(retriever, exc, ruled: bool) -> dict:
    """工具内部执行失败时这次提问的返回值。

    状态写「工具执行失败」，前端据此给一块说明，不再停在「正在检索」。
    不写助手消息，也不当成未找到。
    """
    from rag.agent import mark_tool_failed

    mark_tool_failed(
        retriever,
        tool=getattr(exc, "tool", "") or "rag_retrieve",
        by="规则" if ruled else "模型",
        reason=getattr(exc, "reason", "") or "",
    )
    return {
        "answer": "",
        "sources": [],
        "not_found": False,
        "unavailable": True,
        "notice": "检索没有完成，工具执行失败。",
    }


def agent_answerer(retriever, query, history):
    """产品路径：编排在图里跑。规则先命中就直接检索，其余提问先由协调者选择。

    检查点写进 PostgreSQL，thread 用 query_trace 那一行的 id。开不了检查点时退回内存版，
    检索和答复不受影响。
    """
    from rag.agent import mark_tool_failed, mark_tool_unavailable
    from rag.checkpoint import saver_for
    from rag.orchestrator import run_answer

    ruled = ("按新版回答" in (query or "")) or ("对照" in (query or ""))
    store = getattr(retriever, "vector_store", None)
    engine = getattr(store, "engine", None)
    trace_id = getattr(retriever, "trace_id", None)
    if engine is None or trace_id is None:
        generated = run_answer(retriever, query, history)
        try:
            while True:
                yield next(generated)
        except StopIteration as stop:
            return stop.value
        except ConnectionError as exc:
            mark_tool_unavailable(
                retriever,
                tool=getattr(exc, "tool", "") or "rag_retrieve",
                by="规则" if ruled else "模型",
            )
            return {"answer": "", "sources": [], "not_found": False, "unavailable": True}
        except ToolFailed as exc:
            return _tool_failed_result(retriever, exc, ruled)
    with saver_for(engine) as saver:
        generated = run_answer(
            retriever, query, history, checkpointer=saver, thread_id=trace_id,
        )
        try:
            while True:
                yield next(generated)
        except StopIteration as stop:
            return stop.value
        except ConnectionError as exc:
            mark_tool_unavailable(
                retriever,
                tool=getattr(exc, "tool", "") or "rag_retrieve",
                by="规则" if ruled else "模型",
            )
            return {"answer": "", "sources": [], "not_found": False, "unavailable": True}
        except ToolFailed as exc:
            return _tool_failed_result(retriever, exc, ruled)


def create_app(engine, user_id, embedding_model, answerer=None, reranker=None, objects=None) -> FastAPI:
    # user_id 仍由启动代码传入。当前请求认登录会话，不认这个参数，也不认请求头。
    del user_id
    app = FastAPI(title="知识库问答")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:5174",
            "http://localhost:5174",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=True,
    )
    answer = answerer or agent_answerer

    @app.get("/")
    def root():
        return {
            "service": "知识库问答",
            "docs": "/docs",
            "ui": "http://127.0.0.1:5173",
        }

    def acting_user_id(request: Request) -> UUID:
        user = user_from_cookie(engine, request.cookies.get(COOKIE_NAME))
        if user is None:
            raise HTTPException(status_code=401, detail="未登录")
        return user.id

    class LoginBody(BaseModel):
        name: str
        password: str

    class ForgotBody(BaseModel):
        name: str

    class ResetBody(BaseModel):
        token: str
        password: str

    def _account_name(name: str) -> str:
        cleaned = name.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="请填写账号")
        if len(cleaned) > 200:
            raise HTTPException(status_code=400, detail="账号不能超过 200 字")
        return cleaned

    @app.post("/api/login")
    def login(body: LoginBody):
        user = authenticate(engine, body.name.strip(), body.password)
        if user is None:
            raise HTTPException(status_code=401, detail="账号或密码错误")
        return open_login(engine, user)

    @app.post("/api/logout")
    def logout(request: Request):
        return close_login(engine, request.cookies.get(COOKIE_NAME))

    @app.post("/api/register")
    def register(body: LoginBody):
        name = _account_name(body.name)
        try:
            ensure_password(engine, body.password, body)
        except InvalidPasswordException as exc:
            raise HTTPException(status_code=400, detail=exc.reason) from exc
        with Session(engine) as session:
            user = session.scalar(select(AppUser).where(AppUser.name == name))
            if user is not None and user.password_hash:
                raise HTTPException(status_code=400, detail="账号已存在")
            try:
                if user is None:
                    user = AppUser(name=name, password_hash=hash_password(body.password))
                    session.add(user)
                else:
                    user.password_hash = hash_password(body.password)
                session.commit()
                session.refresh(user)
                session.expunge(user)
            except IntegrityError as exc:
                raise HTTPException(status_code=400, detail="账号已存在") from exc
        return open_login(engine, user)

    @app.post("/api/forgot-password")
    def forgot_password(body: ForgotBody):
        name = _account_name(body.name)
        user = find_account(engine, name)
        if user is None:
            raise HTTPException(status_code=404, detail="账号不存在")
        if not user.password_hash:
            raise HTTPException(status_code=400, detail="这个账号还没有密码，请先注册")
        token = start_reset(engine, user)
        return {"reset_token": token}

    @app.post("/api/reset-password")
    def reset_password(body: ResetBody):
        try:
            ensure_password(engine, body.password, body)
            user = finish_reset(engine, body.token, body.password)
        except InvalidPasswordException as exc:
            raise HTTPException(status_code=400, detail=exc.reason) from exc
        except InvalidResetPasswordToken as exc:
            raise HTTPException(status_code=400, detail="重置链接无效或已过期") from exc
        return open_login(engine, user)

    def require_member(kb_id: UUID, user_id: UUID) -> None:
        with Session(engine) as session:
            member = session.scalar(
                select(KbMember.id).where(
                    KbMember.kb_id == kb_id,
                    KbMember.user_id == user_id,
                )
            )
        if member is None:
            raise HTTPException(status_code=404, detail="知识库不存在")

    def require_any(kb_id: UUID, user_id: UUID, *codes: str) -> None:
        require_member(kb_id, user_id)
        with Session(engine) as session:
            allowed = any(allows(session, user_id, str(kb_id), code) for code in codes)
        if not allowed:
            raise HTTPException(status_code=403, detail="没有这项权限")

    def require_global(user_id: UUID, code: str) -> None:
        with Session(engine) as session:
            allowed = allows(session, user_id, GLOBAL_DOMAIN, code)
        if not allowed:
            raise HTTPException(status_code=403, detail="没有这项权限")

    def memory_for(kb_id: UUID, user_id: UUID) -> PgMemoryStore:
        return PgMemoryStore(kb_id, user_id, engine)

    def open_session(kb_id: UUID, session_id: UUID, user_id: UUID) -> PgMemoryStore:
        require_member(kb_id, user_id)
        store = memory_for(kb_id, user_id)
        if store.get_session(str(session_id)) is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        return store

    def require_session(kb_id: UUID, session_id: UUID, user_id: UUID) -> PgMemoryStore:
        require_any(kb_id, user_id, PAGE_CHAT, CHAT_ASK)
        return open_session(kb_id, session_id, user_id)

    def build_retriever(kb_id: UUID, user_id: UUID, scope=None) -> Retriever:
        store = PgVectorStore(kb_id, user_id, engine, embedding_model)
        lexical = PgLexicalStore(kb_id, engine)
        store.scope = scope
        lexical.scope = scope
        retriever = Retriever(embedding_model, store, bm25_store=lexical)
        if reranker is not None:
            retriever._pipeline = Pipeline(store, reranker=reranker, bm25_store=lexical)
        return retriever

    @app.get("/api/me")
    def me(request: Request):
        user_id = acting_user_id(request)
        with Session(engine) as session:
            user = session.get(AppUser, user_id)
            permissions = global_codes(session, user_id)
        return {"id": str(user.id), "name": user.name, "permissions": permissions}

    @app.get("/api/permissions")
    def permission_catalog(request: Request):
        acting_user_id(request)
        return catalog()

    @app.get("/api/users")
    def list_users(request: Request):
        require_global(acting_user_id(request), ACCOUNT_CREATE)
        with Session(engine) as session:
            rows = session.scalars(select(AppUser).order_by(AppUser.created_at, AppUser.id)).all()
            codes = session.execute(
                select(UserPermission.user_id, UserPermission.code)
            ).all()
        grouped: dict = {}
        for user_id, code in codes:
            grouped.setdefault(user_id, []).append(code)
        return [
            {"id": str(row.id), "name": row.name, "permissions": sorted(grouped.get(row.id, []))}
            for row in rows
        ]

    @app.get("/api/knowledge-bases")
    def list_knowledge_bases(request: Request):
        user_id = acting_user_id(request)
        with Session(engine) as session:
            rows = session.execute(
                select(KnowledgeBase, KbRole.name, KbRolePermission.code)
                .join(KbMember, KbMember.kb_id == KnowledgeBase.id)
                .join(KbRole, KbRole.id == KbMember.role_id)
                .outerjoin(KbRolePermission, KbRolePermission.role_id == KbRole.id)
                .where(KbMember.user_id == user_id)
                .order_by(KnowledgeBase.created_at, KnowledgeBase.id, KbRolePermission.code)
            ).all()
        grouped: dict[str, dict] = {}
        for row, role_name, code in rows:
            item = grouped.setdefault(str(row.id), {
                "id": str(row.id),
                "name": row.name,
                "role": role_name,
                "permissions": [],
            })
            if code:
                item["permissions"].append(code)
        return list(grouped.values())

    @app.post("/api/knowledge-bases")
    def create_knowledge_base(body: KnowledgeBaseCreate, request: Request):
        user_id = acting_user_id(request)
        require_global(user_id, KB_CREATE)
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="知识库名称不能为空")
        with Session(engine) as session:
            row = KnowledgeBase(name=name[:200], owner_id=user_id)
            session.add(row)
            session.flush()
            ensure_library_roles(session, row.id)
            add_member(session, row.id, user_id, ROLE_ADMIN)
            session.commit()
            return {"id": str(row.id), "name": row.name}

    @app.get("/api/knowledge-bases/{kb_id}/delete-preview")
    def preview_delete(kb_id: UUID, request: Request):
        """删之前先看会删掉多少。前端用它做二次确认。"""
        from rag.kb_delete import kb_counts

        user_id = acting_user_id(request)
        require_any(kb_id, user_id, KB_DELETE)
        return {"counts": kb_counts(engine, kb_id)}

    @app.delete("/api/knowledge-bases/{kb_id}")
    def delete_knowledge_base(
        kb_id: UUID,
        request: Request,
        confirm: str = Query(default=""),
    ):
        """物理删除一个库，连带文档、切片、会话、对比。

        **不可恢复。** 必须带 `confirm` 且值等于库名，防止误点。
        `audit_log` 里这个库的历史保留（kb_id 指向已删的库），另记一条
        「谁删了哪个库」的全局审计。
        """
        from rag.kb_delete import delete_knowledge_base as _delete

        user_id = acting_user_id(request)
        require_any(kb_id, user_id, KB_DELETE)
        with Session(engine) as session:
            row = session.get(KnowledgeBase, kb_id)
            if row is None:
                raise HTTPException(status_code=404, detail="知识库不存在")
            name = row.name
        if (confirm or "").strip() != name:
            raise HTTPException(
                status_code=400,
                detail=f"删除知识库需要确认：confirm 必须等于库名「{name}」",
            )
        try:
            result = _delete(engine, kb_id, user_id)
        except LookupError:
            raise HTTPException(status_code=404, detail="知识库不存在") from None
        return result

    @app.get("/api/knowledge-bases/{kb_id}/members")
    def list_members(kb_id: UUID, request: Request):
        require_member(kb_id, acting_user_id(request))
        with Session(engine) as session:
            rows = session.execute(
                select(AppUser, KbRole.name)
                .join(KbMember, KbMember.user_id == AppUser.id)
                .join(KbRole, KbRole.id == KbMember.role_id)
                .where(KbMember.kb_id == kb_id)
                .order_by(AppUser.name, AppUser.id)
            ).all()
        return [
            {"user_id": str(user.id), "name": user.name, "role": role}
            for user, role in rows
        ]

    @app.post("/api/knowledge-bases/{kb_id}/members")
    def grant_member(kb_id: UUID, body: MemberBody, request: Request):
        actor_id = acting_user_id(request)
        require_any(kb_id, actor_id, ROLE_MANAGE)
        name = body.name.strip()
        role_name = body.role.strip()
        if not name:
            raise HTTPException(status_code=400, detail="成员名称不能为空")
        if len(name) > 200:
            raise HTTPException(status_code=400, detail="成员名称不能超过 200 字")
        with Session(engine) as session:
            ensure_library_roles(session, kb_id)
            role = session.scalar(
                select(KbRole).where(KbRole.kb_id == kb_id, KbRole.name == role_name)
            )
            if role is None:
                raise HTTPException(status_code=400, detail="角色不存在")
            target = session.scalar(select(AppUser).where(AppUser.name == name))
            if target is None:
                target = AppUser(name=name)
                session.add(target)
                session.flush()
            if not managers_remain(session, kb_id, target.id, role.id):
                raise HTTPException(status_code=400, detail="至少留一名能管理角色的人")
            try:
                add_member(session, kb_id, target.id, role_name)
            except LookupError as exc:
                raise HTTPException(status_code=400, detail="角色不存在") from exc
            session.add(AuditLog(
                kb_id=kb_id,
                user_id=actor_id,
                action="member",
                object_type="kb_member",
                object_id=str(target.id),
            ))
            try:
                session.commit()
            except IntegrityError as exc:
                raise HTTPException(status_code=400, detail="账号已存在") from exc
            return {"user_id": str(target.id), "name": target.name, "role": role_name}

    @app.get("/api/knowledge-bases/{kb_id}/roles")
    def list_roles(kb_id: UUID, request: Request):
        require_any(kb_id, acting_user_id(request), ROLE_MANAGE)
        with Session(engine) as session:
            roles = session.scalars(
                select(KbRole).where(KbRole.kb_id == kb_id).order_by(KbRole.created_at, KbRole.id)
            ).all()
            return [
                {
                    "id": str(role.id),
                    "name": role.name,
                    "protected": role.protected,
                    "permissions": role_codes(session, role.id),
                }
                for role in roles
            ]

    @app.post("/api/knowledge-bases/{kb_id}/roles")
    def create_role(kb_id: UUID, body: RoleBody, request: Request):
        actor_id = acting_user_id(request)
        require_any(kb_id, actor_id, ROLE_MANAGE)
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="角色名称不能为空")
        if len(name) > 32:
            raise HTTPException(status_code=400, detail="角色名称不能超过 32 字")
        with Session(engine) as session:
            ensure_library_roles(session, kb_id)
            if session.scalar(select(KbRole).where(KbRole.kb_id == kb_id, KbRole.name == name)):
                raise HTTPException(status_code=400, detail="角色已存在")
            role = KbRole(kb_id=kb_id, name=name, protected=False)
            session.add(role)
            session.flush()
            session.add(AuditLog(
                kb_id=kb_id,
                user_id=actor_id,
                action="role",
                object_type="kb_role",
                object_id=str(role.id),
            ))
            session.commit()
            return {"id": str(role.id), "name": role.name, "permissions": []}

    @app.put("/api/knowledge-bases/{kb_id}/roles/{role_id}")
    def update_role(kb_id: UUID, role_id: UUID, body: RolePermissionsBody, request: Request):
        actor_id = acting_user_id(request)
        require_any(kb_id, actor_id, ROLE_MANAGE)
        with Session(engine) as session:
            role = session.scalar(
                select(KbRole).where(KbRole.id == role_id, KbRole.kb_id == kb_id)
            )
            if role is None:
                raise HTTPException(status_code=404, detail="角色不存在")
            set_role_codes(session, role, body.permissions)
            session.flush()
            if not library_has_manager(session, kb_id):
                raise HTTPException(status_code=400, detail="至少留一名能管理角色的人")
            session.add(AuditLog(
                kb_id=kb_id,
                user_id=actor_id,
                action="role",
                object_type="kb_role",
                object_id=str(role.id),
            ))
            session.commit()
            return {"id": str(role.id), "name": role.name, "permissions": role_codes(session, role.id)}

    @app.post("/api/accounts")
    def create_account(body: AccountBody, request: Request):
        actor_id = acting_user_id(request)
        require_global(actor_id, ACCOUNT_CREATE)
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="账号不能为空")
        if len(name) > 200:
            raise HTTPException(status_code=400, detail="账号不能超过 200 字")
        try:
            ensure_password(engine, body.password, AppUser(name=name))
        except InvalidPasswordException as exc:
            raise HTTPException(status_code=400, detail=exc.reason) from exc
        with Session(engine) as session:
            existing = session.scalar(select(AppUser).where(AppUser.name == name))
            if existing is not None and existing.password_hash:
                raise HTTPException(status_code=400, detail="账号已存在")
            if existing is None:
                existing = AppUser(name=name)
                session.add(existing)
                session.flush()
            existing.password_hash = hash_password(body.password)
            session.commit()
            return {"id": str(existing.id), "name": existing.name}

    @app.put("/api/user-permissions")
    def update_user_permissions(body: GlobalPermissionsBody, request: Request):
        actor_id = acting_user_id(request)
        require_global(actor_id, ACCOUNT_CREATE)
        name = body.name.strip()
        chosen = [code for code in body.permissions if code in {KB_CREATE, ACCOUNT_CREATE}]
        if name == "local" and (KB_CREATE not in chosen or ACCOUNT_CREATE not in chosen):
            raise HTTPException(status_code=400, detail="不能取消 local 的建立账号或创建知识库")
        with Session(engine) as session:
            target = session.scalar(select(AppUser).where(AppUser.name == name))
            if target is None:
                raise HTTPException(status_code=404, detail="账号不存在")
            replace_global(session, target.id, chosen)
            session.commit()
            return {"name": target.name, "permissions": global_codes(session, target.id)}

    def tags_by_document(session, document_ids: list[UUID]) -> dict[UUID, list[str]]:
        grouped: dict[UUID, list[str]] = {document_id: [] for document_id in document_ids}
        if not document_ids:
            return grouped
        rows = session.execute(
            select(DocumentTag.document_id, DocumentTag.name)
            .where(DocumentTag.document_id.in_(document_ids))
            .order_by(DocumentTag.created_at, DocumentTag.name)
        ).all()
        for document_id, name in rows:
            grouped[document_id].append(name)
        return grouped

    def active_document(session, kb_id: UUID, filename: str) -> Document | None:
        return session.scalar(
            select(Document).where(
                Document.kb_id == kb_id,
                Document.filename == filename,
                Document.deleted_at.is_(None),
            )
        )

    @app.get("/api/knowledge-bases/{kb_id}/documents")
    def list_documents(kb_id: UUID, request: Request):
        require_any(kb_id, acting_user_id(request), PAGE_DOCUMENTS, DOC_VIEW)
        with Session(engine) as session:
            rows = session.execute(
                select(
                    Document.id,
                    Document.filename,
                    DocumentVersion.status,
                    DocumentVersion.error,
                    DocumentVersion.version_no,
                )
                .join(DocumentVersion, DocumentVersion.document_id == Document.id)
                .where(
                    Document.kb_id == kb_id,
                    Document.deleted_at.is_(None),
                    DocumentVersion.is_current.is_(True),
                )
                .order_by(Document.filename)
            ).all()
            grouped = tags_by_document(session, [row.id for row in rows])
        return [
            {
                "filename": filename,
                "status": status,
                "error": error or "",
                "version_no": version_no,
                "tags": grouped[document_id],
            }
            for document_id, filename, status, error, version_no in rows
        ]

    @app.post("/api/knowledge-bases/{kb_id}/documents")
    async def upload_document(kb_id: UUID, request: Request, file: UploadFile = File(...)):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, DOC_UPLOAD)
        if objects is None:
            raise HTTPException(status_code=500, detail="对象存储未配置")
        filename = Path(file.filename or "").name
        if Path(filename).suffix.lower() not in DocumentLoader.SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=400, detail="只支持 PDF、DOCX、TXT、Markdown")
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="文件是空的")
        job_id = submit_upload(engine, objects, kb_id, user_id, filename, data)
        return {"job_id": job_id, "filename": filename}

    @app.delete("/api/knowledge-bases/{kb_id}/documents/{filename}")
    def remove_document(kb_id: UUID, filename: str, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, DOC_DELETE)
        with Session(engine) as session:
            found = session.scalar(
                select(Document.id).where(
                    Document.kb_id == kb_id,
                    Document.filename == filename,
                    Document.deleted_at.is_(None),
                )
            )
        if found is None:
            raise HTTPException(status_code=404, detail="文档不存在")
        delete_document(engine, kb_id, user_id, filename)
        return Response(status_code=204)

    @app.post("/api/knowledge-bases/{kb_id}/documents/{filename}/tags")
    def add_document_tag(kb_id: UUID, filename: str, body: TagCreate, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, DOC_TAG)
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="标签不能为空")
        if len(name) > TAG_NAME_LIMIT:
            raise HTTPException(status_code=400, detail="标签太长")
        with Session(engine) as session:
            document = active_document(session, kb_id, filename)
            if document is None:
                raise HTTPException(status_code=404, detail="文档不存在")
            existing = session.scalar(
                select(DocumentTag).where(
                    DocumentTag.document_id == document.id,
                    DocumentTag.name == name,
                )
            )
            if existing is None:
                session.add(DocumentTag(
                    document_id=document.id,
                    name=name,
                    kb_id=kb_id,
                    created_by=user_id,
                ))
                session.commit()
            tags = tags_by_document(session, [document.id])[document.id]
        return {"tags": tags}

    @app.delete("/api/knowledge-bases/{kb_id}/documents/{filename}/tags/{name}")
    def remove_document_tag(kb_id: UUID, filename: str, name: str, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, DOC_TAG)
        with Session(engine) as session:
            document = active_document(session, kb_id, filename)
            if document is None:
                raise HTTPException(status_code=404, detail="文档不存在")
            removed = session.execute(
                delete(DocumentTag).where(
                    DocumentTag.document_id == document.id,
                    DocumentTag.name == name,
                )
            )
            if removed.rowcount == 0:
                raise HTTPException(status_code=404, detail="标签不存在")
            session.commit()
        return Response(status_code=204)

    def comparison_pair(body: CompareBody) -> tuple[str, int, int]:
        left_name = body.left_filename.strip()
        right_name = body.right_filename.strip()
        if not left_name or not right_name:
            raise HTTPException(status_code=400, detail="请选择文档")
        if left_name != right_name:
            raise HTTPException(status_code=400, detail="只能对比同一份文档的两个版本")
        if body.left_version == body.right_version:
            raise HTTPException(status_code=400, detail="不能拿同一个版本对比")
        return left_name, min(body.left_version, body.right_version), max(body.left_version, body.right_version)

    def comparison_points(kb_id: UUID, filename: str, old_no: int, new_no: int) -> list[dict]:
        with Session(engine) as session:
            document = active_document(session, kb_id, filename)
            if document is None:
                raise HTTPException(status_code=404, detail="文档不存在")
            old_version = session.scalar(
                select(DocumentVersion).where(
                    DocumentVersion.document_id == document.id,
                    DocumentVersion.version_no == old_no,
                )
            )
            new_version = session.scalar(
                select(DocumentVersion).where(
                    DocumentVersion.document_id == document.id,
                    DocumentVersion.version_no == new_no,
                )
            )
            if old_version is None or new_version is None:
                raise HTTPException(status_code=404, detail="版本不存在")
            if old_version.status != "ready" or new_version.status != "ready":
                raise HTTPException(status_code=400, detail="版本还没入库")
            old_chunks = session.scalars(
                select(Chunk).where(Chunk.version_id == old_version.id).order_by(Chunk.page, Chunk.id)
            ).all()
            new_chunks = session.scalars(
                select(Chunk).where(Chunk.version_id == new_version.id).order_by(Chunk.page, Chunk.id)
            ).all()
        return compare_points(old_chunks, new_chunks)

    def comparison_payload(row: VersionComparison, include_points: bool) -> dict:
        payload = {
            "id": str(row.id),
            "filename": row.filename,
            "old_version": row.old_version_no,
            "new_version": row.new_version_no,
        }
        if include_points:
            payload["points"] = row.points
        return payload

    @app.get("/api/knowledge-bases/{kb_id}/documents/{filename}/versions")
    def document_versions(kb_id: UUID, filename: str, request: Request):
        require_any(kb_id, acting_user_id(request), PAGE_DOCUMENTS, DOC_VIEW, PAGE_COMPARE, COMPARE_VIEW)
        with Session(engine) as session:
            document = active_document(session, kb_id, filename)
            if document is None:
                raise HTTPException(status_code=404, detail="文档不存在")
            rows = session.scalars(
                select(DocumentVersion)
                .where(DocumentVersion.document_id == document.id)
                .order_by(DocumentVersion.version_no)
            ).all()
        return [
            {"version_no": row.version_no, "status": row.status, "is_current": bool(row.is_current)}
            for row in rows
        ]

    @app.post("/api/knowledge-bases/{kb_id}/comparisons/preview")
    def preview_comparison(kb_id: UUID, body: CompareBody, request: Request):
        require_any(kb_id, acting_user_id(request), PAGE_COMPARE, COMPARE_VIEW)
        filename, old_no, new_no = comparison_pair(body)
        points = comparison_points(kb_id, filename, old_no, new_no)
        return {"filename": filename, "old_version": old_no, "new_version": new_no, "points": points}

    @app.post("/api/knowledge-bases/{kb_id}/comparisons")
    def save_comparison(kb_id: UUID, body: CompareBody, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, COMPARE_SAVE)
        filename, old_no, new_no = comparison_pair(body)
        points = comparison_points(kb_id, filename, old_no, new_no)
        with Session(engine) as session:
            document = active_document(session, kb_id, filename)
            row = VersionComparison(
                kb_id=kb_id,
                document_id=document.id,
                filename=document.filename,
                old_version_no=old_no,
                new_version_no=new_no,
                points=points,
                created_by=user_id,
            )
            session.add(row)
            session.flush()
            session.add(AuditLog(
                kb_id=kb_id,
                user_id=user_id,
                action="compare",
                object_type="version_comparison",
                object_id=str(row.id),
            ))
            session.commit()
            session.refresh(row)
            return comparison_payload(row, include_points=True)

    @app.get("/api/knowledge-bases/{kb_id}/comparisons")
    def list_comparisons(kb_id: UUID, request: Request):
        require_any(kb_id, acting_user_id(request), PAGE_COMPARE, COMPARE_VIEW)
        with Session(engine) as session:
            rows = session.scalars(
                select(VersionComparison)
                .where(VersionComparison.kb_id == kb_id)
                .order_by(VersionComparison.created_at, VersionComparison.id)
            ).all()
            return [comparison_payload(row, include_points=False) for row in rows]

    @app.get("/api/knowledge-bases/{kb_id}/comparisons/{comparison_id}")
    def get_comparison(kb_id: UUID, comparison_id: UUID, request: Request):
        require_any(kb_id, acting_user_id(request), PAGE_COMPARE, COMPARE_VIEW)
        with Session(engine) as session:
            row = session.scalar(
                select(VersionComparison).where(
                    VersionComparison.id == comparison_id,
                    VersionComparison.kb_id == kb_id,
                )
            )
            if row is None:
                raise HTTPException(status_code=404, detail="对比不存在")
            return comparison_payload(row, include_points=True)

    @app.get("/api/knowledge-bases/{kb_id}/jobs")
    def jobs(kb_id: UUID, request: Request):
        require_any(kb_id, acting_user_id(request), PAGE_DOCUMENTS, DOC_VIEW)
        return list_jobs(engine, kb_id)

    @app.post("/api/knowledge-bases/{kb_id}/jobs/retry")
    def retry_jobs(kb_id: UUID, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, DOC_RETRY)
        return {"count": retry_failed(engine, kb_id, user_id)}

    @app.post("/api/knowledge-bases/{kb_id}/jobs/{job_id}/retry")
    def retry_one_job(kb_id: UUID, job_id: UUID, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, DOC_RETRY)
        with Session(engine) as session:
            job = session.get(IngestionJob, job_id)
            if job is None or job.kb_id != kb_id:
                raise HTTPException(status_code=404, detail="任务不存在")
        retry_job(engine, str(job_id), user_id)
        return {"status": "queued"}

    @app.post("/api/knowledge-bases/{kb_id}/sessions")
    def create_session(kb_id: UUID, body: SessionCreate, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, PAGE_CHAT, CHAT_ASK)
        name = body.name.strip() or "新对话"
        store = memory_for(kb_id, user_id)
        session_id = store.create_session(name[:200])
        return _public_session(store.get_session(session_id))

    @app.get("/api/knowledge-bases/{kb_id}/sessions")
    def list_sessions(kb_id: UUID, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, PAGE_CHAT, CHAT_ASK)
        return [_public_session(item) for item in memory_for(kb_id, user_id).list_sessions()]

    def _pending_for_session(kb_id: UUID, session_id: UUID) -> list[dict]:
        from rag.agent import pending_from_steps

        with Session(engine) as session:
            rows = session.scalars(
                select(QueryTrace)
                .where(QueryTrace.kb_id == kb_id, QueryTrace.session_id == session_id)
                .order_by(QueryTrace.created_at, QueryTrace.id)
            ).all()
        pending = []
        for row in rows:
            card = pending_from_steps(row.steps or {})
            if card is None:
                continue
            pending.append({"id": str(row.id), "query": row.query, **card})
        return pending

    def _unavailable_for_session(kb_id: UUID, session_id: UUID) -> list[dict]:
        """工具没有完成检索的那几次提问。

        两种都要给：连不上（「工具不可用」）和工具内部失败（「工具执行失败」）。
        两者的说明和标题不同，页面按 `status` 显示对应文案。
        """
        from rag.agent import FAILED_NOTICE, UNAVAILABLE_NOTICE

        with Session(engine) as session:
            rows = session.scalars(
                select(QueryTrace)
                .where(QueryTrace.kb_id == kb_id, QueryTrace.session_id == session_id)
                .order_by(QueryTrace.created_at, QueryTrace.id)
            ).all()
        notices = []
        for row in rows:
            steps = row.steps or {}
            status = steps.get("status")
            if status == "工具不可用":
                notices.append({
                    "id": str(row.id),
                    "query": row.query,
                    "status": status,
                    "notice": UNAVAILABLE_NOTICE,
                })
            elif status == "工具执行失败":
                notices.append({
                    "id": str(row.id),
                    "query": row.query,
                    "status": status,
                    "notice": FAILED_NOTICE,
                })
        return notices

    def _degraded_for_session(kb_id: UUID, session_id: UUID) -> list[dict]:
        with Session(engine) as session:
            rows = session.scalars(
                select(QueryTrace)
                .where(QueryTrace.kb_id == kb_id, QueryTrace.session_id == session_id)
                .order_by(QueryTrace.created_at, QueryTrace.id)
            ).all()
        notices = []
        for row in rows:
            steps = row.steps or {}
            if steps.get("status") != "回答模型不可用":
                continue
            payload = steps.get("degraded") or {}
            notices.append({
                "id": str(row.id),
                "query": row.query,
                "notice": payload.get("notice") or "",
                "fragments": payload.get("fragments") or [],
            })
        return notices

    def _settle_trace(kb_id: UUID, session_id: UUID, trace_id: UUID, user_id: UUID, *, accepted: bool):
        from rag.agent import pending_from_steps
        from rag.compare import still_current

        store = open_session(kb_id, session_id, user_id)
        with Session(engine) as session:
            row = session.scalar(
                select(QueryTrace).where(
                    QueryTrace.id == trace_id,
                    QueryTrace.kb_id == kb_id,
                    QueryTrace.session_id == session_id,
                )
            )
            if row is None:
                raise HTTPException(status_code=404, detail="这次提问不存在")
            card = pending_from_steps(row.steps or {})
            if card is None:
                raise HTTPException(status_code=400, detail="这次提问不在待确认")
            if card.get("stale"):
                raise HTTPException(status_code=400, detail="版本已变，请重新提问")
            query_text = row.query
            scope = (row.steps or {}).get("scope")

        # 确认之前再看一次拟采用的版本是否仍是当前版。换过版就不采用旧结论。
        if accepted:
            stale = still_current(engine, kb_id, _source_list(card))
            if stale:
                _mark_stale(kb_id, session_id, trace_id, stale)
                raise HTTPException(status_code=409, detail="版本已变，请重新提问")

        # 从图的暂停点接着跑。续跑失败不影响确认本身：已核对过的拟答复仍在 steps 里，
        # 下面照样写助手消息和确认人移交。检查点只负责「从哪一步继续」。
        _resume_from_pause(
            build_retriever(kb_id, user_id, tuple(scope) if scope else None),
            query_text,
            trace_id,
            "confirm" if accepted else "reject",
        )

        with Session(engine) as session:
            row = session.scalar(
                select(QueryTrace).where(
                    QueryTrace.id == trace_id,
                    QueryTrace.kb_id == kb_id,
                    QueryTrace.session_id == session_id,
                )
            )
            # 再读一次：续跑可能已经改过这一行，重复确认要靠这里判。
            card = pending_from_steps(row.steps or {})
            if card is None:
                raise HTTPException(status_code=400, detail="这次提问不在待确认")
            steps = dict(row.steps or {})
            handoffs = list(steps.get("handoffs") or [])
            handoffs.append({
                "role": "确认人",
                "tool": "confirm" if accepted else "reject",
                "handed": card["answer"] if accepted else "拒绝",
            })
            steps["handoffs"] = handoffs
            if accepted:
                steps["status"] = "已答复"
                store.add_message(str(session_id), "assistant", card["answer"])
            row.steps = steps
            flag_modified(row, "steps")
            session.commit()
        return {"id": str(trace_id), "status": steps["status"], "pending": _pending_for_session(kb_id, session_id)}

    def _source_list(card: dict) -> list[str]:
        """卡片上的来源拆成一行一条，用来核对版本。"""
        raw = card.get("source") or ""
        return [item.strip() for item in raw.replace("、", "\n").splitlines() if item.strip()]

    def _mark_stale(kb_id: UUID, session_id: UUID, trace_id: UUID, stale: list[str]) -> None:
        """把这一行标成版本已变。不写助手消息，不采用旧结论。"""
        with Session(engine) as session:
            row = session.scalar(
                select(QueryTrace).where(
                    QueryTrace.id == trace_id,
                    QueryTrace.kb_id == kb_id,
                    QueryTrace.session_id == session_id,
                )
            )
            if row is None:
                return
            steps = dict(row.steps or {})
            steps["status"] = "版本已变"
            steps["stale"] = list(stale)
            handoffs = list(steps.get("handoffs") or [])
            handoffs.append({
                "role": "确认人",
                "tool": "confirm",
                "handed": STALE_NOTICE,
                "reason": STALE_NOTICE,
                "executed": False,
            })
            steps["handoffs"] = handoffs
            row.steps = steps
            flag_modified(row, "steps")
            session.commit()

    def _resume_from_pause(retriever, query: str, trace_id: UUID, decision: str) -> None:
        from rag.checkpoint import saver_for
        from rag.mcp_host import bind_retriever
        from rag.orchestrator import resume_answer

        store = getattr(retriever, "vector_store", None)
        engine_ = getattr(store, "engine", None)
        if engine_ is None:
            return
        try:
            bind_retriever(retriever)
            with saver_for(engine_) as saver:
                resume_answer(
                    retriever,
                    query,
                    [],
                    checkpointer=saver,
                    thread_id=trace_id,
                    decision=decision,
                )
        except Exception:
            # 检查点缺失时走不到暂停点。数据库那一行仍是权威来源，确认照常生效。
            pass

    @app.get("/api/knowledge-bases/{kb_id}/sessions/{session_id}")
    def get_session(kb_id: UUID, session_id: UUID, request: Request):
        store = require_session(kb_id, session_id, acting_user_id(request))
        item = store.get_session(str(session_id))
        messages = store.get_session_messages(str(session_id))
        with Session(engine) as session:
            marks = {}
            if messages:
                rows = session.scalars(
                    select(AnswerMark).where(
                        AnswerMark.message_id.in_([message["id"] for message in messages])
                    )
                ).all()
                marks = {str(row.message_id): row.label for row in rows}
        return {
            **_public_session(item),
            "messages": [
                {
                    "id": message["id"],
                    "role": message["role"],
                    "content": message["content"],
                    "mark": marks.get(message["id"]),
                }
                for message in messages
            ],
            "pending": _pending_for_session(kb_id, session_id),
            "unavailable": _unavailable_for_session(kb_id, session_id),
            "degraded": _degraded_for_session(kb_id, session_id),
        }

    @app.post("/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{trace_id}/confirm")
    def confirm_trace(kb_id: UUID, session_id: UUID, trace_id: UUID, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, CHAT_CONFIRM)
        return _settle_trace(kb_id, session_id, trace_id, user_id, accepted=True)

    @app.post("/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{trace_id}/reject")
    def reject_trace(kb_id: UUID, session_id: UUID, trace_id: UUID, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, CHAT_CONFIRM)
        return _settle_trace(kb_id, session_id, trace_id, user_id, accepted=False)

    @app.put("/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages/{message_id}/mark")
    def mark_answer(kb_id: UUID, session_id: UUID, message_id: UUID, body: MarkBody, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, CHAT_MARK)
        store = open_session(kb_id, session_id, user_id)
        label = body.label.strip()
        if label not in MARK_LABELS:
            raise HTTPException(status_code=400, detail="标记只能是引用对、引用错或不该答")
        messages = store.get_session_messages(str(session_id))
        target = next((item for item in messages if item["id"] == str(message_id)), None)
        if target is None:
            raise HTTPException(status_code=404, detail="回答不存在")
        if target["role"] != "assistant":
            raise HTTPException(status_code=400, detail="只能标记回答")
        question = ""
        for item in messages:
            if item["id"] == target["id"]:
                break
            if item["role"] == "user":
                question = item["content"]
        sources = ""
        if SOURCE_MARKER in target["content"]:
            sources = target["content"].rsplit(SOURCE_MARKER, 1)[1]
        with Session(engine) as session:
            row = session.scalar(select(AnswerMark).where(AnswerMark.message_id == message_id))
            if row is None:
                row = AnswerMark(
                    kb_id=kb_id,
                    session_id=session_id,
                    message_id=message_id,
                    user_id=user_id,
                    label=label,
                    question=question,
                    sources=sources,
                )
                session.add(row)
            else:
                row.label = label
                if question:
                    row.question = question
                row.sources = sources
                row.updated_at = datetime.now(timezone.utc)
            session.commit()
            session.refresh(row)
            return {"id": str(row.id), "label": row.label}

    @app.get("/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces")
    def list_traces(kb_id: UUID, session_id: UUID, request: Request):
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, PAGE_REVIEW, REVIEW_VIEW)
        open_session(kb_id, session_id, user_id)
        with Session(engine) as session:
            rows = session.scalars(
                select(QueryTrace)
                .where(QueryTrace.kb_id == kb_id, QueryTrace.session_id == session_id)
                .order_by(QueryTrace.created_at, QueryTrace.id)
            ).all()
        return [
            {"id": str(row.id), "query": row.query, "steps": row.steps}
            for row in rows
        ]

    @app.post(
        "/api/knowledge-bases/{kb_id}/sessions/{session_id}/traces/{trace_id}/replay/{index}"
    )
    def replay_step(kb_id: UUID, session_id: UUID, trace_id: UUID, index: int, request: Request):
        """按步骤重放。只重跑这一步，不改原来的答复、状态和会话消息。"""
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, PAGE_REVIEW, REVIEW_VIEW)
        store = open_session(kb_id, session_id, user_id)
        del store
        with Session(engine) as session:
            row = session.scalar(
                select(QueryTrace).where(
                    QueryTrace.id == trace_id,
                    QueryTrace.kb_id == kb_id,
                    QueryTrace.session_id == session_id,
                )
            )
            if row is None:
                raise HTTPException(status_code=404, detail="这次提问不存在")
            handoffs = list((row.steps or {}).get("handoffs") or [])
            if index < 0 or index >= len(handoffs):
                raise HTTPException(status_code=404, detail="这一步不存在")
            handoff = dict(handoffs[index])
            scope = (row.steps or {}).get("scope")

        from rag.replay import replay_handoff, replayable

        if not replayable(handoff):
            raise HTTPException(status_code=400, detail="这一步不能重放")
        result = replay_handoff(
            engine,
            kb_id,
            user_id,
            tuple(scope) if scope else None,
            handoff,
            retriever=build_retriever(kb_id, user_id, tuple(scope) if scope else None),
        )
        return result

    @app.patch("/api/knowledge-bases/{kb_id}/sessions/{session_id}")
    def update_session(kb_id: UUID, session_id: UUID, body: SessionPatch, request: Request):
        store = require_session(kb_id, session_id, acting_user_id(request))
        if body.name is not None:
            name = body.name.strip()
            if not name:
                raise HTTPException(status_code=400, detail="会话名称不能为空")
            store.rename_session(str(session_id), name[:200])
        if body.pinned is not None:
            store.pin_session(str(session_id), body.pinned)
        return _public_session(store.get_session(str(session_id)))

    @app.delete("/api/knowledge-bases/{kb_id}/sessions/{session_id}")
    def delete_session(kb_id: UUID, session_id: UUID, request: Request):
        store = require_session(kb_id, session_id, acting_user_id(request))
        store.delete_session(str(session_id))
        return Response(status_code=204)

    @app.post("/api/knowledge-bases/{kb_id}/sessions/{session_id}/messages")
    def ask(kb_id: UUID, session_id: UUID, body: AskBody, request: Request):
        query = body.query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="请输入问题")
        document = (body.document or "").strip()
        tag = (body.tag or "").strip()
        if document and tag:
            raise HTTPException(status_code=400, detail="一次只能限定文档或标签")
        scope = ("document", document) if document else ("tag", tag) if tag else None
        user_id = acting_user_id(request)
        require_any(kb_id, user_id, CHAT_ASK)
        store = require_session(kb_id, session_id, user_id)
        history = store.get_context_messages(str(session_id), keep=CONTEXT_KEEP)
        store.add_message(str(session_id), "user", query)
        retriever = build_retriever(kb_id, user_id, scope)
        if scope:
            retriever.request_scope = list(scope)
        retriever.trace_id = open_trace(engine, kb_id, session_id, query, scope=scope)
        generated = answer(retriever, query, history)

        async def events():
            parts = []
            result = {}
            wrote = False
            try:
                while True:
                    try:
                        piece = await anyio.to_thread.run_sync(_pull_next, generated)
                    except _StreamStop as stop:
                        result = stop.value or {}
                        break
                    if isinstance(piece, dict):
                        name = piece.get("status")
                        if name in {"正在检索", "正在核对", "未找到", "核对未通过"}:
                            yield _sse({"status": name})
                        continue
                    parts.append(piece or "")
                    if piece:
                        yield _sse({"delta": piece})
                final_answer = result.get("answer") or "".join(parts)
                sources = result.get("sources") or []
                pending = bool(result.get("pending"))
                unavailable = bool(result.get("unavailable"))
                timed_out = bool(result.get("timed_out"))
                failed = bool(result.get("failed"))
                degraded = bool(result.get("degraded"))
                if timed_out or failed or unavailable or degraded:
                    final_answer = ""
                    sources = []
                elif sources:
                    final_answer += "\n\n参考来源：" + "、".join(sources)
                if not pending and not unavailable and not timed_out and not failed and not degraded:
                    store.add_message(str(session_id), "assistant", final_answer)
                    store.trim_session(str(session_id), keep=CONTEXT_KEEP)
                _write_trace(
                    engine, kb_id, session_id, query, retriever, bool(result.get("not_found")),
                    trace_id=getattr(retriever, "trace_id", None),
                )
                wrote = True
                yield _sse({
                    "done": True,
                    "pending": pending,
                    "unavailable": unavailable,
                    "degraded": degraded,
                    "notice": result.get("notice") or "",
                    "fragments": result.get("fragments") or [],
                    "answer": "" if unavailable or timed_out or failed or degraded else final_answer,
                    "sources": [] if unavailable or timed_out or failed or degraded else sources,
                    "not_found": False if unavailable else bool(result.get("not_found")),
                })
            except (GeneratorExit, asyncio.CancelledError):
                if not wrote:
                    handoffs = list(getattr(retriever, "handoffs", []) or [])
                    if handoffs and not handoffs[-1].get("reason"):
                        handoffs[-1]["reason"] = "已取消"
                        retriever.handoffs = handoffs
                    retriever.answer_status = "已取消"
                    _write_trace(
                        engine, kb_id, session_id, query, retriever, False,
                        trace_id=getattr(retriever, "trace_id", None),
                    )
                raise
            except Exception:
                # 检索或模型中途抛错时，这一行不能停在「收到」。沿用已经有的「已取消」，
                # 表示这次提问没有跑完、也没有写出答复，不另造新的状态名。
                if not wrote:
                    retriever.answer_status = "已取消"
                    _write_trace(
                        engine, kb_id, session_id, query, retriever, False,
                        trace_id=getattr(retriever, "trace_id", None),
                    )
                raise

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def open_trace(engine, kb_id, session_id, query: str, scope=None) -> UUID:
    """开跑时先插入这一行，状态写「收到」。跑完再补完整步骤，仍是同一行。

    检查点的 thread 用这个 id，复盘仍以这一行为准。这次请求的范围也记在这里，
    续跑和确认时沿用同一份，不重新解释请求。
    """
    steps = {"status": "收到"}
    if scope:
        steps["scope"] = list(scope)
    with Session(engine) as session:
        row = QueryTrace(
            kb_id=kb_id,
            session_id=session_id,
            query=query,
            steps=steps,
        )
        session.add(row)
        session.flush()
        trace_id = row.id
        session.commit()
    return trace_id


def _write_trace(engine, kb_id, session_id, query: str, retriever, not_found: bool, trace_id=None) -> None:
    from rag.agent import usage_summary

    steps = {
        "recall": {"vector": [], "lexical": []},
        "fused": [],
        "reranked": [],
        "dropped": [],
        "context": [],
        "not_found": True,
    }
    reader = getattr(retriever, "trace_steps", None)
    traced = reader() if reader else None
    if traced:
        steps = dict(traced)
    elif not not_found:
        steps["not_found"] = False
    if not_found:
        steps["not_found"] = True
        steps["context"] = []
    handoffs = getattr(retriever, "handoffs", None)
    if handoffs:
        steps["handoffs"] = list(handoffs)
    status = getattr(retriever, "answer_status", None)
    if status:
        steps["status"] = status
    degraded = getattr(retriever, "degraded", None)
    if degraded:
        steps["degraded"] = degraded
    variants = getattr(retriever, "query_variants", None)
    if variants:
        steps["queries"] = list(variants)
    usage = usage_summary(steps.get("handoffs") or [])
    if usage:
        steps["usage"] = usage
    with Session(engine) as session:
        if trace_id is not None:
            row = session.get(QueryTrace, trace_id)
            if row is not None:
                row.steps = steps
                flag_modified(row, "steps")
                session.commit()
                return
        session.add(QueryTrace(
            kb_id=kb_id,
            session_id=session_id,
            query=query,
            steps=steps,
        ))
        session.commit()


def _public_session(item: dict) -> dict:
    return {
        "id": item["id"],
        "name": item["name"],
        "pinned": bool(item["pinned"]),
        "count": item["count"],
    }


class _StreamStop(Exception):
    def __init__(self, value):
        self.value = value


def _pull_next(generated):
    try:
        return next(generated)
    except StopIteration as stop:
        raise _StreamStop(stop.value) from None


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
