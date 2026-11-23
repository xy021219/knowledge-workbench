"""知识库、会话和流式问答的 HTTP 接口。

采购模拟工具不在这里注册。检索范围是会话所属的知识库。
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi_users.exceptions import InvalidPasswordException, InvalidResetPasswordToken
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from db.models import (
    AnswerMark,
    AppUser,
    AuditLog,
    Chunk,
    Document,
    DocumentTag,
    DocumentVersion,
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
from rag.agent import Agent
from rag.compare import compare_points, compare_specialist, version_differences
from rag.document_loader import DocumentLoader
from rag.ingest import delete_document, list_jobs, retry_failed, submit_upload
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


def agent_answerer(retriever, query, history):
    """产品路径：先由检索专员调用检索。没有命中就返回 not_found，不再让模型编答案。"""
    from rag.agent import adopt_new_version, retrieval_specialist, tool_output_is_not_found

    raw = retrieval_specialist(retriever, query)
    store = getattr(retriever, "vector_store", None)
    if store is not None and getattr(store, "engine", None) is not None:
        if "按新版回答" in (query or ""):
            handoff = version_differences(
                store.engine,
                store.kb_id,
                query,
                getattr(store, "scope", None),
            )
            if handoff:
                answer = adopt_new_version(handoff["handed"])
                handoffs = list(getattr(retriever, "handoffs", []) or [])
                handoffs.append(handoff)
                retriever.handoffs = handoffs
                yield answer
                return {"answer": answer, "sources": [], "not_found": False}
        compared = compare_specialist(
            store.engine,
            store.kb_id,
            query,
            getattr(store, "scope", None),
        )
        if compared:
            answer, handoff = compared
            handoffs = list(getattr(retriever, "handoffs", []) or [])
            handoffs.append(handoff)
            retriever.handoffs = handoffs
            yield answer
            return {"answer": answer, "sources": [], "not_found": False}

    if tool_output_is_not_found(raw):
        message = json.loads(raw).get("message") or "知识库中未找到与问题相关的内容"
        yield message
        return {"answer": message, "sources": [], "not_found": True}

    from rag.tools import format_cited_segments, format_table_citation

    try:
        hits = json.loads(raw)
    except (TypeError, ValueError):
        hits = None
    quoted = format_cited_segments(hits) or format_table_citation(hits)
    if quoted:
        yield quoted
        return {"answer": quoted, "sources": [], "not_found": False}

    generated = Agent(retriever, include_sim_tools=False).answer_stream(query, history=history)
    try:
        while True:
            yield next(generated)
    except StopIteration as stop:
        return stop.value or {"answer": "", "sources": [], "not_found": False}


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
        }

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
        generated = answer(retriever, query, history)

        def events():
            parts = []
            result = {}
            try:
                while True:
                    piece = next(generated)
                    parts.append(piece or "")
                    if piece:
                        yield _sse({"delta": piece})
            except StopIteration as stop:
                result = stop.value or {}
            final_answer = result.get("answer") or "".join(parts)
            sources = result.get("sources") or []
            if sources:
                final_answer += "\n\n参考来源：" + "、".join(sources)
            store.add_message(str(session_id), "assistant", final_answer)
            store.trim_session(str(session_id), keep=CONTEXT_KEEP)
            yield _sse({
                "done": True,
                "answer": final_answer,
                "sources": sources,
                "not_found": bool(result.get("not_found")),
            })
            _write_trace(engine, kb_id, session_id, query, retriever, bool(result.get("not_found")))

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def _write_trace(engine, kb_id, session_id, query: str, retriever, not_found: bool) -> None:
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
    if not_found:
        steps["not_found"] = True
        steps["context"] = []
    handoffs = getattr(retriever, "handoffs", None)
    if handoffs:
        steps["handoffs"] = list(handoffs)
    with Session(engine) as session:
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


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
