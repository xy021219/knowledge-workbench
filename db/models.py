"""平台表。产品路径的库结构以这里为准，迁移由 Alembic 从这些模型生成。"""

from datetime import datetime
from uuid import UUID, uuid4

from fastapi_users_db_sqlalchemy.access_token import SQLAlchemyBaseAccessTokenTable
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from config import config


class Base(DeclarativeBase):
    pass


def new_id():
    return uuid4()


class AppUser(Base):
    __tablename__ = "app_user"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    password_hash: Mapped[str | None] = mapped_column(String(1024))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    @property
    def email(self) -> str:
        return self.name

    @property
    def hashed_password(self) -> str:
        return self.password_hash or ""

    @property
    def is_active(self) -> bool:
        return True

    @property
    def is_superuser(self) -> bool:
        """库协议要这个字段。知识库权限不看它，仍走成员角色。"""
        return False

    @property
    def is_verified(self) -> bool:
        return True


class AccessToken(SQLAlchemyBaseAccessTokenTable, Base):
    """登录令牌。过期按创建时间计算，退出时删掉这一行。"""

    __tablename__ = "access_token"

    user_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("app_user.id", ondelete="CASCADE"), nullable=False
    )


class KnowledgeBase(Base):
    __tablename__ = "knowledge_base"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class KbRole(Base):
    """一个知识库自己的角色。勾选记在这个角色上，人再放进来。"""

    __tablename__ = "kb_role"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id"))
    name: Mapped[str] = mapped_column(String(32))
    protected: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        Index("uq_kb_role_name", "kb_id", "name", unique=True),
    )


class KbRolePermission(Base):
    __tablename__ = "kb_role_permission"

    role_id: Mapped[UUID] = mapped_column(
        ForeignKey("kb_role.id", ondelete="CASCADE"), primary_key=True
    )
    code: Mapped[str] = mapped_column(String(32), primary_key=True)


class UserPermission(Base):
    """不属于某一个库的权限，例如创建知识库和建立账号。"""

    __tablename__ = "user_permission"

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("app_user.id", ondelete="CASCADE"), primary_key=True
    )
    code: Mapped[str] = mapped_column(String(32), primary_key=True)


class KbMember(Base):
    """一个人在一个库里只担任一个角色。"""

    __tablename__ = "kb_member"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id"))
    user_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id"))
    role_id: Mapped[UUID] = mapped_column(ForeignKey("kb_role.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        Index("uq_kb_member", "kb_id", "user_id", unique=True),
    )


class Document(Base):
    __tablename__ = "document"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id"))
    filename: Mapped[str] = mapped_column(String(500))
    created_by: Mapped[UUID] = mapped_column(ForeignKey("app_user.id"))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        Index(
            "uq_document_active_name",
            "kb_id",
            "filename",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
        ),
    )


class DocumentTag(Base):
    """标签跟着文档，不跟着某一个版本。已有文档没有行，就不算有标签。"""

    __tablename__ = "document_tag"

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("document.id", ondelete="CASCADE"), primary_key=True
    )
    name: Mapped[str] = mapped_column(String(32), primary_key=True)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id", ondelete="CASCADE"))
    created_by: Mapped[UUID] = mapped_column(ForeignKey("app_user.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class DocumentVersion(Base):
    __tablename__ = "document_version"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    document_id: Mapped[UUID] = mapped_column(ForeignKey("document.id"))
    version_no: Mapped[int] = mapped_column(Integer)
    object_key: Mapped[str] = mapped_column(String(1024))
    checksum: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    error: Mapped[str | None] = mapped_column(Text)
    is_current: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    created_by: Mapped[UUID] = mapped_column(ForeignKey("app_user.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        Index("uq_document_version_no", "document_id", "version_no", unique=True),
        Index(
            "uq_document_one_current",
            "document_id",
            unique=True,
            postgresql_where=text("is_current"),
        ),
    )


class VersionComparison(Base):
    """保存下来的两版对比。不是文档，也不写进切片。"""

    __tablename__ = "version_comparison"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id"))
    document_id: Mapped[UUID] = mapped_column(ForeignKey("document.id"))
    filename: Mapped[str] = mapped_column(String(500))
    old_version_no: Mapped[int] = mapped_column(Integer)
    new_version_no: Mapped[int] = mapped_column(Integer)
    points: Mapped[list] = mapped_column(JSONB)
    created_by: Mapped[UUID] = mapped_column(ForeignKey("app_user.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Chunk(Base):
    __tablename__ = "chunk"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id"))
    document_id: Mapped[UUID] = mapped_column(ForeignKey("document.id"))
    version_id: Mapped[UUID] = mapped_column(ForeignKey("document_version.id"))
    content: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str] = mapped_column(String(32), server_default=text("'text'"), default="text")
    page: Mapped[int | None] = mapped_column(Integer)
    chapter: Mapped[str | None] = mapped_column(String(200))
    section: Mapped[str | None] = mapped_column(String(200))
    embedding = mapped_column(Vector(config.embedding.dimensions), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        Index("ix_chunk_kb", "kb_id"),
        Index("ix_chunk_version", "version_id"),
        Index(
            "ix_chunk_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class ChunkTerm(Base):
    __tablename__ = "chunk_term"

    chunk_id: Mapped[UUID] = mapped_column(
        ForeignKey("chunk.id", ondelete="CASCADE"), primary_key=True
    )
    term: Mapped[str] = mapped_column(String(256), primary_key=True)
    tf: Mapped[int] = mapped_column(Integer)


class IngestionJob(Base):
    __tablename__ = "ingestion_job"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id"))
    version_id: Mapped[UUID] = mapped_column(ForeignKey("document_version.id"))
    status: Mapped[str] = mapped_column(String(32))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ChatSession(Base):
    __tablename__ = "chat_session"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id"))
    user_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id"))
    name: Mapped[str] = mapped_column(String(200))
    pinned: Mapped[bool] = mapped_column(Boolean, server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ChatMessage(Base):
    __tablename__ = "chat_message"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    session_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_session.id", ondelete="CASCADE")
    )
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class AnswerMark(Base):
    """一条回答上的标记。再标一次就改掉这一行，不另留一套。"""

    __tablename__ = "answer_mark"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id"))
    session_id: Mapped[UUID] = mapped_column(ForeignKey("chat_session.id", ondelete="CASCADE"))
    message_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_message.id", ondelete="CASCADE"), unique=True
    )
    user_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id"))
    label: Mapped[str] = mapped_column(String(16))
    question: Mapped[str] = mapped_column(Text)
    sources: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ChatSummary(Base):
    __tablename__ = "chat_summary"

    session_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_session.id", ondelete="CASCADE"), primary_key=True
    )
    content: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class QueryTrace(Base):
    """表里记下每次提问的复盘。阶段 0 只建表，阶段 1 批次 4 开始写入。"""

    __tablename__ = "query_trace"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID] = mapped_column(ForeignKey("knowledge_base.id"))
    session_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("chat_session.id", ondelete="CASCADE")
    )
    query: Mapped[str] = mapped_column(Text)
    steps: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class AuditLog(Base):
    """审计日志。

    `kb_id` 不做外键，且可空。原因：删库之后「谁上传过、谁删过文档」这些记录
    要留下来，而库已经不存在了。若加外键，删库就会被历史审计挡住。
    读审计时按 kb_id 关联知识库要允许关联不上——这是有意的，不是缺陷。
    """

    __tablename__ = "audit_log"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=new_id)
    kb_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    user_id: Mapped[UUID] = mapped_column(ForeignKey("app_user.id"))
    action: Mapped[str] = mapped_column(String(64))
    object_type: Mapped[str] = mapped_column(String(64))
    object_id: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
