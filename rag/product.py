"""产品入口使用的存储。默认走 PostgreSQL 和本地对象目录。"""

import os
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from config import config
from db.models import AppUser, KnowledgeBase
from rag.authz import ACCOUNT_CREATE, KB_CREATE, ROLE_ADMIN, add_member, ensure_library_roles, grant_global
from rag.passwords import hash_password, uses_library_hash
from rag.object_store import LocalObjectStore
from rag.pg_memory import PgMemoryStore
from rag.pg_vector_store import PgLexicalStore, PgVectorStore

LOCAL_USER_NAME = "local"
DEFAULT_KB_NAME = "默认知识库"


class ProductStorage:
    def __init__(self, engine, user_id, kb_id, objects, vector, lexical, memory):
        self.engine = engine
        self.user_id = user_id
        self.kb_id = kb_id
        self.objects = objects
        self.vector = vector
        self.lexical = lexical
        self.memory = memory


def open_product_storage(embedding_model, *, database_url: str | None = None, object_root=None):
    url = database_url or config.database_url
    upgrade_database(url)
    engine = create_engine(url, pool_pre_ping=True)
    user_id, kb_id = ensure_local_owner(engine)
    root = Path(object_root) if object_root is not None else config.object_dir
    root.mkdir(parents=True, exist_ok=True)
    return ProductStorage(
        engine=engine,
        user_id=user_id,
        kb_id=kb_id,
        objects=LocalObjectStore(root),
        vector=PgVectorStore(kb_id, user_id, engine, embedding_model),
        lexical=PgLexicalStore(kb_id, engine),
        memory=PgMemoryStore(kb_id, user_id, engine),
    )


def upgrade_database(url: str) -> None:
    """把指定库升到当前迁移。产品库和测试库用不同的 URL。"""
    root = Path(__file__).resolve().parents[1]
    previous = os.environ.get("MIGRATION_DATABASE_URL")
    os.environ["MIGRATION_DATABASE_URL"] = url
    try:
        command.upgrade(Config(str(root / "alembic.ini")), "head")
    finally:
        if previous is None:
            os.environ.pop("MIGRATION_DATABASE_URL", None)
        else:
            os.environ["MIGRATION_DATABASE_URL"] = previous


def ensure_local_owner(engine):
    """启动时保证有一个本地用户和他拥有的默认知识库。"""
    with Session(engine) as session:
        user = session.scalar(select(AppUser).where(AppUser.name == LOCAL_USER_NAME))
        if user is None:
            user = AppUser(name=LOCAL_USER_NAME)
            session.add(user)
            session.flush()
        raw = os.getenv("LOCAL_PASSWORD")
        if raw and not uses_library_hash(user.password_hash):
            user.password_hash = hash_password(raw)
        kb = session.scalar(
            select(KnowledgeBase).where(
                KnowledgeBase.owner_id == user.id,
                KnowledgeBase.name == DEFAULT_KB_NAME,
            )
        )
        if kb is None:
            kb = KnowledgeBase(name=DEFAULT_KB_NAME, owner_id=user.id)
            session.add(kb)
            session.flush()
        ensure_library_roles(session, kb.id)
        from db.models import KbMember
        member = session.scalar(
            select(KbMember).where(KbMember.kb_id == kb.id, KbMember.user_id == user.id)
        )
        if member is None:
            add_member(session, kb.id, user.id, ROLE_ADMIN)
        grant_global(session, user.id, [KB_CREATE, ACCOUNT_CREATE])
        session.commit()
        return user.id, kb.id
