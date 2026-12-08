"""删掉一个知识库，连带它的文档、切片、会话、对比和审计。

和删文档不同：删文档是软删（`deleted_at` 置上，切片还在表里，检索条件排除它），
删库是**物理删除**，删完无法恢复。所以：

- 必须有 `kb:delete` 权限（管理员默认有，只读没有）。
- 要传确认字符串，防止误点。接口层把这件事交给调用方。
- 整个删除在一个事务里，失败就全回滚，不留半拉子库。

删除顺序按外键依赖排：先删引用了别的东西的表，最后删 `knowledge_base`。
本仓库大部分外键没写 `ondelete=CASCADE`，所以不能靠级联，必须逐张表删。
"""

from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from db.models import AuditLog, KnowledgeBase

# 顺序：被引用的表在后。改这里之前先看 db/models.py 的外键。
_STEPS = (
    ("chunk_term", "DELETE FROM chunk_term WHERE chunk_id IN "
                   "(SELECT id FROM chunk WHERE kb_id = :kb)"),
    ("chunk", "DELETE FROM chunk WHERE kb_id = :kb"),
    ("ingestion_job", "DELETE FROM ingestion_job WHERE kb_id = :kb"),
    # 检查点表挂在 thread_id 上，thread 是 query_trace.id，所以要在删 trace 之前删。
    ("checkpoint_writes", "DELETE FROM checkpoint_writes WHERE thread_id IN "
                          "(SELECT CAST(id AS TEXT) FROM query_trace WHERE kb_id = :kb)"),
    ("checkpoint_blobs", "DELETE FROM checkpoint_blobs WHERE thread_id IN "
                         "(SELECT CAST(id AS TEXT) FROM query_trace WHERE kb_id = :kb)"),
    ("checkpoint_migrations_skip", None),  # 这张表是库级的，不按 kb 删
    ("checkpoints", "DELETE FROM checkpoints WHERE thread_id IN "
                    "(SELECT CAST(id AS TEXT) FROM query_trace WHERE kb_id = :kb)"),
    ("query_trace", "DELETE FROM query_trace WHERE kb_id = :kb"),
    ("answer_mark", "DELETE FROM answer_mark WHERE session_id IN "
                    "(SELECT id FROM chat_session WHERE kb_id = :kb)"),
    ("chat_message", "DELETE FROM chat_message WHERE session_id IN "
                     "(SELECT id FROM chat_session WHERE kb_id = :kb)"),
    ("chat_summary", "DELETE FROM chat_summary WHERE session_id IN "
                     "(SELECT id FROM chat_session WHERE kb_id = :kb)"),
    ("chat_session", "DELETE FROM chat_session WHERE kb_id = :kb"),
    ("document_version", "DELETE FROM document_version WHERE document_id IN "
                         "(SELECT id FROM document WHERE kb_id = :kb)"),
    ("version_comparison", "DELETE FROM version_comparison WHERE kb_id = :kb"),
    ("document_tag", "DELETE FROM document_tag WHERE kb_id = :kb"),
    ("document", "DELETE FROM document WHERE kb_id = :kb"),
    ("kb_member", "DELETE FROM kb_member WHERE kb_id = :kb"),
    ("kb_role_permission", "DELETE FROM kb_role_permission WHERE role_id IN "
                           "(SELECT id FROM kb_role WHERE kb_id = :kb)"),
    ("kb_role", "DELETE FROM kb_role WHERE kb_id = :kb"),
    # audit_log 里这个库的历史**不删**。库没了但「谁上传过、谁删过文档」仍是
    # 需要留的证据。kb_id 列已改成可空，这些行会指向一个不存在的库，
    # 读审计时按 kb_id 关联知识库要允许关联不上。
    ("knowledge_base", "DELETE FROM knowledge_base WHERE id = :kb"),
)

# 删除前先数一遍，返回给调用方，便于审计和前端提示「删掉了多少」。
_COUNTS = (
    ("documents", "SELECT COUNT(*) FROM document WHERE kb_id = :kb"),
    ("chunks", "SELECT COUNT(*) FROM chunk WHERE kb_id = :kb"),
    ("sessions", "SELECT COUNT(*) FROM chat_session WHERE kb_id = :kb"),
    ("traces", "SELECT COUNT(*) FROM query_trace WHERE kb_id = :kb"),
)


def kb_counts(engine, kb_id) -> dict:
    """这个库里有多少东西。删之前给前端确认用。"""
    kb = _as_uuid(kb_id)
    with Session(engine) as session:
        return {
            name: int(session.execute(text(sql), {"kb": kb}).scalar() or 0)
            for name, sql in _COUNTS
        }


def delete_knowledge_base(engine, kb_id, user_id) -> dict:
    """物理删除一个库。返回删掉的数量。库不存在时抛 LookupError。"""
    kb = _as_uuid(kb_id)
    user = _as_uuid(user_id)

    session_maker = sessionmaker(bind=engine)
    with session_maker() as session:
        row = session.get(KnowledgeBase, kb)
        if row is None:
            raise LookupError("知识库不存在")

        counts = {
            name: int(session.execute(text(sql), {"kb": kb}).scalar() or 0)
            for name, sql in _COUNTS
        }
        name = row.name

        # 先记一条审计。它的 kb_id 写 None——库马上就不存在了，
        # 若写具体 id 会违反外键。这条记录只留「谁在什么时候删了哪个库」。
        session.add(AuditLog(
            kb_id=None,
            user_id=user,
            action="delete",
            object_type="knowledge_base",
            object_id=f"{name} ({kb})",
        ))
        session.flush()

        for _label, sql in _STEPS:
            if sql is None:
                continue
            session.execute(text(sql), {"kb": kb})

        session.commit()

    return {"name": name, "deleted": counts}


def _as_uuid(value) -> UUID:
    if isinstance(value, UUID):
        return value
    return UUID(str(value))
