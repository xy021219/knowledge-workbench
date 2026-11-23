"""PostgreSQL 上的会话记忆。

产品路径用这张表里的会话、消息和摘要。SQLite 实现留在 memory.py，
测试和回退仍可以指向本地文件。这里没有原文归档表，压缩时早期消息
进入摘要后从 chat_message 删除。
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from db.models import ChatMessage, ChatSession, ChatSummary
from rag.memory import MemoryStore, summarize_messages


def _as_uuid(value) -> UUID:
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


def _iso(value: datetime | None) -> str:
    if value is None:
        return ""
    return value.isoformat()


class PgMemoryStore(MemoryStore):
    DEFAULT_SESSION_NAME = "默认对话"

    def __init__(self, kb_id, user_id, engine):
        self.kb_id = _as_uuid(kb_id)
        self.user_id = _as_uuid(user_id)
        self.engine = engine
        self._sessions = sessionmaker(bind=engine)
        self._default_id: str | None = None

    def create_session(self, name: str = "新对话") -> str:
        with self._sessions() as session:
            row = ChatSession(
                kb_id=self.kb_id,
                user_id=self.user_id,
                name=(name or "新对话")[:200],
            )
            session.add(row)
            session.commit()
            return str(row.id)

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._sessions() as session:
            rows = session.execute(
                select(ChatSession, func.count(ChatMessage.id))
                .outerjoin(ChatMessage, ChatMessage.session_id == ChatSession.id)
                .where(
                    ChatSession.kb_id == self.kb_id,
                    ChatSession.user_id == self.user_id,
                )
                .group_by(ChatSession.id)
            ).all()
            summaries = dict(session.execute(
                select(ChatSummary.session_id, ChatSummary.content)
                .join(ChatSession, ChatSession.id == ChatSummary.session_id)
                .where(
                    ChatSession.kb_id == self.kb_id,
                    ChatSession.user_id == self.user_id,
                )
            ).all())
        items = []
        for row, count in rows:
            items.append({
                "id": str(row.id),
                "name": row.name,
                "count": int(count),
                "created_at": _iso(row.created_at),
                "updated_at": _iso(row.updated_at),
                "pinned": bool(row.pinned),
                "summary": summaries.get(row.id, "") or "",
            })
        items.sort(key=lambda item: (item["pinned"], item["updated_at"]), reverse=True)
        return items

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        for item in self.list_sessions():
            if item["id"] == str(session_id):
                return item
        return None

    def get_session_messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        sid = self._parse_id(session_id)
        if sid is None:
            return []
        with self._sessions() as session:
            if not self._owns(session, sid):
                return []
            rows = session.scalars(
                select(ChatMessage)
                .where(ChatMessage.session_id == sid)
                .order_by(ChatMessage.created_at, ChatMessage.id)
                .limit(max(limit, 0))
            ).all()
        return [_message_dict(row) for row in rows]

    def add_message(self, session_id: str, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        del metadata
        sid = self._parse_id(session_id)
        if sid is None:
            raise ValueError("会话不存在")
        with self._sessions() as session:
            if not self._owns(session, sid):
                raise ValueError("会话不存在")
            message = ChatMessage(session_id=sid, role=role[:16], content=content)
            session.add(message)
            chat = session.get(ChatSession, sid)
            chat.updated_at = datetime.now(timezone.utc)
            session.commit()
            return str(message.id)

    def trim_session(self, session_id: str, keep: int = 10) -> None:
        if keep <= 0:
            return
        sid = self._parse_id(session_id)
        if sid is None:
            return
        with self._sessions() as session:
            if not self._owns(session, sid):
                return
            rows = session.scalars(
                select(ChatMessage)
                .where(ChatMessage.session_id == sid)
                .order_by(ChatMessage.created_at, ChatMessage.id)
            ).all()
            if len(rows) <= keep:
                return
            old = rows[:-keep]
            previous = session.get(ChatSummary, sid)
            seed = []
            if previous and previous.content:
                seed.append({"role": "system", "content": f"历史摘要：\n{previous.content}"})
            seed.extend(_message_dict(row) for row in old)
            summary = ChatSummary(
                session_id=sid,
                content=summarize_messages(seed),
                updated_at=datetime.now(timezone.utc),
            )
            session.merge(summary)
            for row in old:
                session.delete(row)
            session.commit()

    def get_context_messages(self, session_id: str, keep: int = 10) -> List[Dict[str, Any]]:
        sid = self._parse_id(session_id)
        if sid is None:
            return []
        with self._sessions() as session:
            if not self._owns(session, sid):
                return []
            rows = session.scalars(
                select(ChatMessage)
                .where(ChatMessage.session_id == sid)
                .order_by(ChatMessage.created_at, ChatMessage.id)
            ).all()
            summary = session.get(ChatSummary, sid)
        recent = [_message_dict(row) for row in rows]
        if keep > 0:
            recent = recent[-keep:]
        context: List[Dict[str, Any]] = []
        if summary and summary.content and keep > 0:
            context.append({"role": "system", "content": f"历史对话摘要：\n{summary.content}"})
        context.extend(recent)
        return context

    def get_raw_messages(self, session_id: str) -> List[Dict[str, Any]]:
        return self.get_session_messages(session_id, limit=100000)

    def delete_session(self, session_id: str) -> None:
        sid = self._parse_id(session_id)
        if sid is None:
            return
        with self._sessions() as session:
            row = session.get(ChatSession, sid)
            if row is None or row.kb_id != self.kb_id or row.user_id != self.user_id:
                return
            session.delete(row)
            session.commit()
        if self._default_id == str(sid):
            self._default_id = None

    def rename_session(self, session_id: str, name: str) -> None:
        self._touch(session_id, name=(name or "未命名")[:200])

    def pin_session(self, session_id: str, pinned: bool = True) -> None:
        self._touch(session_id, pinned=pinned)

    def add(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        return self.add_message(self._default_session(), role, content, metadata)

    def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        return self.get_session_messages(self._default_session(), limit)

    def trim(self, keep: int = 10) -> None:
        self.trim_session(self._default_session(), keep)

    def clear(self) -> None:
        with self._sessions() as session:
            rows = session.scalars(
                select(ChatSession).where(
                    ChatSession.kb_id == self.kb_id,
                    ChatSession.user_id == self.user_id,
                )
            ).all()
            for row in rows:
                session.delete(row)
            session.commit()
        self._default_id = None

    def count(self) -> int:
        sid = self._parse_id(self._default_session())
        with self._sessions() as session:
            return int(session.scalar(
                select(func.count()).select_from(ChatMessage).where(ChatMessage.session_id == sid)
            ) or 0)

    def _default_session(self) -> str:
        if self._default_id and self.get_session(self._default_id):
            return self._default_id
        for item in self.list_sessions():
            if item["name"] == self.DEFAULT_SESSION_NAME:
                self._default_id = item["id"]
                return self._default_id
        self._default_id = self.create_session(self.DEFAULT_SESSION_NAME)
        return self._default_id

    def _touch(self, session_id: str, **values) -> None:
        sid = self._parse_id(session_id)
        if sid is None:
            return
        with self._sessions() as session:
            row = session.get(ChatSession, sid)
            if row is None or row.kb_id != self.kb_id or row.user_id != self.user_id:
                return
            for key, value in values.items():
                setattr(row, key, value)
            row.updated_at = datetime.now(timezone.utc)
            session.commit()

    def _owns(self, session, sid: UUID) -> bool:
        row = session.get(ChatSession, sid)
        return row is not None and row.kb_id == self.kb_id and row.user_id == self.user_id

    @staticmethod
    def _parse_id(session_id: str) -> UUID | None:
        try:
            return _as_uuid(session_id)
        except ValueError:
            return None


def _message_dict(row: ChatMessage) -> Dict[str, Any]:
    return {
        "id": str(row.id),
        "role": row.role,
        "content": row.content,
        "timestamp": _iso(row.created_at),
        "metadata": {},
    }
