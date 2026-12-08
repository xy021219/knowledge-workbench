"""
记忆模块（对话历史存储，支持多会话）

记忆与 RAG 的边界：
    - 记忆（本模块）：存的是"对话历史"（用户问过什么、Agent 答过什么）
    - RAG（tools.py / vector_store.py）：存的是"文档知识"（入库文档的向量切片）

两者数据结构、存储位置、用途完全不同，不要混淆。
产品路径的记忆在 PostgreSQL（rag/pg_memory.py）。本文件的 default_memory 仍返回 SQLite。

多会话设计：
    - 每个会话（Session）有独立 id、名称、消息列表
    - 用户可以在前端创建/切换/删除会话，选择查看不同的历史记录

MemoryStore 是抽象接口，换存储只需实现同一个接口：
    - SqliteMemoryStore：SQLite 关系型存储（默认，标准库 sqlite3，零依赖）
    - FileMemoryStore：JSON 文件存储（旧版，保留用于回退/兼容）
    - ChromaMemoryStore：ChromaDB 存储（适合已有向量库基础设施的场景）

历史压缩（SqliteMemoryStore 内置）：
    - 会话消息不再硬删，而是"压缩"：超出 keep 条数的早期消息会被
      汇总成一段摘要（通过 LLM 生成，配置见 config.summary），
      完整原文仍保留在 sqlite 的 raw_messages 表里。
    - 注入模型时用 get_context_messages()：摘要 + 最近 keep 条原文，
      既控制上下文长度，又不丢失早期信息。

用法（多会话）：
    memory = SqliteMemoryStore("./data/memory.db")
    sid = memory.create_session("面试准备")
    memory.add_message(sid, "user", "你好")
    sessions = memory.list_sessions()
    msgs = memory.get_session_messages(sid)

兼容旧接口（默认会话）：
    memory.add(role="user", content="...")
    memory.get_recent(limit=10)
"""

import json
import sqlite3
import threading
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional


def _now() -> str:
    return datetime.now().isoformat()


# ---------- 历史摘要压缩（LLM 辅助） ----------

# 摘要提示词。改成别的措辞时，把 `rag/prompt_versions.py` 的 `summary` 版本号加一，
# 并更新对应的指纹，否则哈希测试会失败。
SUMMARY_PROMPT = (
    "请把下面的对话历史压缩成一段简洁的中文摘要，"
    "保留关键事实、用户意图和已确认的信息，不要遗漏重要细节。\n\n"
    "{transcript}"
)


def summarize_messages(messages: List[Dict[str, Any]]) -> str:
    """把一批旧消息压缩成一段摘要（失败时退化为简单拼接）

    使用 config.summary 独立配置的压缩模型，与主 LLM 分离。
    模型不可用时降级为"用户问/答"摘要形式，保证功能不中断。
    """
    if not messages:
        return ""
    transcript = "\n".join(
        f"{'用户' if m.get('role') == 'user' else '助手'}: {m.get('content', '')}"
        for m in messages
    )
    try:
        from config import config
        if not config.summary.api_key or "your-api-key" in config.summary.api_key:
            raise ValueError("summary api_key 未配置")

        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=config.summary.model,
            api_key=config.summary.api_key,
            base_url=config.summary.base_url,
            temperature=0,
        )
        prompt = SUMMARY_PROMPT.format(transcript=transcript)
        summary = llm.invoke(prompt).content
        return (summary or "").strip()
    except Exception:
        # 摘要模型不可用：逐条截断后拼接，不把完整原文搬进摘要。
        # 旧消息里若夹着长段引用，完整拼接会让摘要变成一大段原文，
        # 那正是「摘要混进切片原文」的形态。这里只保留每条的头部。
        return _degraded_summary(messages)


def _degraded_summary(messages: List[Dict[str, Any]]) -> str:
    """模型不可用时的降级摘要：逐条截断，总长受上限约束。

    每条只留前 `summary_line_chars` 个字，超出加省略号；整段超过
    `summary_max_chars` 就停，后面那些不再写。长度上限只从 `config.py` 来。
    """
    from config import config

    per_line = max(int(getattr(config.agent, "summary_line_chars", 0) or 0), 0)
    total_limit = max(int(getattr(config.agent, "summary_max_chars", 0) or 0), 0)
    lines: List[str] = ["历史对话摘要："]
    used = len(lines[0])
    for item in messages or []:
        who = "用户" if item.get("role") == "user" else "助手"
        text = " ".join(str(item.get("content") or "").split())
        if per_line and len(text) > per_line:
            text = text[:per_line] + "…"
        line = f"{who}: {text}"
        if total_limit and used + len(line) > total_limit:
            # 装不下就停，不写半条。
            break
        lines.append(line)
        used += len(line)
    return "\n".join(lines)


def format_context_messages(history: List[Dict[str, Any]]) -> str:
    """把消息列表格式化成注入模型的纯文本上下文"""
    return "\n".join(
        f"{'用户' if m.get('role') == 'user' else '助手'}: {m.get('content', '')}"
        for m in history
    )


class MemoryStore(ABC):
    """记忆存储抽象接口"""

    # ---------- 会话级 API ----------
    @abstractmethod
    def create_session(self, name: str = "新对话") -> str:
        """创建新会话，返回会话 id"""

    @abstractmethod
    def list_sessions(self) -> List[Dict[str, Any]]:
        """列出所有会话（按更新时间倒序），每条含 id/name/count/updated_at"""

    @abstractmethod
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """获取会话信息，不存在返回 None"""

    @abstractmethod
    def get_session_messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """获取某会话的消息列表（按时间正序）"""

    @abstractmethod
    def add_message(self, session_id: str, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """向某会话添加一条消息，返回消息 id"""

    @abstractmethod
    def trim_session(self, session_id: str, keep: int = 10) -> None:
        """某会话只保留最近 keep 条消息"""

    @abstractmethod
    def get_context_messages(self, session_id: str, keep: int = 10) -> List[Dict[str, Any]]:
        """获取注入模型的上下文消息：摘要 + 最近 keep 条原文

        返回列表中第一条是 {"role": "system", "content": "<摘要>"}（无摘要时省略），
        后续为最近 keep 条原文（按时间正序）。
        """

    @abstractmethod
    def get_raw_messages(self, session_id: str) -> List[Dict[str, Any]]:
        """获取某会话的全部原始消息（含已压缩进摘要的早期消息，按时间正序）"""

    @abstractmethod
    def delete_session(self, session_id: str) -> None:
        """删除某会话"""

    @abstractmethod
    def rename_session(self, session_id: str, name: str) -> None:
        """重命名会话"""

    @abstractmethod
    def pin_session(self, session_id: str, pinned: bool = True) -> None:
        """置顶/取消置顶会话"""

    # ---------- 旧版兼容 API（默认会话） ----------
    @abstractmethod
    def add(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """添加一条对话记录（默认会话），返回消息 id"""

    @abstractmethod
    def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        """获取最近的对话记录（默认会话，按时间正序）"""

    @abstractmethod
    def trim(self, keep: int = 10) -> None:
        """默认会话只保留最近 keep 条"""

    @abstractmethod
    def clear(self) -> None:
        """清空所有记忆"""

    @abstractmethod
    def count(self) -> int:
        """返回默认会话消息条数"""


class SqliteMemoryStore(MemoryStore):
    """SQLite 关系型记忆存储（默认实现，标准库 sqlite3，零依赖）

    表结构：
        sessions       —— 会话元数据（id/name/pinned/created_at/updated_at/summary）
        messages       —— 会话消息（id/session_id/role/content/timestamp/metadata）
        raw_messages   —— 完整原文归档（被压缩进摘要的早期消息，仅用于审计/回看）

    压缩策略：
        - trim_session(sid, keep)：当消息数超过 keep 时，把最旧的 n 条压缩成
          一段摘要写入 sessions.summary，原文移入 raw_messages 归档。
        - get_context_messages(sid, keep)：返回 sessions.summary（如有）+ 最近 keep 条原文，
          供注入模型使用，控制上下文长度同时不丢早期信息。
    """

    DEFAULT_SESSION = "default"

    def __init__(self, path: str = "./data/memory.db"):
        self.path = path
        self._lock = threading.RLock()
        self._conn = None
        self._init_db()

    # ---------- 数据库底层 ----------

    def _connect(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        from pathlib import Path
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        return self._conn

    def _init_db(self):
        with self._lock:
            conn = self._connect()
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id          TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                pinned      INTEGER NOT NULL DEFAULT 0,
                summary     TEXT,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id          TEXT PRIMARY KEY,
                session_id  TEXT NOT NULL,
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                timestamp   TEXT NOT NULL,
                metadata    TEXT
            );
            CREATE TABLE IF NOT EXISTS raw_messages (
                id          TEXT PRIMARY KEY,
                session_id  TEXT NOT NULL,
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                timestamp   TEXT NOT NULL,
                metadata    TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_raw_session ON raw_messages(session_id, timestamp);
            """)
            conn.commit()
            self._migrate_from_json()

    def _migrate_from_json(self):
        """若存在旧版 memory.json 且 sqlite 为空，自动迁移一次"""
        from pathlib import Path
        json_path = Path(self.path).with_suffix(".json")
        if not json_path.exists():
            return
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return
        if not data or "sessions" not in data:
            return
        conn = self._connect()
        with self._lock:
            cur = conn.execute("SELECT COUNT(*) AS c FROM sessions")
            if cur.fetchone()["c"] > 0:
                return
            for sid, s in data.get("sessions", {}).items():
                name = s.get("name", "未命名")
                pinned = 1 if s.get("pinned") else 0
                created_at = s.get("created_at", _now())
                updated_at = s.get("updated_at", _now())
                conn.execute(
                    "INSERT OR IGNORE INTO sessions(id, name, pinned, summary, created_at, updated_at) "
                    "VALUES(?, ?, ?, NULL, ?, ?)",
                    (sid, name, pinned, created_at, updated_at),
                )
                for i, m in enumerate(s.get("messages", []), start=1):
                    mid = m.get("id") or f"{sid[:6]}_{i}"
                    conn.execute(
                        "INSERT OR IGNORE INTO messages(id, session_id, role, content, timestamp, metadata) "
                        "VALUES(?, ?, ?, ?, ?, ?)",
                        (
                            mid,
                            sid,
                            m.get("role", "user"),
                            m.get("content", ""),
                            m.get("timestamp", _now()),
                            json.dumps(m.get("metadata") or {}, ensure_ascii=False),
                        ),
                    )
            conn.commit()
            print(f"[memory] 已从 {json_path.name} 迁移历史到 {Path(self.path).name}")

    def _query(self, sql: str, params: tuple = ()) -> List[sqlite3.Row]:
        cur = self._conn.execute(sql, params)
        return cur.fetchall()

    def _row_to_session(self, r: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": r["id"],
            "name": r["name"],
            "count": r["count"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "pinned": bool(r["pinned"]),
            "summary": r["summary"] or "",
        }

    def _rows_to_messages(self, rows: List[sqlite3.Row]) -> List[Dict[str, Any]]:
        msgs = []
        for r in rows:
            try:
                metadata = json.loads(r["metadata"]) if r["metadata"] else {}
            except (json.JSONDecodeError, TypeError):
                metadata = {}
            msgs.append({
                "id": r["id"],
                "role": r["role"],
                "content": r["content"],
                "timestamp": r["timestamp"],
                "metadata": metadata,
            })
        return msgs

    # ---------- 会话级 API ----------

    def create_session(self, name: str = "新对话") -> str:
        with self._lock:
            sid = uuid.uuid4().hex[:12]
            now = _now()
            self._conn.execute(
                "INSERT INTO sessions(id, name, pinned, summary, created_at, updated_at) "
                "VALUES(?, ?, 0, NULL, ?, ?)",
                (sid, name, now, now),
            )
            self._conn.commit()
            return sid

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._query(
                "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS count "
                "FROM sessions s"
            )
            sessions = [self._row_to_session(r) for r in rows]
            # 置顶（pinned=True）排最前，同组内按 updated_at 倒序
            sessions.sort(key=lambda x: (x["pinned"], x["updated_at"]), reverse=True)
            return sessions

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rows = self._query(
                "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS count "
                "FROM sessions s WHERE s.id = ?",
                (session_id,),
            )
            if not rows:
                return None
            return self._row_to_session(rows[0])

    def get_session_messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._query(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp, id LIMIT ?",
                (session_id, max(limit, 0)),
            )
            return self._rows_to_messages(rows)

    def get_raw_messages(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._query(
                "SELECT * FROM ("
                "SELECT * FROM messages WHERE session_id = ? "
                "UNION ALL "
                "SELECT * FROM raw_messages WHERE session_id = ?"
                ") ORDER BY timestamp, id",
                (session_id, session_id),
            )
            return self._rows_to_messages(rows)

    def get_context_messages(self, session_id: str, keep: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._query(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp, id",
                (session_id,),
            )
            msgs = self._rows_to_messages(rows)
            # 只要会话存在摘要就注入（不依赖条数判断，压缩后消息数可能 <= keep）
            summary = None
            if keep > 0:
                s = self._query("SELECT summary FROM sessions WHERE id = ?", (session_id,))
                if s and s[0]["summary"]:
                    summary = s[0]["summary"]
            recent = msgs[-keep:] if keep > 0 else msgs
            ctx: List[Dict[str, Any]] = []
            if summary:
                ctx.append({"role": "system", "content": f"历史对话摘要：\n{summary}"})
            ctx.extend(recent)
            return ctx

    def add_message(self, session_id: str, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        with self._lock:
            now = _now()
            # 时间戳 + 递增序号生成消息 id，避免压缩/归档后计数重置导致 id 冲突
            base = int(datetime.now().timestamp() * 1000)
            n = 0
            while True:
                msg_id = f"{session_id[:6]}_{base}_{n}"
                try:
                    self._conn.execute(
                        "INSERT INTO messages(id, session_id, role, content, timestamp, metadata) "
                        "VALUES(?, ?, ?, ?, ?, ?)",
                        (
                            msg_id,
                            session_id,
                            role,
                            content,
                            now,
                            json.dumps(metadata or {}, ensure_ascii=False),
                        ),
                    )
                    break
                except sqlite3.IntegrityError:
                    n += 1  # 同毫秒重复插入时递增序号重试
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
            self._conn.commit()
            return msg_id

    def trim_session(self, session_id: str, keep: int = 10) -> None:
        """只保留最近 keep 条消息，更早的压缩成摘要并归档原文"""
        if keep <= 0:
            return
        with self._lock:
            rows = self._query(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp, id",
                (session_id,),
            )
            msgs = self._rows_to_messages(rows)
            if len(msgs) <= keep:
                return
            old_msgs = msgs[:-keep]
            now = _now()

            # 1. 生成摘要（新摘要 = 旧摘要 + 本次压缩掉的旧消息）
            summary = ""
            s = self._query("SELECT summary FROM sessions WHERE id = ?", (session_id,))
            if s and s[0]["summary"]:
                summary = s[0]["summary"]
            to_summarize = (
                [{"role": "system", "content": f"历史摘要：\n{summary}"}] if summary else []
            ) + old_msgs
            new_summary = summarize_messages(to_summarize)

            # 2. 原文移入 raw_messages 归档（保留完整历史）
            for m in old_msgs:
                self._conn.execute(
                    "INSERT OR IGNORE INTO raw_messages(id, session_id, role, content, timestamp, metadata) "
                    "VALUES(?, ?, ?, ?, ?, ?)",
                    (
                        m["id"],
                        session_id,
                        m["role"],
                        m["content"],
                        m["timestamp"],
                        json.dumps(m.get("metadata") or {}, ensure_ascii=False),
                    ),
                )

            # 3. 删除压缩掉的原文，更新摘要与时间戳
            old_ids = [m["id"] for m in old_msgs]
            self._conn.executemany(
                "DELETE FROM messages WHERE id = ?", [(i,) for i in old_ids]
            )
            self._conn.execute(
                "UPDATE sessions SET summary = ?, updated_at = ? WHERE id = ?",
                (new_summary, now, session_id),
            )
            self._conn.commit()

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            if session_id == self.DEFAULT_SESSION:
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                self._conn.execute(
                    "DELETE FROM raw_messages WHERE session_id = ?", (session_id,)
                )
                self._conn.execute(
                    "UPDATE sessions SET summary = NULL, updated_at = ? WHERE id = ?",
                    (_now(), session_id),
                )
            else:
                self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
                self._conn.execute("DELETE FROM raw_messages WHERE session_id = ?", (session_id,))
            self._conn.commit()

    def rename_session(self, session_id: str, name: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET name = ?, updated_at = ? WHERE id = ?",
                (name, _now(), session_id),
            )
            self._conn.commit()

    def pin_session(self, session_id: str, pinned: bool = True) -> None:
        """置顶/取消置顶会话"""
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET pinned = ?, updated_at = ? WHERE id = ?",
                (1 if pinned else 0, _now(), session_id),
            )
            self._conn.commit()

    # ---------- 旧版兼容 API（默认会话） ----------

    def add(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        return self.add_message(self.DEFAULT_SESSION, role, content, metadata)

    def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        return self.get_session_messages(self.DEFAULT_SESSION, limit)

    def trim(self, keep: int = 10) -> None:
        self.trim_session(self.DEFAULT_SESSION, keep)

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM messages")
            self._conn.execute("DELETE FROM raw_messages")
            self._conn.execute("UPDATE sessions SET summary = NULL, updated_at = ?", (_now(),))
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            rows = self._query(
                "SELECT COUNT(*) AS c FROM messages WHERE session_id = ?",
                (self.DEFAULT_SESSION,),
            )
            return rows[0]["c"]


class FileMemoryStore(MemoryStore):
    """JSON 文件记忆存储（默认实现，零依赖，支持多会话）"""

    DEFAULT_SESSION = "default"

    def __init__(self, path: str = "./data/memory.json"):
        self.path = path
        self._lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self):
        from pathlib import Path
        p = Path(self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            self._save_raw({
                "sessions": {
                    self.DEFAULT_SESSION: {
                        "name": "默认对话",
                        "messages": [],
                        "created_at": _now(),
                        "updated_at": _now(),
                    }
                }
            })

    def _load_raw(self) -> Dict[str, Any]:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            data = {}
        # 兼容旧格式 {messages: [...]} -> 迁移到默认会话
        if "messages" in data and "sessions" not in data:
            data = {
                "sessions": {
                    self.DEFAULT_SESSION: {
                        "name": "默认对话",
                        "messages": data.get("messages", []),
                        "created_at": _now(),
                        "updated_at": _now(),
                    }
                }
            }
        if "sessions" not in data:
            data["sessions"] = {}
        if self.DEFAULT_SESSION not in data["sessions"]:
            data["sessions"][self.DEFAULT_SESSION] = {
                "name": "默认对话",
                "messages": [],
                "created_at": _now(),
                "updated_at": _now(),
            }
        return data

    def _save_raw(self, data: Dict[str, Any]):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _touch(self, session: Dict[str, Any]):
        session["updated_at"] = _now()

    # ---------- 会话级 API ----------

    def create_session(self, name: str = "新对话") -> str:
        with self._lock:
            data = self._load_raw()
            sid = uuid.uuid4().hex[:12]
            data["sessions"][sid] = {
                "name": name,
                "messages": [],
                "created_at": _now(),
                "updated_at": _now(),
                "pinned": False,
            }
            self._save_raw(data)
            return sid

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            data = self._load_raw()
            sessions = []
            for sid, s in data["sessions"].items():
                sessions.append({
                    "id": sid,
                    "name": s.get("name", "未命名"),
                    "count": len(s.get("messages", [])),
                    "created_at": s.get("created_at", ""),
                    "updated_at": s.get("updated_at", ""),
                    "pinned": s.get("pinned", False),
                })
            # 置顶优先，再按更新时间倒序
            sessions.sort(key=lambda x: (not x["pinned"], x["updated_at"]), reverse=False)
            sessions.sort(key=lambda x: (x["pinned"], x["updated_at"]), reverse=True)
            return sessions

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            data = self._load_raw()
            s = data["sessions"].get(session_id)
            if not s:
                return None
            return {
                "id": session_id,
                "name": s.get("name", "未命名"),
                "count": len(s.get("messages", [])),
                "created_at": s.get("created_at", ""),
                "updated_at": s.get("updated_at", ""),
                "pinned": s.get("pinned", False),
            }

    def get_session_messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            data = self._load_raw()
            s = data["sessions"].get(session_id)
            if not s:
                return []
            msgs = s.get("messages", [])
            return msgs[-limit:] if limit > 0 else msgs

    def add_message(self, session_id: str, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        with self._lock:
            data = self._load_raw()
            s = data["sessions"].get(session_id)
            if not s:
                s = data["sessions"].setdefault(session_id, {
                    "name": "新对话",
                    "messages": [],
                    "created_at": _now(),
                    "updated_at": _now(),
                })
            msgs = s.setdefault("messages", [])
            msg_id = f"{session_id[:6]}_{len(msgs) + 1}"
            msgs.append({
                "id": msg_id,
                "role": role,
                "content": content,
                "timestamp": _now(),
                "metadata": metadata or {},
            })
            self._touch(s)
            self._save_raw(data)
            return msg_id

    def trim_session(self, session_id: str, keep: int = 10) -> None:
        with self._lock:
            data = self._load_raw()
            s = data["sessions"].get(session_id)
            if not s:
                return
            msgs = s.setdefault("messages", [])
            if len(msgs) > keep:
                s["messages"] = msgs[-keep:]
                self._touch(s)
                self._save_raw(data)

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            if session_id == self.DEFAULT_SESSION:
                data = self._load_raw()
                s = data["sessions"].get(self.DEFAULT_SESSION)
                if s:
                    s["messages"] = []
                    self._touch(s)
                    self._save_raw(data)
                return
            data = self._load_raw()
            if session_id in data["sessions"]:
                del data["sessions"][session_id]
                self._save_raw(data)

    def rename_session(self, session_id: str, name: str) -> None:
        with self._lock:
            data = self._load_raw()
            s = data["sessions"].get(session_id)
            if s:
                s["name"] = name
                self._touch(s)
                self._save_raw(data)

    def pin_session(self, session_id: str, pinned: bool = True) -> None:
        """置顶/取消置顶会话"""
        with self._lock:
            data = self._load_raw()
            s = data["sessions"].get(session_id)
            if s:
                s["pinned"] = pinned
                self._touch(s)
                self._save_raw(data)

    # ---------- 旧版兼容 API（默认会话） ----------

    def add(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        return self.add_message(self.DEFAULT_SESSION, role, content, metadata)

    def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        return self.get_session_messages(self.DEFAULT_SESSION, limit)

    def trim(self, keep: int = 10) -> None:
        self.trim_session(self.DEFAULT_SESSION, keep)

    def clear(self) -> None:
        with self._lock:
            data = self._load_raw()
            for sid, s in data["sessions"].items():
                s["messages"] = []
                self._touch(s)
            self._save_raw(data)

    def count(self) -> int:
        with self._lock:
            data = self._load_raw()
            return len(data["sessions"].get(self.DEFAULT_SESSION, {}).get("messages", []))


class ChromaMemoryStore(MemoryStore):
    """ChromaDB 记忆存储（可换数据库的场景）

    用 ChromaDB 存对话历史，与向量库共用基础设施。
    会话信息通过 metadata 里的 session_id 区分，会话元数据存 json。
    """
    COLLECTION_NAME = "chat_memory"
    DEFAULT_SESSION = "default"

    def __init__(self, path: str = "./data/vector_db", embedding_fn=None):
        import chromadb
        from chromadb.config import Settings
        self._client = chromadb.PersistentClient(
            path=path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedding_fn = embedding_fn
        # 会话元数据（id -> 名称/时间）单独存 json，避免混入向量库
        self._meta_path = path.rstrip("\\/") + "_sessions.json"
        self._meta_lock = threading.Lock()
        self._ensure_meta()

    def _ensure_meta(self):
        from pathlib import Path
        p = Path(self._meta_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"sessions": {}}, f, ensure_ascii=False)

    def _load_meta(self) -> Dict[str, Any]:
        try:
            with open(self._meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {"sessions": {}}

    def _save_meta(self, meta: Dict[str, Any]):
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    # ---------- 会话级 API ----------

    def create_session(self, name: str = "新对话") -> str:
        with self._meta_lock:
            sid = uuid.uuid4().hex[:12]
            meta = self._load_meta()
            meta["sessions"][sid] = {
                "name": name,
                "created_at": _now(),
                "updated_at": _now(),
            }
            self._save_meta(meta)
            return sid

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._meta_lock:
            meta = self._load_meta()
            sessions = []
            for sid, s in meta["sessions"].items():
                msgs = self._collection.get(
                    where={"session_id": sid},
                    include=[],
                )
                sessions.append({
                    "id": sid,
                    "name": s.get("name", "未命名"),
                    "count": len(msgs.get("ids", [])),
                    "created_at": s.get("created_at", ""),
                    "updated_at": s.get("updated_at", ""),
                })
            sessions.sort(key=lambda x: x["updated_at"], reverse=True)
            return sessions

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._meta_lock:
            meta = self._load_meta()
            s = meta["sessions"].get(session_id)
            if not s:
                return None
            return {
                "id": session_id,
                "name": s.get("name", "未命名"),
                "count": 0,
                "created_at": s.get("created_at", ""),
                "updated_at": s.get("updated_at", ""),
            }

    def get_session_messages(self, session_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        data = self._collection.get(
            where={"session_id": session_id},
            include=["documents", "metadatas"],
        )
        ids = data.get("ids", [])
        docs = data.get("documents", [])
        metas = data.get("metadatas", [])
        msgs = []
        for i, doc in enumerate(docs):
            meta = metas[i] or {} if i < len(metas) else {}
            msgs.append({
                "id": ids[i] if i < len(ids) else "",
                "role": meta.get("role", "user"),
                "content": doc,
                "timestamp": meta.get("timestamp", ""),
                "metadata": {k: v for k, v in meta.items() if k not in ("role", "session_id", "timestamp")},
            })
        msgs.sort(key=lambda m: m.get("timestamp", ""))
        return msgs[-limit:] if limit > 0 else msgs

    def add_message(self, session_id: str, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        count = self._collection.count()
        msg_id = f"{session_id[:6]}_{count + 1}"
        meta = {
            "role": role,
            "session_id": session_id,
            "timestamp": _now(),
            **(metadata or {}),
        }
        if self._embedding_fn:
            embedding = self._embedding_fn.embed_query(content)
            self._collection.add(
                ids=[msg_id],
                documents=[content],
                metadatas=[meta],
                embeddings=[embedding],
            )
        else:
            self._collection.add(
                ids=[msg_id],
                documents=[content],
                metadatas=[meta],
            )
        with self._meta_lock:
            m = self._load_meta()
            if session_id in m["sessions"]:
                m["sessions"][session_id]["updated_at"] = _now()
                self._save_meta(m)
        return msg_id

    def trim_session(self, session_id: str, keep: int = 10) -> None:
        data = self._collection.get(
            where={"session_id": session_id},
            include=["metadatas"],
        )
        ids = data.get("ids", [])
        metas = data.get("metadatas", [])
        if len(ids) > keep:
            paired = sorted(zip(ids, metas), key=lambda p: (p[1] or {}).get("timestamp", ""))
            drop_ids = [p[0] for p in paired[:-keep]]
            if drop_ids:
                self._collection.delete(ids=drop_ids)

    def delete_session(self, session_id: str) -> None:
        data = self._collection.get(where={"session_id": session_id}, include=[])
        ids = data.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
        with self._meta_lock:
            m = self._load_meta()
            if session_id in m["sessions"]:
                del m["sessions"][session_id]
                self._save_meta(m)

    def rename_session(self, session_id: str, name: str) -> None:
        with self._meta_lock:
            m = self._load_meta()
            if session_id in m["sessions"]:
                m["sessions"][session_id]["name"] = name
                m["sessions"][session_id]["updated_at"] = _now()
                self._save_meta(m)

    def pin_session(self, session_id: str, pinned: bool = True) -> None:
        """置顶/取消置顶会话"""
        with self._meta_lock:
            m = self._load_meta()
            if session_id in m["sessions"]:
                m["sessions"][session_id]["pinned"] = pinned
                m["sessions"][session_id]["updated_at"] = _now()
                self._save_meta(m)

    # ---------- 旧版兼容 API（默认会话） ----------

    def add(self, role: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        return self.add_message(self.DEFAULT_SESSION, role, content, metadata)

    def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        return self.get_session_messages(self.DEFAULT_SESSION, limit)

    def trim(self, keep: int = 10) -> None:
        self.trim_session(self.DEFAULT_SESSION, keep)

    def clear(self) -> None:
        data = self._collection.get(include=[])
        ids = data.get("ids", [])
        if ids:
            self._collection.delete(ids=ids)
        with self._meta_lock:
            self._save_meta({"sessions": {}})

    def count(self) -> int:
        data = self._collection.get(
            where={"session_id": self.DEFAULT_SESSION},
            include=[],
        )
        return len(data.get("ids", []))


# 默认使用 SQLite 存储（标准库 sqlite3，零依赖）
def default_memory(path: str = "./data/memory.db") -> MemoryStore:
    return SqliteMemoryStore(path)
