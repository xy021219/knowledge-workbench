"""
记忆模块测试脚本（SQLite 存储 + 摘要压缩 + JSON 迁移）

不需要 LLM API Key：摘要模型不可用时自动退化为拼接模式，仍可验证
压缩/归档/上下文组装等核心行为。

运行方式：
    python test_memory.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rag import SqliteMemoryStore, FileMemoryStore, default_memory


def separator(title):
    print(f"\n{'=' * 50}")
    print(f"  {title}")
    print(f"{'=' * 50}")


def test_basic_crud():
    """测试基本的会话/消息 CRUD"""
    separator("测试 1: 基本 CRUD")

    store = SqliteMemoryStore(Path(tempfile.mkdtemp()) / "t.db")
    sid = store.create_session("面试准备")
    print(f"  创建会话: {sid}")

    store.add_message(sid, "user", "你好")
    store.add_message(sid, "assistant", "你好，我是智能助手")
    store.rename_session(sid, "面试知识")
    store.pin_session(sid, True)

    s = store.get_session(sid)
    print(f"  会话信息: {s}")
    assert s is not None
    assert s["name"] == "面试知识"
    assert s["pinned"] is True
    assert s["count"] == 2

    msgs = store.get_session_messages(sid)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "你好"
    print("  [PASS] 基本 CRUD 通过")

    # 清理
    store.delete_session(sid)
    assert store.get_session(sid) is None
    print("  [PASS] 删除会话通过")


def test_trim_and_summary():
    """测试压缩：超出 keep 的消息进入摘要 + 原文归档"""
    separator("测试 2: 摘要压缩与原文归档")

    store = SqliteMemoryStore(Path(tempfile.mkdtemp()) / "t.db")
    sid = store.create_session("压缩测试")
    for i in range(1, 8):
        store.add_message(sid, "user" if i % 2 else "assistant", f"消息{i}")

    # 触发压缩，只保留最近 5 条
    store.trim_session(sid, keep=5)
    msgs = store.get_session_messages(sid)
    print(f"  压缩后保留 {len(msgs)} 条: {[m['content'] for m in msgs]}")
    assert len(msgs) == 5
    assert msgs[0]["content"] == "消息3", "应保留最近的 5 条"

    # 摘要已生成（无 API Key 时退化为拼接）
    s = store.get_session(sid)
    print(f"  摘要: {s['summary'][:80]}...")
    assert s["summary"], "应有摘要"

    # 原文完整归档在 raw_messages
    raw = store.get_raw_messages(sid)
    print(f"  归档原文 {len(raw)} 条（含最近保留的）")
    assert len(raw) == 7, "原始消息一条都不应丢失"

    # 上下文 = 摘要 + 最近 5 条原文
    ctx = store.get_context_messages(sid, keep=5)
    print(f"  上下文 {len(ctx)} 条，首条 role={ctx[0]['role']}")
    assert ctx[0]["role"] == "system", "上下文首条应为摘要"
    assert ctx[0]["content"].startswith("历史对话摘要")
    assert len(ctx) == 6, "摘要 + 5 条原文"

    # 再次压缩：旧摘要应被继承合并
    store.add_message(sid, "user", "消息8")
    store.add_message(sid, "assistant", "消息9")
    store.trim_session(sid, keep=5)
    s2 = store.get_session(sid)
    assert s2["summary"], "二次压缩后摘要应继承旧摘要"
    assert "历史对话摘要" in s2["summary"] or "消息1" in s2["summary"], "摘要应包含早期内容"
    raw2 = store.get_raw_messages(sid)
    assert len(raw2) == 9, "二次压缩后原文仍应完整"
    print("  [PASS] 摘要压缩与原文归档通过")


def test_clear_and_count():
    """测试清空与计数"""
    separator("测试 3: 清空与计数")

    store = SqliteMemoryStore(Path(tempfile.mkdtemp()) / "t.db")
    store.add("user", "旧版接口测试")
    store.add("assistant", "回复")
    assert store.count() == 2
    assert len(store.get_recent(10)) == 2

    store.trim(keep=1)
    assert store.count() == 1
    assert store.get_recent(1)[0]["content"] == "回复"

    store.clear()
    assert store.count() == 0
    assert store.list_sessions() == []
    print("  [PASS] 清空与计数通过")


def test_migration_from_json():
    """测试旧版 memory.json 自动迁移到 sqlite"""
    separator("测试 4: JSON 迁移")

    tmp = Path(tempfile.mkdtemp())
    json_path = tmp / "memory.json"
    data = {
        "sessions": {
            "abc123": {
                "name": "旧会话",
                "pinned": True,
                "messages": [
                    {"id": "abc123_1", "role": "user", "content": "老问题", "timestamp": "2026-01-01T10:00:00"},
                    {"id": "abc123_2", "role": "assistant", "content": "老答案", "timestamp": "2026-01-01T10:00:01"},
                ],
            }
        }
    }
    json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    # default_memory 指向 .db 文件，自动迁移同目录 .json
    store = default_memory(str(tmp / "memory.db"))
    assert store.get_session("abc123") is not None, "迁移后会话应存在"
    assert store.get_session("abc123")["pinned"] is True
    msgs = store.get_session_messages("abc123")
    assert len(msgs) == 2
    assert msgs[0]["content"] == "老问题"
    print("  [PASS] JSON 迁移通过")


def test_session_list_sorting():
    """测试会话列表排序（置顶优先 + 时间倒序）"""
    separator("测试 5: 会话列表排序")

    store = SqliteMemoryStore(Path(tempfile.mkdtemp()) / "t.db")
    a = store.create_session("A")
    b = store.create_session("B")
    store.pin_session(b, True)

    sessions = store.list_sessions()
    print(f"  列表: {[(s['name'], s['pinned']) for s in sessions]}")
    assert sessions[0]["pinned"] is True, "置顶会话应排最前"
    assert sessions[0]["id"] == b
    assert sessions[1]["id"] == a
    print("  [PASS] 会话排序通过")


def main():
    print("\n" + "=" * 50)
    print("  记忆模块测试（SQLite 存储 + 摘要压缩）")
    print("=" * 50)
    try:
        test_basic_crud()
        test_trim_and_summary()
        test_clear_and_count()
        test_migration_from_json()
        test_session_list_sorting()
        separator("测试总结")
        print("  所有测试通过！")
    except Exception as e:
        print(f"\n  [FAIL] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
