"""CI 准备：起服务之前造好可预测的状态，打印要传给 smoke 的库 id。

做三件事：
1. 确认本地用户和默认知识库已存在（`open_product_storage` 会建）。
2. 往默认库里写一份和 `docs/操作说明.md` 示例一致的手册。
3. 等它入库完成，打印 `--kb` 要用的 id。

不调大模型：入库只用嵌入。嵌入在 CI 里用假实现（见 `.github/workflows/ci.yml`
里注入的 `EMBEDDING_MODE=local` + 预装的 tiny 模型），或整段跳过。
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import config  # noqa: E402
from db.models import AppUser, KnowledgeBase  # noqa: E402

BASE = os.getenv("SMOKE_BASE", "http://127.0.0.1:8000")
PASSWORD = os.getenv("LOCAL_PASSWORD") or ""

MANUAL_V1 = "第3章 休假\n\n3.1 年假\n\n员工每年年假为五天。".encode("utf-8")
NOTICE = "第1章 布告\n\n1.1 地点\n\n会议室位于二楼东侧。".encode("utf-8")


def default_kb_id() -> str:
    """找本地用户的默认知识库。和产品启动时创建的是同一个。"""
    engine = create_engine(config.database_url)
    try:
        with Session(engine) as session:
            user = session.scalar(select(AppUser).where(AppUser.name == "local"))
            if user is None:
                raise SystemExit("本地用户不存在，先让 API 启动一次")
            kb = session.scalar(
                select(KnowledgeBase).where(
                    KnowledgeBase.owner_id == user.id,
                    KnowledgeBase.name == "默认知识库",
                )
            )
            if kb is None:
                raise SystemExit("默认知识库不存在，先让 API 启动一次")
            return str(kb.id)
    finally:
        engine.dispose()


async def upload(client: httpx.AsyncClient, kb: str, name: str, data: bytes) -> None:
    resp = await client.post(
        f"{BASE}/api/knowledge-bases/{kb}/documents",
        files={"file": (name, data, "text/plain")},
    )
    resp.raise_for_status()


async def wait_ready(client: httpx.AsyncClient, kb: str, names: set[str], timeout: int = 240) -> bool:
    for _ in range(timeout // 3):
        await asyncio.sleep(3)
        docs = (await client.get(f"{BASE}/api/knowledge-bases/{kb}/documents")).json()
        states = {d["filename"]: d["status"] for d in docs}
        if all(states.get(name) in ("ready", "failed") for name in names):
            return all(states.get(name) == "ready" for name in names)
    return False


async def main() -> int:
    kb = default_kb_id()
    print(f"默认库 id: {kb}")

    async with httpx.AsyncClient(timeout=180) as client:
        resp = await client.post(f"{BASE}/api/login", json={"name": "local", "password": PASSWORD})
        if resp.status_code != 200:
            print(f"登录失败 status={resp.status_code}，检查 LOCAL_PASSWORD")
            return 1

        docs = (await client.get(f"{BASE}/api/knowledge-bases/{kb}/documents")).json()
        have = {d["filename"] for d in docs}

        todo = []
        if "员工手册.txt" not in have:
            todo.append(("员工手册.txt", MANUAL_V1))
        if "布告.txt" not in have:
            todo.append(("布告.txt", NOTICE))

        for name, data in todo:
            await upload(client, kb, name, data)
            print(f"已上传 {name}")

        if todo:
            names = {name for name, _ in todo}
            if not await wait_ready(client, kb, names):
                print("入库没有全部完成，检查 worker 和嵌入配置")
                docs = (await client.get(f"{BASE}/api/knowledge-bases/{kb}/documents")).json()
                print(json.dumps(docs, ensure_ascii=False, indent=2))
                return 1
            print("入库完成")

    # 输出给 shell 抓取
    print(f"SMOKE_KB={kb}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(asyncio.run(main()))
