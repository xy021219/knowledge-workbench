"""按 `docs/操作说明.md` 的功能清单做一轮端到端验证。

只验能通过 HTTP 接口观察到的东西（页面上的文案不在此处，另在浏览器里看）。
每一项打印「通过 / 不通过 / 跳过」和一句依据。

用法：
    # 本地：对着正在跑的服务跑全量（含真实模型调用）
    .venv/Scripts/python.exe -m bench.smoke

    # CI：指定地址和库，跳过需要真实模型的项
    .venv/Scripts/python.exe -m bench.smoke --base http://127.0.0.1:8000 \
        --kb <id> --no-model

`--no-model` 会跳过所有会调用大模型的项（提问、追问、对照、按新版）。
CI 没有真实密钥时用它，剩下的项覆盖接口、权限、版本、标签、对比和会话管理。
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

# 默认值给本地用；CI 通过参数覆盖。
BASE = "http://127.0.0.1:8000"
KB = "73fab363-768d-4801-92c5-04c5f7599fe0"  # 阶段6整测
USER_NAME = "local"
PASSWORD = os.getenv("LOCAL_PASSWORD") or ""
SKIP_MODEL = False

results: list[tuple[str, str, str]] = []


def record(name: str, ok: bool | None, note: str) -> None:
    label = "跳过" if ok is None else ("通过" if ok else "不通过")
    results.append((name, label, note))
    mark = {"通过": "OK  ", "不通过": "FAIL", "跳过": "SKIP"}[label]
    print(f"[{mark}] {name} — {note}")


def need_model(name: str, note: str = "需要真实模型，CI 跳过") -> bool:
    """会调用大模型的项在 --no-model 下记跳过并返回 True（调用方据此 return）。"""
    if SKIP_MODEL:
        record(name, None, note)
        return True
    return False


async def ask(client, kb, sid, query, *, document=None, tag=None):
    body = {"query": query}
    if document:
        body["document"] = document
    if tag:
        body["tag"] = tag
    answer, notice, pending, not_found = "", "", False, False
    async with client.stream(
        "POST", f"{BASE}/api/knowledge-bases/{kb}/sessions/{sid}/messages",
        json=body, timeout=200,
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            try:
                item = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if item.get("answer"):
                answer = item["answer"]
            if item.get("notice"):
                notice = item["notice"]
            if item.get("pending"):
                pending = True
            if item.get("not_found"):
                not_found = True
            if item.get("done"):
                break
    return {"answer": answer, "notice": notice, "pending": pending, "not_found": not_found}


async def main() -> int:
    global BASE, KB, USER_NAME, PASSWORD, SKIP_MODEL

    parser = argparse.ArgumentParser(description="按操作说明做功能回归")
    parser.add_argument("--base", default=BASE, help="服务地址，默认 http://127.0.0.1:8000")
    parser.add_argument("--kb", default=KB, help="知识库 id；CI 用新建的空库")
    parser.add_argument("--user", default=USER_NAME, help="登录账号")
    parser.add_argument("--password", default=None, help="登录密码，默认读 .env 的 LOCAL_PASSWORD")
    parser.add_argument(
        "--no-model", action="store_true",
        help="跳过所有会调用大模型的项。CI 没有真实密钥时用。",
    )
    args = parser.parse_args()

    BASE = args.base.rstrip("/")
    KB = args.kb
    USER_NAME = args.user
    PASSWORD = args.password if args.password is not None else PASSWORD
    SKIP_MODEL = args.no_model

    async with httpx.AsyncClient() as client:
        # ---------------- 登录与库
        resp = await client.post(f"{BASE}/api/login", json={"name": USER_NAME, "password": PASSWORD})
        record("登录", resp.status_code == 200, f"status={resp.status_code}")
        if resp.status_code != 200:
            print("登录失败，后面的项全部跳过。检查账号密码，或 CI 里是否先建了本地用户。")
            return 1

        me = (await client.get(f"{BASE}/api/me")).json()
        record("当前账号", me.get("name") == USER_NAME, f"name={me.get('name')}")

        bases = (await client.get(f"{BASE}/api/knowledge-bases")).json()
        record("知识库列表", any(b["id"] == KB for b in bases), f"{len(bases)} 个库")
        mine = next((b for b in bases if b["id"] == KB), None)
        if mine is None:
            print(f"库 {KB} 不在可访问列表里，后面的项全部跳过。")
            record("库内角色", False, "库不可见")
            return 1
        record("库内角色", bool(mine.get("role")), f"role={mine.get('role')}")

        # ---------------- 文档与版本
        docs = (await client.get(f"{BASE}/api/knowledge-bases/{KB}/documents")).json()
        names = [d["filename"] for d in docs]
        record("文档列表", bool(docs), f"{len(docs)} 份：{names}")
        record(
            "文档都是已入库状态",
            all(d.get("status") == "ready" for d in docs),
            f"状态={[d.get('status') for d in docs]}",
        )

        if "员工手册.txt" in names:
            versions = (await client.get(
                f"{BASE}/api/knowledge-bases/{KB}/documents/员工手册.txt/versions"
            )).json()
            current = [v for v in versions if v["is_current"]]
            record(
                "版本列表与当前版",
                bool(versions) and len(current) == 1,
                f"{len(versions)} 个版本，当前版 {current[0]['version_no'] if current else '无'}",
            )

        # ---------------- 会话与普通问答
        sid = (await client.post(
            f"{BASE}/api/knowledge-bases/{KB}/sessions", json={"name": "功能验证"},
        )).json()["id"]

        first = await ask(client, KB, sid, "年假有几天") if not SKIP_MODEL else {"answer": "", "notice": "", "pending": False, "not_found": False}
        # 答复开头常常是「依据：…」，天数在后面，所以查整段正文而不只看开头。
        if need_model("普通提问"):
            pass
        else:
            record(
                "普通提问",
                "五天" in first["answer"] and "员工手册" in first["answer"],
                "答复含五天与员工手册",
            )

        # 追问的指代补齐
        second = await ask(client, KB, sid, "刚才说的那个是多少") if not SKIP_MODEL else {"answer": "", "notice": "", "pending": False, "not_found": False}
        if need_model("追问指代补齐"):
            pass
        else:
            record(
                "追问指代补齐",
                "年假" in second["answer"] and "五天" in second["answer"],
                "答复回到年假天数",
            )

        traces = (await client.get(
            f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}/traces"
        )).json()
        if need_model("每轮一行 trace"):
            pass
        else:
            record("每轮一行 trace", len(traces) == 2, f"{len(traces)} 行")
        coref = next(
            (
                h["arguments"]
                for t in traces for h in (t["steps"].get("handoffs") or [])
                if h.get("role") == "检索专员" and "coref" in (h.get("arguments") or {})
            ),
            None,
        )
        if need_model("复盘记录补齐问句"):
            pass
        else:
            record(
                "复盘记录补齐问句",
                coref is not None,
                f"coref={coref.get('coref') if coref else '无'}",
            )

        steps = traces[-1]["steps"] if traces else {}
        measured = [
            h for h in (steps.get("handoffs") or [])
            if h.get("role") in {"协调者", "检索专员"} and isinstance(h.get("elapsed_ms"), int)
        ]
        if need_model("每步耗时非空"):
            pass
        else:
            record(
                "每步耗时非空",
                len(measured) >= 2,
                f"{len(measured)} 步有数字",
            )
        detail_blob = json.dumps(
            (await client.get(
                f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}"
            )).json(),
            ensure_ascii=False,
        )
        if need_model("会话无检索载荷"):
            pass
        else:
            record(
                "会话无检索载荷",
                "片段开始" not in json.dumps(steps, ensure_ascii=False)
                and all(k not in detail_blob for k in ("handoffs", "not_found")),
                "会话详情里没有移交和 not_found",
            )

        # ---------------- 未命中
        # 按 `docs/操作说明.md` 第 124 行：「范围内还有块、只是和问题不够像时，
        # 仍按原来的方式留下上下文，不会改成未找到」。所以这里验的是
        # 「不会把不相关的内容当成答案编造数字」，而不是「一定返回 not_found」。
        if not need_model("无关问题不编造"):
            third = await ask(client, KB, sid, "火星基地驻留代号 MXBASE9 怎么规定")
            record(
                "无关问题不编造",
                "MXBASE9" not in third["answer"] or third["not_found"],
                "答复里没有编出 MXBASE9 的规定"
                if "MXBASE9" not in third["answer"] else "答复提到了 MXBASE9",
            )
        if not need_model("范围内没有块时返回未找到"):
            empty_scope = await ask(client, KB, sid, "年假有几天", document="产品说明.txt")
            record(
                "范围内没有块时返回未找到",
                empty_scope["not_found"] or "未找到" in empty_scope["answer"],
                f"not_found={empty_scope['not_found']}",
            )

        # ---------------- 限定范围
        if not need_model("限定到一份文档"):
            scoped = await ask(client, KB, sid, "年假有几天", document="员工手册.txt")
            record(
                "限定到一份文档",
                "五天" in scoped["answer"] and "员工手册" in scoped["answer"],
                f"答复={scoped['answer'][:40]}…",
            )
        if not need_model("范围外不串内容"):
            empty = await ask(client, KB, sid, "年假有几天", document="布告.txt")
            record(
                "范围外不串内容",
                "员工手册" not in empty["answer"] or empty["not_found"],
                f"答复={empty['answer'][:36]}…",
            )

        # ---------------- 对照
        if not need_model("对照走对照专员"):
            compared = await ask(client, KB, sid, "对照员工手册")
            traces_cmp = (await client.get(
                f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}/traces"
            )).json()
            last_steps = traces_cmp[-1]["steps"] if traces_cmp else {}
            roles = [h.get("role") for h in last_steps.get("handoffs") or []]
            record(
                "对照走对照专员",
                "对照专员" in roles,
                f"移交角色={roles}",
            )
            record(
                "对照不进入待确认",
                not compared["pending"],
                f"pending={compared['pending']}",
            )

        # ---------------- 按新版回答
        if not need_model("按新版停在待确认"):
            pending = await ask(client, KB, sid, "新版手册改了年假没有，按新版回答")
            detail = (await client.get(
                f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}"
            )).json()
            cards = detail.get("pending") or []
            record(
                "按新版停在待确认",
                pending["pending"] and bool(cards),
                f"pending={pending['pending']}, 卡片={len(cards)}",
            )
            if cards:
                card = cards[0]
                record(
                    "待确认卡片含将采用与旧版",
                    bool(card.get("adopt")) and bool(card.get("previous")),
                    f"adopt={str(card.get('adopt'))[:24]}…",
                )
                confirmed = await client.post(
                    f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}/traces/{card['id']}/confirm"
                )
                record("确认结论", confirmed.status_code == 200, f"status={confirmed.status_code}")
                after = (await client.get(
                    f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}"
                )).json()
                last = after["messages"][-1]
                record(
                    "确认后写入会话",
                    last["role"] == "assistant" and "按新版" in last["content"],
                    f"末条={last['content'][:30]}…",
                )
                record(
                    "确认后待确认清空",
                    not after.get("pending"),
                    f"pending={len(after.get('pending') or [])}",
                )

        # ---------------- 回答标记
        msgs = (await client.get(
            f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}"
        )).json()["messages"]
        assistant = next((m for m in msgs if m["role"] == "assistant"), None)
        if assistant:
            marked = await client.put(
                f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}/messages/{assistant['id']}/mark",
                json={"label": "引用对"},
            )
            record("回答标记", marked.status_code == 200, f"status={marked.status_code}")
            again = (await client.get(
                f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}"
            )).json()["messages"]
            label = next((m.get("mark") for m in again if m["id"] == assistant["id"]), None)
            record("标记被持久化", label == "引用对", f"mark={label}")
        elif SKIP_MODEL:
            record("回答标记", None, "需要至少一条助手消息，CI 跳过")
            record("标记被持久化", None, "需要至少一条助手消息，CI 跳过")

        # ---------------- 会话管理
        renamed = await client.patch(
            f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}", json={"name": "改名验证"},
        )
        record("会话改名", renamed.status_code == 200 and renamed.json()["name"] == "改名验证",
               f"status={renamed.status_code}")
        pinned = await client.patch(
            f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}", json={"pinned": True},
        )
        record("会话置顶", pinned.status_code == 200 and pinned.json()["pinned"] is True,
               f"pinned={pinned.json().get('pinned')}")
        listed = (await client.get(f"{BASE}/api/knowledge-bases/{KB}/sessions")).json()
        record("置顶排在最前", listed and listed[0]["id"] == sid,
               f"首条={'本会话' if listed and listed[0]['id'] == sid else listed[0]['name'] if listed else '无'}")

        # ---------------- 权限
        roles = (await client.get(f"{BASE}/api/knowledge-bases/{KB}/roles")).json()
        role_names = [r.get("name") for r in roles] if isinstance(roles, list) else []
        record("角色列表", "管理员" in role_names and "只读" in role_names, f"角色={role_names}")

        members = (await client.get(f"{BASE}/api/knowledge-bases/{KB}/members")).json()
        record("成员列表", bool(members), f"{len(members)} 人")

        catalog = (await client.get(f"{BASE}/api/permissions")).json()
        record("权限目录按组", bool(catalog), f"{len(catalog)} 组" if isinstance(catalog, list) else "已返回")

        # ---------------- 对比保存
        comparisons = (await client.get(f"{BASE}/api/knowledge-bases/{KB}/comparisons")).json()
        record("已保存对比列表", isinstance(comparisons, list), f"{len(comparisons)} 条")

        # ---------------- 审计
        jobs = (await client.get(f"{BASE}/api/knowledge-bases/{KB}/jobs")).json()
        record("入库任务列表", isinstance(jobs, list), f"{len(jobs)} 条")

        # ---------------- 清理
        await client.delete(f"{BASE}/api/knowledge-bases/{KB}/sessions/{sid}")
        left = (await client.get(f"{BASE}/api/knowledge-bases/{KB}/sessions")).json()
        record("删除会话", not any(s["id"] == sid for s in left), f"剩余 {len(left)} 个")

    # ---------------- 汇总
    passed = sum(1 for _n, label, _m in results if label == "通过")
    failed = [r for r in results if r[1] == "不通过"]
    skipped = sum(1 for _n, label, _m in results if label == "跳过")
    print(f"\n合计 {len(results)} 项：通过 {passed}，不通过 {len(failed)}，跳过 {skipped}")
    if failed:
        print("\n不通过的项：")
        for name, _label, note in failed:
            print(f"  - {name}：{note}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(asyncio.run(main()))
