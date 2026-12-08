"""压测：登录 -> 建会话 -> 并发提问，记录延迟分位数与错误率。

不新增依赖（只用 httpx + 标准库）。用法：

    .venv/Scripts/python.exe -m bench.load --concurrency 10 --rounds 5

两组场景分开跑，避免互相污染：
- ask  ：完整问答（会调用检索 + 精排 + 回答模型）
- retrieve-only：只打 /api/me 和列会话，测 API + 数据库这一层的上限

结果写到 eval/bench-<时间戳>.json，控制台打印一张表。
"""

import argparse
import asyncio
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"
QUESTIONS = (
    "年假有几天",
    "病假怎么算",
    "婚假几天",
    "布告里写了什么",
    "参数表里的编码是什么",
)


def _password() -> str:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=True)
    value = os.getenv("LOCAL_PASSWORD") or ""
    if not value:
        raise SystemExit("LOCAL_PASSWORD 未配置")
    return value


async def _login(client: httpx.AsyncClient) -> None:
    resp = await client.post(f"{BASE}/api/login", json={"name": "local", "password": _password()})
    resp.raise_for_status()


async def _pick_kb(client: httpx.AsyncClient) -> str:
    bases = (await client.get(f"{BASE}/api/knowledge-bases")).json()
    if not bases:
        raise SystemExit("没有知识库")
    chosen = next((b for b in bases if b["name"] == "阶段6整测"), bases[0])
    return chosen["id"]


async def _new_session(client: httpx.AsyncClient, kb_id: str, name: str) -> str:
    resp = await client.post(
        f"{BASE}/api/knowledge-bases/{kb_id}/sessions", json={"name": name},
    )
    resp.raise_for_status()
    return resp.json()["id"]


async def _ask(client: httpx.AsyncClient, kb_id: str, sid: str, query: str) -> dict:
    """一次提问。SSE 流式返回，读到 done 那一条为止。"""
    started = time.perf_counter()
    answer = ""
    notice = ""
    async with client.stream(
        "POST",
        f"{BASE}/api/knowledge-bases/{kb_id}/sessions/{sid}/messages",
        json={"query": query},
        timeout=180,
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
            if item.get("done"):
                break
    return {
        "ms": (time.perf_counter() - started) * 1000,
        "answered": bool(answer),
        "notice": notice,
    }


def _pct(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(round((p / 100) * (len(ordered) - 1))), len(ordered) - 1)
    return round(ordered[index], 1)


def _report(label: str, durations: list[float], errors: int, extra: list[str]) -> dict:
    total = len(durations) + errors
    summary = {
        "场景": label,
        "请求数": total,
        "错误数": errors,
        "错误率": f"{(errors / total * 100) if total else 0:.1f}%",
        "P50(ms)": _pct(durations, 50),
        "P95(ms)": _pct(durations, 95),
        "P99(ms)": _pct(durations, 99),
        "平均(ms)": round(statistics.mean(durations), 1) if durations else 0,
        "吞吐(请求/秒)": 0.0,
    }
    if extra:
        summary["异常提示"] = sorted(set(extra))[:3]
    return summary


async def run_light(concurrency: int, rounds: int) -> dict:
    """只打不需要模型的两个接口，测 API + 数据库这一层。"""
    durations: list[float] = []
    errors = 0
    async with httpx.AsyncClient() as client:
        await _login(client)
        kb_id = await _pick_kb(client)
        sid = await _new_session(client, kb_id, "压测-light")

        async def one() -> None:
            nonlocal errors
            try:
                started = time.perf_counter()
                (await client.get(f"{BASE}/api/me")).raise_for_status()
                (
                    await client.get(f"{BASE}/api/knowledge-bases/{kb_id}/sessions")
                ).raise_for_status()
                (
                    await client.get(f"{BASE}/api/knowledge-bases/{kb_id}/sessions/{sid}")
                ).raise_for_status()
                durations.append((time.perf_counter() - started) * 1000)
            except Exception:
                errors += 1

        started_all = time.perf_counter()
        for _ in range(rounds):
            await asyncio.gather(*(one() for _ in range(concurrency)))
        elapsed = time.perf_counter() - started_all
        await client.delete(f"{BASE}/api/knowledge-bases/{kb_id}/sessions/{sid}")

    summary = _report("API + 数据库（不含模型）", durations, errors, [])
    summary["吞吐(请求/秒)"] = round((len(durations) + errors) / elapsed, 1) if elapsed else 0
    return summary


async def run_ask(concurrency: int, rounds: int, keep: bool = False) -> dict:
    """完整问答。每个虚拟用户各自一个会话，避免互相挤上下文。"""
    durations: list[float] = []
    errors = 0
    notes: list[str] = []
    async with httpx.AsyncClient() as client:
        await _login(client)
        kb_id = await _pick_kb(client)
        sessions = [
            await _new_session(client, kb_id, f"压测-{i}") for i in range(concurrency)
        ]

        async def one(index: int, turn: int) -> None:
            nonlocal errors
            query = QUESTIONS[(index + turn) % len(QUESTIONS)]
            try:
                result = await _ask(client, kb_id, sessions[index], query)
                durations.append(result["ms"])
                if result["notice"]:
                    notes.append(result["notice"])
            except Exception as exc:
                errors += 1
                notes.append(type(exc).__name__)

        started_all = time.perf_counter()
        for turn in range(rounds):
            await asyncio.gather(*(one(i, turn) for i in range(concurrency)))
        elapsed = time.perf_counter() - started_all
        if keep:
            print(f"  保留 {len(sessions)} 个会话（--keep）")
        else:
            for sid in sessions:
                await client.delete(f"{BASE}/api/knowledge-bases/{kb_id}/sessions/{sid}")

    summary = _report("完整问答（含检索、精排、回答模型）", durations, errors, notes)
    summary["吞吐(请求/秒)"] = round((len(durations) + errors) / elapsed, 1) if elapsed else 0
    return summary


def _print_table(rows: list[dict]) -> None:
    keys = ["场景", "请求数", "错误数", "错误率", "P50(ms)", "P95(ms)", "P99(ms)", "平均(ms)", "吞吐(请求/秒)"]
    widths = {k: max(len(k), *(len(str(r.get(k, ""))) for r in rows)) for k in keys}
    print("\n" + " | ".join(k.ljust(widths[k]) for k in keys))
    print("-+-".join("-" * widths[k] for k in keys))
    for row in rows:
        print(" | ".join(str(row.get(k, "")).ljust(widths[k]) for k in keys))
    for row in rows:
        if row.get("异常提示"):
            print(f"\n{row['场景']} 的异常提示：{row['异常提示']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="知识库问答压测")
    parser.add_argument("--concurrency", type=int, default=5, help="并发数")
    parser.add_argument("--rounds", type=int, default=3, help="每档跑几轮")
    parser.add_argument("--only", choices=["light", "ask"], help="只跑某一个场景")
    parser.add_argument("--out", help="结果写入的 json 路径")
    parser.add_argument(
        "--keep", action="store_true",
        help="保留压测建的会话（默认删掉）。要在删之前读 trace 耗时分布时用。",
    )
    args = parser.parse_args()

    scenarios = []
    if args.only in (None, "light"):
        scenarios.append(("light", run_light))
    if args.only in (None, "ask"):
        scenarios.append(("ask", run_ask))

    rows = []
    for _name, runner in scenarios:
        print(f"跑 {_name}：并发 {args.concurrency} × {args.rounds} 轮")
        if runner is run_ask:
            rows.append(asyncio.run(runner(args.concurrency, args.rounds, keep=args.keep)))
        else:
            rows.append(asyncio.run(runner(args.concurrency, args.rounds)))

    _print_table(rows)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) if args.out else ROOT / "eval" / f"bench-{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "并发": args.concurrency,
                "轮数": args.rounds,
                "时间": stamp,
                "结果": rows,
                "环境": {
                    "说明": "单机，API/worker/MCP 三个本地进程 + 单个 PostgreSQL 容器",
                    "LLM": os.getenv("LLM_MODEL", "deepseek-chat"),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
