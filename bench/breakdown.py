"""拆耗时：同一次提问的三个模型步骤各自花了多久。

从 query_trace 的 handoffs 里读 elapsed_ms，按角色归类。
阶段 17 起每一步都记耗时，所以不需要额外埋点。

注意：trace 是挂在会话上的（ondelete CASCADE），会话一删记录也没了。
所以要么在压测脚本删会话之前取样，要么用 --keep 让脚本保留会话。
"""

import argparse
import statistics
import sys
from collections import defaultdict

from sqlalchemy import create_engine, text

from config import config

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=200, help="读最近几条 trace")
args = parser.parse_args()

engine = create_engine(config.database_url)
with engine.connect() as conn:
    rows = conn.execute(
        text("select query, steps from query_trace order by created_at desc limit :n"),
        {"n": args.limit},
    ).all()

by_role = defaultdict(list)
totals = []
for _query, steps in rows:
    steps = steps or {}
    total = 0
    for item in steps.get("handoffs") or []:
        ms = item.get("elapsed_ms")
        role = item.get("role") or "?"
        if isinstance(ms, int) and ms > 0:
            by_role[role].append(ms)
            total += ms
    if total > 0:
        totals.append(total)

if not totals:
    raise SystemExit("没有带耗时的 trace，先跑几次提问")

print(f"样本 {len(totals)} 次提问，步骤耗时合计（ms）:")
totals.sort()
print(f"  P50={statistics.median(totals):.0f}  P95={totals[int(len(totals)*0.95)-1]:.0f}  最大={totals[-1]}")

print("\n各角色占总耗时的比例：")
grand = sum(sum(v) for v in by_role.values())
for role, values in sorted(by_role.items(), key=lambda kv: -sum(kv[1])):
    share = sum(values) / grand * 100
    print(
        f"  {role:<8} n={len(values):>3}  合计{sum(values):>7}ms  占比{share:>5.1f}%"
        f"  中位={statistics.median(values):>6.0f}ms  最大={max(values):>6}ms"
    )
