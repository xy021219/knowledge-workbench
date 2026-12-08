"""阶段 14：把问答的检查点写进 PostgreSQL。

表由 Alembic 迁移建立，列和键跟 `langgraph-checkpoint-postgres` 一致。
本模块只负责按当前数据库地址开一个 saver，不改它的表结构。

复盘仍以 `query_trace` 为准，检查点只负责从哪一步继续。
"""

import os
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver

SAVER_CACHE: dict = {}


def connection_string(engine) -> str:
    """从 SQLAlchemy 的 URL 得到 psycopg 能用的连接串，去掉 +psycopg 方言后缀。"""
    url = engine.url
    text = url.render_as_string(hide_password=False) if hasattr(url, "render_as_string") else str(url)
    if text.startswith("postgresql+psycopg://"):
        text = "postgresql://" + text[len("postgresql+psycopg://"):]
    return text


@contextmanager
def saver_for(engine):
    """给这一次提问开一个检查点器。用完关掉连接。

    连接必须是 autocommit 和 dict_row，否则它的 setup() 不落库、读列会抛 TypeError。
    表已经由迁移建好，setup() 只做一次存在性检查。
    """
    if os.getenv("LANGGRAPH_STRICT_MSGPACK") is None:
        # 检查点反序列化只认已知安全的类型，库被改写时不执行任意代码。
        os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
    with PostgresSaver.from_conn_string(connection_string(engine)) as saver:
        saver.setup()
        yield saver


def thread_config(trace_id) -> dict:
    """检查点的 thread 和 query_trace 的一行对上。不另建对照表。"""
    return {"configurable": {"thread_id": str(trace_id)}}
