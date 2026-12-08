"""langgraph checkpoint tables

阶段 14 的检查点表。列名和键跟着 langgraph-checkpoint-postgres 3.2.1，本仓库不改它的结构。
它的迁移里有一句 CREATE INDEX CONCURRENTLY，不能在 Alembic 的事务里跑，这里用普通 CREATE INDEX
建同样的三个索引，并把它的迁移版本号写到最后一个，之后它自己的 setup() 不会再跑一遍。

Revision ID: a1c7f30db852
Revises: e2c91a6b5d40
Create Date: 2026-11-26 12:30:00

"""
from typing import Sequence, Union

from alembic import op

revision: str = "a1c7f30db852"
down_revision: Union[str, Sequence[str], None] = "e2c91a6b5d40"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# langgraph-checkpoint-postgres 3.2.1 的 MIGRATIONS 最后一个下标。写到这个号之后，
# 它自己的 setup() 认为表已经建好，不会再用 CREATE INDEX CONCURRENTLY 重跑。
LANGGRAPH_LAST_MIGRATION = 9
CHECKPOINT_TABLES = ("checkpoint_writes", "checkpoint_blobs", "checkpoints", "checkpoint_migrations")


def upgrade() -> None:
    op.execute(
        "CREATE TABLE IF NOT EXISTS checkpoint_migrations ("
        "  v INTEGER PRIMARY KEY"
        ")"
    )
    op.execute(
        "CREATE TABLE IF NOT EXISTS checkpoints ("
        "  thread_id TEXT NOT NULL,"
        "  checkpoint_ns TEXT NOT NULL DEFAULT '',"
        "  checkpoint_id TEXT NOT NULL,"
        "  parent_checkpoint_id TEXT,"
        "  type TEXT,"
        "  checkpoint JSONB NOT NULL,"
        "  metadata JSONB NOT NULL DEFAULT '{}',"
        "  PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)"
        ")"
    )
    op.execute(
        "CREATE TABLE IF NOT EXISTS checkpoint_blobs ("
        "  thread_id TEXT NOT NULL,"
        "  checkpoint_ns TEXT NOT NULL DEFAULT '',"
        "  channel TEXT NOT NULL,"
        "  version TEXT NOT NULL,"
        "  type TEXT NOT NULL,"
        "  blob BYTEA,"
        "  PRIMARY KEY (thread_id, checkpoint_ns, channel, version)"
        ")"
    )
    op.execute(
        "CREATE TABLE IF NOT EXISTS checkpoint_writes ("
        "  thread_id TEXT NOT NULL,"
        "  checkpoint_ns TEXT NOT NULL DEFAULT '',"
        "  checkpoint_id TEXT NOT NULL,"
        "  task_id TEXT NOT NULL,"
        "  idx INTEGER NOT NULL,"
        "  channel TEXT NOT NULL,"
        "  type TEXT,"
        "  blob BYTEA NOT NULL,"
        "  task_path TEXT NOT NULL DEFAULT '',"
        "  PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)"
        ")"
    )
    op.execute("CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id)")
    op.execute(
        "CREATE INDEX IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id)"
    )
    op.execute(
        f"INSERT INTO checkpoint_migrations (v) SELECT {LANGGRAPH_LAST_MIGRATION} "
        "ON CONFLICT (v) DO NOTHING"
    )


def downgrade() -> None:
    for name in CHECKPOINT_TABLES:
        op.execute(f"DROP TABLE IF EXISTS {name}")
