"""query trace follows the session

Revision ID: e4b7c2a91d08
Revises: d7e4a1c83b20
Create Date: 2026-11-12 20:05:00

"""
from typing import Sequence, Union

from alembic import op


revision: str = "e4b7c2a91d08"
down_revision: Union[str, Sequence[str], None] = "d7e4a1c83b20"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_constraint("query_trace_session_id_fkey", "query_trace", type_="foreignkey")
    op.create_foreign_key(
        "query_trace_session_id_fkey",
        "query_trace",
        "chat_session",
        ["session_id"],
        ["id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    op.drop_constraint("query_trace_session_id_fkey", "query_trace", type_="foreignkey")
    op.create_foreign_key(
        "query_trace_session_id_fkey",
        "query_trace",
        "chat_session",
        ["session_id"],
        ["id"],
    )
