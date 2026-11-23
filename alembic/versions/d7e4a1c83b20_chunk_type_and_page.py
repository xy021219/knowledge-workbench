"""chunk type and page

Revision ID: d7e4a1c83b20
Revises: b8c32f7f2e91
Create Date: 2026-11-12 19:10:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d7e4a1c83b20"
down_revision: Union[str, Sequence[str], None] = "b8c32f7f2e91"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "chunk",
        sa.Column("content_type", sa.String(length=32), server_default="text", nullable=False),
    )
    op.add_column("chunk", sa.Column("page", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("chunk", "page")
    op.drop_column("chunk", "content_type")
