"""access token

Revision ID: c8e5b1d04a72
Revises: b1c8e4d07a25
Create Date: 2026-11-18 18:10:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c8e5b1d04a72"
down_revision: Union[str, Sequence[str], None] = "b1c8e4d07a25"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column(
        "app_user",
        "password_hash",
        existing_type=sa.String(length=200),
        type_=sa.String(length=1024),
        existing_nullable=True,
    )
    op.create_index("uq_app_user_name", "app_user", ["name"], unique=True)
    op.drop_table("login_session")
    op.create_table(
        "access_token",
        sa.Column("token", sa.String(length=43), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["app_user.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("token"),
    )
    op.create_index("ix_access_token_created_at", "access_token", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_access_token_created_at", table_name="access_token")
    op.drop_table("access_token")
    op.create_table(
        "login_session",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["app_user.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("token_hash", name="uq_login_session_token"),
    )
    op.drop_index("uq_app_user_name", table_name="app_user")
    op.alter_column(
        "app_user",
        "password_hash",
        existing_type=sa.String(length=1024),
        type_=sa.String(length=200),
        existing_nullable=True,
    )
