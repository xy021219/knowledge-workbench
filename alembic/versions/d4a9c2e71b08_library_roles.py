"""library roles

Revision ID: d4a9c2e71b08
Revises: c8e5b1d04a72
Create Date: 2026-11-18 19:50:00

"""
from typing import Sequence, Union
from uuid import uuid4

from alembic import op
import sqlalchemy as sa


revision: str = "d4a9c2e71b08"
down_revision: Union[str, Sequence[str], None] = "c8e5b1d04a72"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

ADMIN = "管理员"
READER = "只读"
ADMIN_CODES = (
    "page:documents", "page:compare", "page:chat", "page:review",
    "doc:view", "doc:upload", "doc:delete", "doc:retry", "doc:tag",
    "compare:view", "compare:save", "chat:ask", "chat:mark",
    "review:view", "role:manage",
)
READER_CODES = (
    "page:documents", "page:compare", "page:chat", "page:review",
    "doc:view", "compare:view", "chat:ask", "chat:mark", "review:view",
)


def upgrade() -> None:
    op.create_table(
        "kb_role",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("kb_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(length=32), nullable=False),
        sa.Column("protected", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["kb_id"], ["knowledge_base.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("uq_kb_role_name", "kb_role", ["kb_id", "name"], unique=True)
    op.create_table(
        "kb_role_permission",
        sa.Column("role_id", sa.Uuid(), nullable=False),
        sa.Column("code", sa.String(length=32), nullable=False),
        sa.ForeignKeyConstraint(["role_id"], ["kb_role.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("role_id", "code"),
    )
    op.create_table(
        "user_permission",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("code", sa.String(length=32), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["app_user.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id", "code"),
    )
    op.add_column("kb_member", sa.Column("role_id", sa.Uuid(), nullable=True))
    bind = op.get_bind()
    libraries = bind.execute(sa.text("SELECT id FROM knowledge_base")).fetchall()
    for (kb_id,) in libraries:
        admin_id = uuid4()
        reader_id = uuid4()
        bind.execute(
            sa.text(
                "INSERT INTO kb_role (id, kb_id, name, protected) "
                "VALUES (:id, :kb, :name, true)"
            ),
            {"id": admin_id, "kb": kb_id, "name": ADMIN},
        )
        bind.execute(
            sa.text(
                "INSERT INTO kb_role (id, kb_id, name, protected) "
                "VALUES (:id, :kb, :name, false)"
            ),
            {"id": reader_id, "kb": kb_id, "name": READER},
        )
        for code in ADMIN_CODES:
            bind.execute(
                sa.text("INSERT INTO kb_role_permission (role_id, code) VALUES (:role, :code)"),
                {"role": admin_id, "code": code},
            )
        for code in READER_CODES:
            bind.execute(
                sa.text("INSERT INTO kb_role_permission (role_id, code) VALUES (:role, :code)"),
                {"role": reader_id, "code": code},
            )
        bind.execute(
            sa.text(
                "UPDATE kb_member SET role_id = :admin "
                "WHERE kb_id = :kb AND role = 'owner'"
            ),
            {"admin": admin_id, "kb": kb_id},
        )
        bind.execute(
            sa.text(
                "UPDATE kb_member SET role_id = :reader "
                "WHERE kb_id = :kb AND role = 'reader'"
            ),
            {"reader": reader_id, "kb": kb_id},
        )
    op.alter_column("kb_member", "role_id", nullable=False)
    op.create_foreign_key("fk_kb_member_role", "kb_member", "kb_role", ["role_id"], ["id"])
    op.drop_column("kb_member", "role")
    local = bind.execute(sa.text("SELECT id FROM app_user WHERE name = 'local'")).fetchone()
    if local is not None:
        for code in ("kb:create", "account:create"):
            bind.execute(
                sa.text("INSERT INTO user_permission (user_id, code) VALUES (:user, :code)"),
                {"user": local[0], "code": code},
            )


def downgrade() -> None:
    op.add_column("kb_member", sa.Column("role", sa.String(length=32), nullable=True))
    bind = op.get_bind()
    bind.execute(sa.text(
        "UPDATE kb_member AS member SET role = 'owner' "
        "FROM kb_role AS role "
        "WHERE member.role_id = role.id AND role.name = '管理员'"
    ))
    bind.execute(sa.text(
        "UPDATE kb_member SET role = 'reader' WHERE role IS NULL"
    ))
    op.alter_column("kb_member", "role", nullable=False)
    op.drop_constraint("fk_kb_member_role", "kb_member", type_="foreignkey")
    op.drop_column("kb_member", "role_id")
    op.drop_table("user_permission")
    op.drop_index("uq_kb_role_name", table_name="kb_role")
    op.drop_table("kb_role_permission")
    op.drop_table("kb_role")
