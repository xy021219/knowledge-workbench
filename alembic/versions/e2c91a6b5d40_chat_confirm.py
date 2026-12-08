"""add confirm permission to existing admins

Revision ID: e2c91a6b5d40
Revises: d4a9c2e71b08
Create Date: 2026-11-24 18:20:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e2c91a6b5d40"
down_revision: Union[str, Sequence[str], None] = "d4a9c2e71b08"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(sa.text(
        "INSERT INTO kb_role_permission (role_id, code) "
        "SELECT id, 'chat:confirm' FROM kb_role "
        "WHERE name = '管理员' AND protected IS TRUE "
        "ON CONFLICT DO NOTHING"
    ))


def downgrade() -> None:
    op.execute(sa.text(
        "DELETE FROM kb_role_permission "
        "WHERE code = 'chat:confirm' AND role_id IN ("
        "SELECT id FROM kb_role WHERE name = '管理员' AND protected IS TRUE)"
    ))
