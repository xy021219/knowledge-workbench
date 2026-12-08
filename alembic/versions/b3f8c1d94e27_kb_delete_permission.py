"""add kb:delete permission to existing admins; make audit_log.kb_id nullable

Revision ID: b3f8c1d94e27
Revises: a1c7f30db852
Create Date: 2026-12-06 21:00:00

两件事：

1. 给已有库的管理员补上「删除本库」权限。新建的库由 `ensure_library_roles`
   自动带上（它用的是 LIBRARY_CODES 全集），这条迁移只管存量。只给
   `protected IS TRUE` 的管理员加，和 `chat:confirm` 那次的做法一致。

2. 让删库能成功、又留下历史审计：把 `audit_log.kb_id` 改成可空**并去掉外键**。

   只改可空是不够的——外键还在时，删库会被「历史审计还引用着这个库」挡住。
   去掉外键之后：

   - 删库能成功。
   - 这个库的历史审计留着（`kb_id` 指向一个已不存在的库）。
   - 另记一条 `kb_id` 为空的「谁删了哪个库」。

   代价：读审计时按 `kb_id` 关联知识库要允许关联不上。这一点在
   `docs/操作说明.md` 里写明，不当作缺陷。
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b3f8c1d94e27"
down_revision: Union[str, Sequence[str], None] = "a1c7f30db852"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(sa.text(
        "INSERT INTO kb_role_permission (role_id, code) "
        "SELECT id, 'kb:delete' FROM kb_role "
        "WHERE name = '管理员' AND protected IS TRUE "
        "ON CONFLICT DO NOTHING"
    ))
    # 幂等：本地可能已经手工删过，或者从旧版本升级时外键还在。
    op.execute(sa.text(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM pg_constraint "
        "WHERE conname = 'audit_log_kb_id_fkey' "
        "AND conrelid = 'audit_log'::regclass) THEN "
        "ALTER TABLE audit_log DROP CONSTRAINT audit_log_kb_id_fkey; "
        "END IF; END $$;"
    ))
    op.alter_column("audit_log", "kb_id", existing_type=sa.Uuid(), nullable=True)


def downgrade() -> None:
    op.execute(sa.text(
        "DELETE FROM kb_role_permission "
        "WHERE code = 'kb:delete' AND role_id IN "
        "(SELECT id FROM kb_role WHERE name = '管理员' AND protected IS TRUE)"
    ))
    # 恢复外键前，把指向已删库的行清掉，否则加不上约束。
    op.execute(sa.text(
        "DELETE FROM audit_log WHERE kb_id IS NOT NULL AND kb_id NOT IN "
        "(SELECT id FROM knowledge_base)"
    ))
    op.alter_column("audit_log", "kb_id", existing_type=sa.Uuid(), nullable=False)
    op.execute(sa.text(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint "
        "WHERE conname = 'audit_log_kb_id_fkey' "
        "AND conrelid = 'audit_log'::regclass) THEN "
        "ALTER TABLE audit_log ADD CONSTRAINT audit_log_kb_id_fkey "
        "FOREIGN KEY (kb_id) REFERENCES knowledge_base (id); "
        "END IF; END $$;"
    ))
