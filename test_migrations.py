"""迁移只跑在测试库上，并且必须能升级后再回退。"""

import os
import re

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine.url import make_url

from config import config
from db.urls import assert_distinct_databases, database_name


def _ensure_test_database() -> None:
    assert_distinct_databases(config.database_url, config.test_database_url)
    test_name = database_name(config.test_database_url)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", test_name):
        raise RuntimeError(f"测试库名不合法：{test_name}")

    admin_url = make_url(config.test_database_url).set(database="postgres")
    engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        with engine.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": test_name},
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{test_name}"'))
    finally:
        engine.dispose()


def test_migrations_upgrade_and_downgrade_on_test_database():
    assert_distinct_databases(config.database_url, config.test_database_url)
    try:
        _ensure_test_database()
    except Exception as exc:
        pytest.skip(f"连不上 PostgreSQL，迁移未跑：{exc}")

    os.environ["MIGRATION_DATABASE_URL"] = config.test_database_url
    cfg = Config("alembic.ini")
    try:
        command.upgrade(cfg, "head")
        command.downgrade(cfg, "base")
        command.upgrade(cfg, "head")
    finally:
        os.environ.pop("MIGRATION_DATABASE_URL", None)

    dev_name = database_name(config.database_url)
    test_name = database_name(config.test_database_url)
    assert dev_name != test_name
    assert test_name == "rag_test"
