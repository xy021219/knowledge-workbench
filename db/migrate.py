"""Alembic 使用的数据库 URL。测试通过 MIGRATION_DATABASE_URL 指向测试库。"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DEFAULT_URL = "postgresql+psycopg://rag:rag@localhost:5432/rag"


def migration_url() -> str:
    return os.getenv("MIGRATION_DATABASE_URL") or os.getenv("DATABASE_URL") or DEFAULT_URL
