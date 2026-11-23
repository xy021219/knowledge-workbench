"""登录令牌和重置口令。

令牌、过期和重置口令用 fastapi-users。用户仍是 app_user，库访问仍是同步会话。
官方的 SQLAlchemy 适配器只要异步会话，这里改成同步调用，不另开一套用户表。
"""

import asyncio
import os
from types import SimpleNamespace
from uuid import UUID

from fastapi.responses import Response
from fastapi_users.authentication import CookieTransport
from fastapi_users.authentication.strategy.db import AccessTokenDatabase, DatabaseStrategy
from fastapi_users.manager import BaseUserManager, UUIDIDMixin
from fastapi_users.password import PasswordHelper
from sqlalchemy import select
from sqlalchemy.orm import Session

from db.models import AccessToken, AppUser

COOKIE_NAME = "kb_session"
LIFETIME_SECONDS = 7 * 24 * 60 * 60
RESET_LIFETIME_SECONDS = 60 * 60
MIN_PASSWORD_LENGTH = 8


def _run(coro):
    """同步路由直接跑。已经在事件循环里时，改到另一条线程，避免嵌套。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class SyncTokenDatabase(AccessTokenDatabase[AccessToken]):
    """用同步会话实现 fastapi-users 的令牌库。"""

    def __init__(self, engine):
        self.engine = engine

    async def get_by_token(self, token: str, max_age=None):
        with Session(self.engine) as session:
            statement = select(AccessToken).where(AccessToken.token == token)
            if max_age is not None:
                statement = statement.where(AccessToken.created_at >= max_age)
            row = session.scalar(statement)
            if row is not None:
                session.expunge(row)
            return row

    async def create(self, create_dict: dict):
        with Session(self.engine) as session:
            row = AccessToken(**create_dict)
            session.add(row)
            session.commit()
            session.refresh(row)
            session.expunge(row)
            return row

    async def update(self, access_token: AccessToken, update_dict: dict):
        with Session(self.engine) as session:
            row = session.get(AccessToken, access_token.token)
            for key, value in update_dict.items():
                setattr(row, key, value)
            session.commit()
            session.refresh(row)
            session.expunge(row)
            return row

    async def delete(self, access_token: AccessToken) -> None:
        with Session(self.engine) as session:
            row = session.get(AccessToken, access_token.token)
            if row is not None:
                session.delete(row)
                session.commit()


class SyncUserDatabase:
    """按账号名查找。fastapi-users 的方法名叫邮箱，这里对的是 name。"""

    def __init__(self, engine):
        self.engine = engine

    async def get(self, id: UUID):
        with Session(self.engine) as session:
            user = session.get(AppUser, id)
            if user is not None:
                session.expunge(user)
            return user

    async def get_by_email(self, email: str):
        with Session(self.engine) as session:
            user = session.scalar(select(AppUser).where(AppUser.name == email))
            if user is not None:
                session.expunge(user)
            return user

    async def create(self, create_dict: dict):
        raise NotImplementedError

    async def update(self, user: AppUser, update_dict: dict):
        with Session(self.engine) as session:
            row = session.get(AppUser, user.id)
            for key, value in update_dict.items():
                if key == "hashed_password":
                    row.password_hash = value
                elif key == "email":
                    row.name = value
                else:
                    setattr(row, key, value)
            session.commit()
            session.refresh(row)
            session.expunge(row)
            return row

    async def delete(self, user: AppUser) -> None:
        with Session(self.engine) as session:
            row = session.get(AppUser, user.id)
            if row is not None:
                session.delete(row)
                session.commit()

    async def get_by_oauth_account(self, oauth: str, account_id: str):
        del oauth, account_id
        return None


class AccountManager(UUIDIDMixin, BaseUserManager[AppUser, UUID]):
    reset_password_token_lifetime_seconds = RESET_LIFETIME_SECONDS

    def __init__(self, engine):
        super().__init__(SyncUserDatabase(engine), PasswordHelper())
        secret = os.getenv("AUTH_SECRET")
        if not secret:
            raise RuntimeError("缺少 AUTH_SECRET")
        self.reset_password_token_secret = secret
        self.reset_token: str | None = None

    async def validate_password(self, password: str, user) -> None:
        del user
        if len(password) < MIN_PASSWORD_LENGTH:
            from fastapi_users.exceptions import InvalidPasswordException

            raise InvalidPasswordException(reason="密码至少 8 位")

    async def on_after_forgot_password(self, user, token: str, request=None) -> None:
        del user, request
        self.reset_token = token


def token_strategy(engine) -> DatabaseStrategy:
    return DatabaseStrategy(SyncTokenDatabase(engine), lifetime_seconds=LIFETIME_SECONDS)


def cookie_transport() -> CookieTransport:
    return CookieTransport(
        cookie_name=COOKIE_NAME,
        cookie_max_age=LIFETIME_SECONDS,
        cookie_path="/",
        cookie_secure=False,
        cookie_httponly=True,
        cookie_samesite="lax",
    )


def _copy_cookie(source: Response, target: Response) -> Response:
    header = source.headers.get("set-cookie")
    if header:
        target.headers["set-cookie"] = header
    return target


def open_login(engine, user: AppUser) -> Response:
    from fastapi.responses import JSONResponse

    token = _run(token_strategy(engine).write_token(user))
    cookie = _run(cookie_transport().get_login_response(token))
    body = JSONResponse({"id": str(user.id), "name": user.name})
    return _copy_cookie(cookie, body)


def authenticate(engine, name: str, password: str) -> AppUser | None:
    from pwdlib.exceptions import UnknownHashError

    manager = AccountManager(engine)
    try:
        return _run(manager.authenticate(SimpleNamespace(username=name, password=password)))
    except UnknownHashError:
        return None


def ensure_password(engine, password: str, user) -> None:
    _run(AccountManager(engine).validate_password(password, user))


def find_account(engine, name: str) -> AppUser | None:
    from fastapi_users.exceptions import UserNotExists

    try:
        return _run(AccountManager(engine).get_by_email(name))
    except UserNotExists:
        return None


def start_reset(engine, user: AppUser) -> str | None:
    manager = AccountManager(engine)
    _run(manager.forgot_password(user))
    return manager.reset_token


def finish_reset(engine, token: str, password: str) -> AppUser:
    return _run(AccountManager(engine).reset_password(token, password))


def user_from_cookie(engine, token: str | None) -> AppUser | None:
    return _run(token_strategy(engine).read_token(token, AccountManager(engine)))


def close_login(engine, token: str | None) -> Response:
    from fastapi.responses import JSONResponse

    if token:
        manager = AccountManager(engine)
        user = _run(token_strategy(engine).read_token(token, manager))
        if user is not None:
            _run(token_strategy(engine).destroy_token(token, user))
    cookie = _run(cookie_transport().get_logout_response())
    body = JSONResponse({"ok": True})
    return _copy_cookie(cookie, body)
