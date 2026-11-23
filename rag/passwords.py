"""密码散列。用 fastapi-users 的 PasswordHelper，不另写一套算法。"""

from fastapi_users.password import PasswordHelper

_helper = PasswordHelper()


def hash_password(password: str) -> str:
    return _helper.hash(password)


def set_password(user, password: str) -> None:
    user.password_hash = hash_password(password)


def uses_library_hash(stored: str | None) -> bool:
    return bool(stored) and stored.startswith("$")


def verify_password(password: str, stored: str | None) -> bool:
    if not uses_library_hash(stored):
        return False
    try:
        ok, _updated = _helper.verify_and_update(password, stored)
    except Exception:
        return False
    return ok
