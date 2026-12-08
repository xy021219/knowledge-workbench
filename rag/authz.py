"""库内角色和全局权限。是否允许由 pycasbin 的 enforce 决定。

策略从当前库的角色行装进内存，不另建 casbin 的规则表，也不把权限写进登录令牌。
"""

from uuid import UUID

import casbin
from casbin.model import Model
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from db.models import KbMember, KbRole, KbRolePermission, UserPermission

GLOBAL_DOMAIN = "global"
ROLE_ADMIN = "管理员"
ROLE_READER = "只读"

PAGE_DOCUMENTS = "page:documents"
PAGE_COMPARE = "page:compare"
PAGE_CHAT = "page:chat"
PAGE_REVIEW = "page:review"
DOC_VIEW = "doc:view"
DOC_UPLOAD = "doc:upload"
DOC_DELETE = "doc:delete"
DOC_RETRY = "doc:retry"
DOC_TAG = "doc:tag"
COMPARE_VIEW = "compare:view"
COMPARE_SAVE = "compare:save"
CHAT_ASK = "chat:ask"
CHAT_MARK = "chat:mark"
CHAT_CONFIRM = "chat:confirm"
REVIEW_VIEW = "review:view"
ROLE_MANAGE = "role:manage"
KB_CREATE = "kb:create"
KB_DELETE = "kb:delete"
ACCOUNT_CREATE = "account:create"

LIBRARY_GROUPS = (
    ("页面", (
        (PAGE_DOCUMENTS, "文档"),
        (PAGE_COMPARE, "对比"),
        (PAGE_CHAT, "对话"),
        (PAGE_REVIEW, "复盘"),
    )),
    ("文档", (
        (DOC_VIEW, "查看文档"),
        (DOC_UPLOAD, "上传"),
        (DOC_DELETE, "删除"),
        (DOC_RETRY, "重试入库"),
        (DOC_TAG, "改标签"),
    )),
    ("对比", (
        (COMPARE_VIEW, "查看对比"),
        (COMPARE_SAVE, "保存对比"),
    )),
    ("对话", (
        (CHAT_ASK, "提问"),
        (CHAT_MARK, "标记回答"),
        (CHAT_CONFIRM, "确认结论"),
    )),
    ("复盘", (
        (REVIEW_VIEW, "查看复盘"),
    )),
    ("权限", (
        (ROLE_MANAGE, "管理本库角色"),
        (KB_DELETE, "删除本库"),
    )),
)

GLOBAL_PERMISSIONS = (
    (KB_CREATE, "创建知识库"),
    (ACCOUNT_CREATE, "建立账号"),
)

LIBRARY_CODES = {code for _group, items in LIBRARY_GROUPS for code, _label in items}
GLOBAL_CODES = {code for code, _label in GLOBAL_PERMISSIONS}
READER_CODES = {
    PAGE_DOCUMENTS,
    PAGE_COMPARE,
    PAGE_CHAT,
    PAGE_REVIEW,
    DOC_VIEW,
    COMPARE_VIEW,
    CHAT_ASK,
    CHAT_MARK,
    REVIEW_VIEW,
}

_MODEL = """
[request_definition]
r = sub, dom, perm

[policy_definition]
p = sub, dom, perm

[role_definition]
g = _, _, _

[policy_effect]
e = some(where (p.eft == allow))

[matchers]
m = r.perm == p.perm && r.dom == p.dom && (r.sub == p.sub || g(r.sub, p.sub, r.dom))
"""


def catalog() -> dict:
    return {
        "library": [
            {
                "label": label,
                "items": [{"code": code, "label": name} for code, name in items],
            }
            for label, items in LIBRARY_GROUPS
        ],
        "global": [{"code": code, "label": name} for code, name in GLOBAL_PERMISSIONS],
    }


def _enforcer() -> casbin.Enforcer:
    model = Model()
    model.load_model_from_text(_MODEL)
    return casbin.Enforcer(model)


def allows(session: Session, user_id: UUID, domain: str, code: str) -> bool:
    """把这个人在该域的角色装进 pycasbin，再由 enforce 给出是否允许。"""
    enforcer = _enforcer()
    subject = str(user_id)
    if domain == GLOBAL_DOMAIN:
        codes = session.scalars(
            select(UserPermission.code).where(UserPermission.user_id == user_id)
        ).all()
        for item in codes:
            enforcer.add_policy(subject, GLOBAL_DOMAIN, item)
    else:
        member = session.scalar(
            select(KbMember).where(
                KbMember.kb_id == UUID(domain),
                KbMember.user_id == user_id,
            )
        )
        if member is None:
            return False
        role_key = str(member.role_id)
        enforcer.add_grouping_policy(subject, role_key, domain)
        codes = session.scalars(
            select(KbRolePermission.code).where(KbRolePermission.role_id == member.role_id)
        ).all()
        for item in codes:
            enforcer.add_policy(role_key, domain, item)
    return bool(enforcer.enforce(subject, domain, code))


def global_codes(session: Session, user_id: UUID) -> list[str]:
    rows = session.scalars(
        select(UserPermission.code).where(UserPermission.user_id == user_id)
    ).all()
    return sorted(rows)


def grant_global(session: Session, user_id: UUID, codes: set[str] | list[str]) -> None:
    held = set(global_codes(session, user_id))
    for code in codes:
        if code not in GLOBAL_CODES or code in held:
            continue
        session.add(UserPermission(user_id=user_id, code=code))


def replace_global(session: Session, user_id: UUID, codes: list[str]) -> None:
    chosen = {code for code in codes if code in GLOBAL_CODES}
    session.execute(delete(UserPermission).where(UserPermission.user_id == user_id))
    for code in sorted(chosen):
        session.add(UserPermission(user_id=user_id, code=code))


def ensure_library_roles(session: Session, kb_id: UUID) -> KbRole:
    admin = session.scalar(
        select(KbRole).where(KbRole.kb_id == kb_id, KbRole.name == ROLE_ADMIN)
    )
    if admin is None:
        admin = KbRole(kb_id=kb_id, name=ROLE_ADMIN, protected=True)
        session.add(admin)
        session.flush()
        _set_codes(session, admin.id, LIBRARY_CODES)
    reader = session.scalar(
        select(KbRole).where(KbRole.kb_id == kb_id, KbRole.name == ROLE_READER)
    )
    if reader is None:
        reader = KbRole(kb_id=kb_id, name=ROLE_READER, protected=False)
        session.add(reader)
        session.flush()
        _set_codes(session, reader.id, READER_CODES)
    return admin


def _set_codes(session: Session, role_id: UUID, codes: set[str]) -> None:
    session.execute(delete(KbRolePermission).where(KbRolePermission.role_id == role_id))
    for code in sorted(codes):
        if code in LIBRARY_CODES:
            session.add(KbRolePermission(role_id=role_id, code=code))


def role_codes(session: Session, role_id: UUID) -> list[str]:
    rows = session.scalars(
        select(KbRolePermission.code).where(KbRolePermission.role_id == role_id)
    ).all()
    return sorted(rows)


def set_role_codes(session: Session, role: KbRole, codes: list[str]) -> None:
    if role.protected and role.name == ROLE_ADMIN:
        _set_codes(session, role.id, LIBRARY_CODES)
        return
    _set_codes(session, role.id, {code for code in codes if code in LIBRARY_CODES})


def add_member(session: Session, kb_id: UUID, user_id: UUID, role_name: str) -> KbRole:
    ensure_library_roles(session, kb_id)
    role = session.scalar(
        select(KbRole).where(KbRole.kb_id == kb_id, KbRole.name == role_name)
    )
    if role is None:
        raise LookupError(role_name)
    member = session.scalar(
        select(KbMember).where(KbMember.kb_id == kb_id, KbMember.user_id == user_id)
    )
    if member is None:
        session.add(KbMember(kb_id=kb_id, user_id=user_id, role_id=role.id))
    else:
        member.role_id = role.id
    return role


def library_has_manager(session: Session, kb_id: UUID) -> bool:
    found = session.scalar(
        select(KbMember.id)
        .join(KbRolePermission, KbRolePermission.role_id == KbMember.role_id)
        .where(KbMember.kb_id == kb_id, KbRolePermission.code == ROLE_MANAGE)
    )
    return found is not None


def managers_remain(session: Session, kb_id: UUID, user_id: UUID, next_role_id: UUID) -> bool:
    """这个人改任下一个角色之后，库里是否还留着能管理角色的人。"""
    rows = session.execute(
        select(KbMember.user_id, KbMember.role_id).where(KbMember.kb_id == kb_id)
    ).all()
    resulting = []
    seen = False
    for member_user, role_id in rows:
        if member_user == user_id:
            resulting.append(next_role_id)
            seen = True
        else:
            resulting.append(role_id)
    if not seen:
        resulting.append(next_role_id)
    managed = set(session.scalars(
        select(KbRolePermission.role_id).where(
            KbRolePermission.role_id.in_(resulting),
            KbRolePermission.code == ROLE_MANAGE,
        )
    ).all())
    return any(role_id in managed for role_id in resulting)
