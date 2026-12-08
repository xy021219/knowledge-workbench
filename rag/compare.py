"""同一文档两个已入库版本的要点。不调用模型，也不新写切片。"""

import re
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from db.models import Chunk, Document, DocumentTag, DocumentVersion
from rag.tools import cite


def version_differences(engine, kb_id, query: str, scope=None):
    """协调者要按新版回答时，只交两个已入库版本的差异。对不上或没有两版就返回 None。"""
    if "按新版回答" not in (query or ""):
        return None
    hint = _document_hint(query)
    if len(hint) < 2:
        return None
    matches = [
        item for item in _documents(engine, kb_id, scope)
        if _span(item) and _hint_matches(item["filename"], hint)
    ]
    if not matches:
        return None
    target = min(matches, key=lambda item: _hint_rank(item["filename"], hint))
    compared = _two_versions(engine, target)
    if not compared:
        return None
    _answer, handoff = compared
    return handoff


def _document_hint(query: str) -> str:
    """取出「新版手册」里的手册。不把「按新版回答」里的回答当成文件名。"""
    start = 0
    while True:
        index = query.find("新版", start)
        if index < 0:
            return ""
        if index > 0 and query[index - 1] == "按":
            start = index + 2
            continue
        rest = query[index + 2:]
        for stop in ("改", "的", "有", "是", "吗", "？", "，", ",", "。", "按", " "):
            cut = rest.find(stop)
            if cut >= 0:
                rest = rest[:cut]
                break
        hint = rest.strip()
        if len(hint) >= 2:
            return hint
        start = index + 2


def _hint_matches(filename: str, hint: str) -> bool:
    return _hint_rank(filename, hint)[0] < 3


def _hint_rank(filename: str, hint: str) -> tuple:
    """全名优先，其次结尾吻合，最后才是开头吻合。同一档取更短的文件名。"""
    stem = Path(filename).stem
    if filename == hint or stem == hint:
        rank = 0
    elif stem.endswith(hint):
        rank = 1
    elif stem.startswith(hint):
        rank = 2
    else:
        rank = 3
    return (rank, len(filename), filename)


def compare_specialist(engine, kb_id, query: str, scope=None):
    """明确要求对照时，只拿已入库正文列差异。看不到检索专员的草稿。"""
    if "对照" not in (query or ""):
        return None
    documents = _documents(engine, kb_id, scope)
    named = _named_documents(query, documents)
    wants_versions = "两个版本" in query or "两版" in query
    version_targets = [item for item in named if _span(item)]
    if wants_versions and version_targets:
        target = max(version_targets, key=lambda item: (len(item["filename"]), item["filename"]))
        return _two_versions(engine, target)
    if len(named) >= 2:
        left, right = sorted(named, key=lambda item: item["filename"])[:2]
        return _two_documents(engine, left, right)
    if len(named) == 1 and _span(named[0]):
        return _two_versions(engine, named[0])
    multi = [item for item in documents if _span(item)]
    if len(named) == 0 and len(multi) == 1:
        return _two_versions(engine, multi[0])
    return None


def _named(query: str, filename: str) -> bool:
    stem = Path(filename).stem
    return filename in query or (len(stem) >= 2 and stem in query)


def _named_documents(query: str, documents: list[dict]) -> list[dict]:
    named = [item for item in documents if _named(query, item["filename"])]
    stems = {item["filename"]: Path(item["filename"]).stem for item in named}
    return [item for item in named if _kept_name(query, item["filename"], stems)]


def _kept_name(query: str, filename: str, stems: dict) -> bool:
    """短名只出现在更长文件名里面时丢掉。问句里单独写了短名就保留。"""
    stem = stems[filename]
    longer = [
        other for other in stems.values()
        if other != stem and len(other) > len(stem) and stem in other
    ]
    if not longer or len(stem) < 2:
        return True
    start = 0
    while True:
        index = query.find(stem, start)
        if index < 0:
            return False
        if not _covered_by_longer(query, index, len(stem), longer):
            return True
        start = index + 1


def _covered_by_longer(query: str, index: int, length: int, longer: list[str]) -> bool:
    end = index + length
    for other in longer:
        scan = 0
        while True:
            found = query.find(other, scan)
            if found < 0 or found > index:
                break
            if found + len(other) >= end:
                return True
            scan = found + 1
    return False


def _span(document: dict) -> bool:
    return len(document["versions"]) >= 2


def _documents(engine, kb_id, scope) -> list[dict]:
    with Session(engine) as session:
        rows = session.scalars(
            select(Document).where(
                Document.kb_id == kb_id,
                Document.deleted_at.is_(None),
            )
        ).all()
        if scope and scope[0] == "document":
            rows = [row for row in rows if row.filename == scope[1]]
        elif scope and scope[0] == "tag":
            tagged = set(session.scalars(
                select(DocumentTag.document_id).where(
                    DocumentTag.kb_id == kb_id,
                    DocumentTag.name == scope[1],
                )
            ).all())
            rows = [row for row in rows if row.id in tagged]
        found = []
        for row in rows:
            versions = session.scalars(
                select(DocumentVersion)
                .where(
                    DocumentVersion.document_id == row.id,
                    DocumentVersion.status == "ready",
                )
                .order_by(DocumentVersion.version_no)
            ).all()
            found.append({
                "filename": row.filename,
                "versions": [
                    {"id": item.id, "version_no": item.version_no, "is_current": bool(item.is_current)}
                    for item in versions
                ],
            })
        return found


def _chunks(session, version_id):
    return session.scalars(
        select(Chunk).where(Chunk.version_id == version_id).order_by(Chunk.page, Chunk.id)
    ).all()


def _two_versions(engine, document: dict):
    versions = document["versions"]
    old, new = versions[0], versions[-1]
    with Session(engine) as session:
        points = compare_points(_chunks(session, old["id"]), _chunks(session, new["id"]))
    if not points:
        return None
    return _package(
        document["filename"],
        f"{document['filename']} 第{old['version_no']}版",
        f"{document['filename']} 第{new['version_no']}版",
        old["version_no"],
        new["version_no"],
        points,
    )


def _two_documents(engine, left: dict, right: dict):
    left_current = next((item for item in left["versions"] if item["is_current"]), None)
    right_current = next((item for item in right["versions"] if item["is_current"]), None)
    if left_current is None or right_current is None:
        return None
    with Session(engine) as session:
        points = compare_points(
            _chunks(session, left_current["id"]),
            _chunks(session, right_current["id"]),
        )
    if not points:
        return None
    return _package(
        left["filename"],
        f"{left['filename']} 第{left_current['version_no']}版",
        f"{right['filename']} 第{right_current['version_no']}版",
        left_current["version_no"],
        right_current["version_no"],
        points,
        right_filename=right["filename"],
    )


def _package(filename, left_label, right_label, left_no, right_no, points, right_filename=None):
    blocks = []
    sources = []
    for point in points:
        place = " ".join(
            part for part in (
                point["old_chapter"] or point["new_chapter"],
                point["old_section"] or point["new_section"],
            ) if part
        )
        lines = [place] if place else []
        if point["old_text"]:
            lines.append(f"{left_label}：{point['old_text']}")
            sources.append(cite({
                "source": filename,
                "version": left_no,
                "chapter": point["old_chapter"],
                "section": point["old_section"],
            }))
        if point["new_text"]:
            lines.append(f"{right_label}：{point['new_text']}")
            sources.append(cite({
                "source": right_filename or filename,
                "version": right_no,
                "chapter": point["new_chapter"],
                "section": point["new_section"],
            }))
        blocks.append("\n".join(lines))
    answer = "\n\n".join(blocks)
    if sources:
        answer += "\n\n参考来源：" + "、".join(sources)
    return answer, {
        "role": "对照专员",
        "tool": "compare_points",
        "handed": {"points": points, "sources": sources},
        "by": "规则",
        "arguments": {},
        "executed": True,
    }


def compare_points(old_chunks, new_chunks) -> list[dict]:
    """按章节配对。正文相同的不列出。只有一边有的，另一边章节留空。"""
    old_groups = _group(old_chunks)
    new_groups = _group(new_chunks)
    points = []
    for key in sorted(set(old_groups) | set(new_groups)):
        old_text = "\n".join(old_groups.get(key, [])).strip()
        new_text = "\n".join(new_groups.get(key, [])).strip()
        if old_text == new_text:
            continue
        chapter, section = key
        points.append({
            "old_chapter": chapter if old_text else "",
            "new_chapter": chapter if new_text else "",
            "old_section": section if old_text else "",
            "new_section": section if new_text else "",
            "old_text": old_text,
            "new_text": new_text,
        })
    return points


def still_current(engine, kb_id, sources: list[str]) -> list[str]:
    """挑出已经不是当前版的来源。确认之前调用，换过版就不再采用。

    来源里的「文件名 第N版」是当时采用的版本。文件名对不上库里的文档、
    或者这一版已经不是当前版，都算失效。没有版本号时按整份文档的当前版判断。
    """
    checked: list[str] = []
    for source in sources or []:
        name, version = _source_version(source)
        if not name:
            continue
        if not _is_current(engine, kb_id, name, version):
            checked.append(source)
    return checked


def _source_version(source: str) -> tuple[str, int | None]:
    match = re.match(r"^(.*?)\s*第(\d+)版", str(source or "").strip())
    if match:
        return match.group(1).strip(), int(match.group(2))
    head = str(source or "").split()
    return (head[0], None) if head else ("", None)


def _is_current(engine, kb_id, filename: str, version_no: int | None) -> bool:
    with Session(engine) as session:
        document = session.scalar(
            select(Document).where(
                Document.kb_id == kb_id,
                Document.filename == filename,
                Document.deleted_at.is_(None),
            )
        )
        if document is None:
            return False
        row = session.scalar(
            select(DocumentVersion).where(
                DocumentVersion.document_id == document.id,
                DocumentVersion.status == "ready",
                DocumentVersion.is_current.is_(True),
            )
        )
        if row is None:
            return False
        return version_no is None or row.version_no == version_no


def _group(chunks) -> dict[tuple[str, str], list[str]]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for chunk in chunks:
        chapter = str(getattr(chunk, "chapter", "") or "").strip()
        section = str(getattr(chunk, "section", "") or "").strip()
        text = str(getattr(chunk, "content", "") or "").strip()
        if not text:
            continue
        grouped.setdefault((chapter, section), []).append(text)
    for texts in grouped.values():
        texts.sort()
    return grouped
