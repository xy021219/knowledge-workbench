"""
文本切分模块

这是 RAG 中非常关键的一步。
大模型的上下文窗口有限，而且把整篇长文塞进去既贵又容易跑偏。
所以我们需要把文档切成一个个小块（chunk），只把最相关的几块喂给模型。

切分策略：官方 RecursiveCharacterTextSplitter 的递归字符切分
    依次尝试按 段落(\\n\\n) -> 换行(\\n) -> 句号(。) -> 分号 -> 空格 -> 字符 来切分，
    尽量保持语义完整性，同时控制每块不超过 chunk_size。

标题感知（以"章节"为第一层切分边界）：
    在调用切分器之前，先用正则把文档里的标题行提取出来，例如：
        "第3章 采购流程"、"一、总则"、"1.1 适用范围"、"3.2.1 询价"
    然后以标题行为边界，把文档切成一节一节（标题与其正文始终在同一节内），
    再对每一节单独做递归字符切分。这样：
        - 标题永远不会与正文被切散
        - 长章节内部依然能按段落/句子平衡地切成多块

标题元数据（metadata）：
    切分时维护标题之间的层叠关系（第 3 章 -> 3.1 -> 3.1.1），
    每个 Chunk 都会带上它所在章节的元数据：
        {"chapter": "第3章 采购流程", "section": "3.1 采购申请"}
    检索时这些信息会作为上下文传给大模型，提升回答的准确性。

chunk_overlap 的作用：
    相邻块之间保留一段重叠文字，避免一句话被切断导致信息丢失。
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .document_loader import Document


@dataclass
class Chunk:
    """切分后的文本块"""
    content: str
    metadata: dict  # 继承自原文档的元数据


# 标题正则（编译一次，模块级复用）
# 匹配整行标题：行首允许 markdown 井号（# 一、总则）和空白；
# 行尾允许存在孤立的 "#" 与空白。标题文本最多 40 字。
_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:"                       # 可选 markdown 标题符号
    r"(?:第[0-9一二三四五六七八九十百千万]+[章节篇部分卷])\s*[、.．:：]?\s*[^\n#]{1,40}"  # 第X章/节/篇…
    r"|(?:[0-9一二三四五六七八九十]{1,3}(?:\.[0-9]{1,3}){0,2})\s*[、.．]\s*[^\n#]{1,40}"  # 3.2.1 / 一、/ 1.
    r"|(?:[（(][0-9一二三四五六七八九十]{1,3}[）)])\s*[^\n#]{1,40}"                        # （一）…
    r")\s*#?\s*$",
    re.MULTILINE,
)

# 各类标题的前缀（决定它是"章"还是"节"）
_CHAPTER_RE = re.compile(r"^\s*(?:#{1,6}\s*)?第([0-9一二三四五六七八九十百千万]+)[章节篇部分卷]")
_CN_ENUM_RE = re.compile(r"^\s*(?:#{1,6}\s*)?([一二三四五六七八九十]{1,3})[、.．]")
_PAREN_RE = re.compile(r"^\s*(?:#{1,6}\s*)?[（(][0-9一二三四五六七八九十]{1,3}[）)]")

# 阿拉伯编号链（1 / 1.1 / 1.2.3）：只吃连续"数字.数字"串
_ARABIC_CHAIN_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(\d{1,3}(?:\.\d{1,3}){0,2})")

# 去掉 markdown 井号前缀
_MD_PREFIX_RE = re.compile(r"^\s*(?:#{1,6}\s*)?")

# 中文数字转阿拉伯数字用
_CN_NUM_MAP = dict(zip("一二三四五六七八九十", range(1, 11)))


def _to_arabic(num: str) -> int:
    """中文数字转阿拉伯数字，支持 一~九十九；非数字返回 0"""
    if not num:
        return 0
    total = 0
    for ch in num:
        if ch in _CN_NUM_MAP:
            total = total * 10 + _CN_NUM_MAP[ch]
        elif ch == "十":
            total = (total or 1) * 10
    return total


def _parse_arabic(line: str) -> Optional[List[str]]:
    """解析行首的阿拉伯编号，返回分段列表，如 "1.1 目的" -> ["1", "1"]；不是编号则 None

    注意：编号链会吞掉内部的小数点（1.1 中的 . 是层级分隔符），
    而顶层编号后的分隔符（如 "1. 总则" 中的 .）不会被吞，
    因为它后面跟的不是数字。
    """
    m = _ARABIC_CHAIN_RE.match(line)
    if not m:
        return None
    return m.group(1).split(".")


def _extract_headings(text: str) -> List[str]:
    """用正则提取文档中的标题行（保持出现顺序）"""
    return [m.group(0).strip() for m in _HEADING_RE.finditer(text)]


def _clean_heading(heading: str) -> str:
    """去掉标题行首的 markdown 井号与空白"""
    return _MD_PREFIX_RE.sub("", heading).strip()


def _update_heading_meta(state: Dict[str, str], heading: str) -> Dict[str, str]:
    """上下文感知的层叠：根据当前打开的章节，决定新标题是"章"还是"节"

    内部约定 state 额外带 "_cid"（当前章节标识），用于判断编号是否换章：
        cN          —— 来自"第N章"
        aN          —— 来自顶层阿拉伯编号 "N. 标题"
        aN.M.M2…    —— 文档没有显式章节、由 "N.M…" 推断出的章（记录首个标题的完整编号链）
        cn          —— 来自顶层中文枚举 "一、标题"

    规则：
        第X章 …            -> 新章（重置节）
        N.M… 阿拉伯编号      -> 已有显式/推断章时：
                                - 若编号首段与当前章不同（如 2.x 在 1.x 章之后）-> 换新章
                                - 若章节来自推断（a 开头）且编号链在第 2 段分叉
                                  （如 3.2.1 -> 3.3，2 变 3）-> 视作新章
                                - 否则挂当前章下作节
        N. 顶层阿拉伯编号     -> 新章
        一、二、… 中文枚举    -> 已有章打开时视为节；否则作为顶层章
        （一）…             -> 一律视为节
    """
    clean = _clean_heading(heading)
    cid = state.get("_cid", "")

    m = _CHAPTER_RE.match(heading)
    if m:
        n = _to_arabic(m.group(1)) or m.group(1)
        return {"chapter": clean, "section": None, "_cid": f"c{n}"}

    segs = _parse_arabic(heading)
    if segs is not None:
        first = segs[0]
        if len(segs) == 1:
            # 顶层阿拉伯编号（如 "1. 总则" / "1、总则"）
            return {"chapter": clean, "section": None, "_cid": f"a{first}"}
        # 多级编号
        if not cid:
            # 文档开头没有显式章，首个 N.M 用 N 起章
            return {"chapter": first, "section": clean, "_cid": f"a{'.'.join(segs)}"}
        if cid.startswith("a") and cid[1:].split(".")[0] != first:
            # 首段编号变化：换章（如 1.1 之后出现 2.1）
            return {"chapter": first, "section": clean, "_cid": f"a{'.'.join(segs)}"}
        if cid.startswith("a") and len(cid[1:].split(".")) >= 2:
            # 推断章内部：比较第二个层级
            prev_segs = cid[1:].split(".")
            if len(segs) >= 2 and prev_segs[1] != segs[1]:
                # 3.2.1 -> 3.3：第 2 段变化。推断章没有真正的章标题，
                # 把分叉后的标题自身作为新章，避免全篇都归到同一个顶层数字下。
                return {"chapter": clean, "section": None, "_cid": f"a{'.'.join(segs)}"}
        return {
            "chapter": state.get("chapter"),
            "section": clean,
            "_cid": cid,
        }

    if _CN_ENUM_RE.match(heading):
        # 已有章打开 -> 作为章内小节；否则作为顶层章（一、二、三、 结构的文档）
        if state.get("chapter"):
            return {"chapter": state["chapter"], "section": clean, "_cid": cid}
        return {"chapter": clean, "section": None, "_cid": "cn"}

    if _PAREN_RE.match(heading):
        return {"chapter": state.get("chapter"), "section": clean, "_cid": cid}

    return {"chapter": state.get("chapter"), "section": clean, "_cid": cid}


class TextSplitter:
    """标题感知的递归字符文本切分器（基于 RecursiveCharacterTextSplitter）"""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # 递归字符切分：段落 -> 换行 -> 句号 -> 分号 -> 空格 -> 字符
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "；", "！", "？", " ", ""],
            keep_separator="end",  # 分隔符留在块尾，保住句末标点
        )

    def split(self, document: Document) -> List[Chunk]:
        """将一个 Document 切分为多个 Chunk（每块带所在章节的元数据）"""
        blocks = list(getattr(document, "blocks", None) or [])
        if not blocks:
            return self._split_text(document.content, document.metadata, None, "text", {})
        chunks: List[Chunk] = []
        meta_state: Dict[str, str] = {}
        for block in blocks:
            kind = block.get("content_type") or "text"
            page = block.get("page")
            text = block.get("content") or ""
            if kind == "table":
                cleaned = text.strip()
                if not cleaned:
                    continue
                meta = document.metadata.copy()
                meta.update(meta_state)
                meta["content_type"] = "table"
                if page is not None:
                    meta["page"] = page
                chunks.append(Chunk(content=cleaned, metadata=meta))
                continue
            chunks.extend(self._split_text(text, document.metadata, page, "text", meta_state))
        return chunks

    def _split_text(self, text: str, base_meta: dict, page, content_type: str, meta_state: Dict[str, str]) -> List[Chunk]:
        """按标题切一段正文。meta_state 在块之间传递，表格才能带上前面的章节。"""
        sections = self._group_sections(text)
        chunks: List[Chunk] = []
        for heading, body in sections:
            if heading:
                new_state = _update_heading_meta(meta_state, heading)
                # 新章（返回 section: None）时清除上一章残留的 section 字段
                if new_state.get("section") is None:
                    meta_state.pop("section", None)
                    new_state.pop("section", None)
                meta_state.update(new_state)
                # 标题行引导该节正文：标题永远与内容同块，不会被切散
                section_text = f"{heading}\n{body}" if body.strip() else heading
            else:
                section_text = body

            if not section_text.strip():
                continue

            for piece in self._splitter.split_text(section_text):
                if not piece.strip():
                    continue
                meta = base_meta.copy()
                meta.update(meta_state)
                meta["content_type"] = content_type
                if page is not None:
                    meta["page"] = page
                chunks.append(Chunk(content=piece.strip(), metadata=meta))

        return chunks

    def split_documents(self, documents: List[Document]) -> List[Chunk]:
        """批量切分多个文档"""
        all_chunks = []
        for doc in documents:
            all_chunks.extend(self.split(doc))
        return all_chunks

    # ---------- 内部辅助 ----------

    @staticmethod
    def _group_sections(text: str) -> List[Tuple[Optional[str], str]]:
        """按标题行把正文分组，返回 [(标题 or None, 该节正文)]"""
        groups: List[Tuple[Optional[str], str]] = []
        cur_heading: Optional[str] = None
        cur_lines: List[str] = []

        for raw in text.split("\n"):
            stripped = raw.strip()
            if stripped and _HEADING_RE.match(stripped):
                # 遇到新标题：收尾上一节
                if cur_heading is not None or any(l.strip() for l in cur_lines):
                    groups.append((cur_heading, "\n".join(cur_lines).strip()))
                cur_heading = stripped
                cur_lines = []
            else:
                cur_lines.append(raw)

        if cur_heading is not None or any(l.strip() for l in cur_lines):
            groups.append((cur_heading, "\n".join(cur_lines).strip()))
        return groups
