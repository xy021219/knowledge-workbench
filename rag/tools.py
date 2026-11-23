"""
检索工具模块（LangChain Tool）

把 RAG 检索能力封装成真正的 LangChain Tool，供 Agent 调用。

统一输出格式（每条结果）：
    {
        "content":  文本块内容,
        "metadata": {源信息...},
        "score":    相关度分数 0~1,
        "id":       文本块 ID,
        "source":   来源文件名,
    }

RAG 检索控制（防止上下文撑爆）：
    - max_top_k:     单次检索最大返回条数（默认 5，建议 3-5）
    - min_score:     相似度分数阈值，低于该值的片段丢弃
    - max_content:   单条内容最大字符数，超出截断
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

_NUMBER = re.compile(r"\d+|[零一二三四五六七八九十两]+")

from langchain.tools import tool


def cite(metadata: Dict[str, Any]) -> str:
    """把一次命中写成来源。没有的章、节、页不补。"""
    source = str(metadata.get("source") or "未知来源")
    parts = [source]
    version = metadata.get("version")
    if version not in (None, ""):
        parts.append(f"第{version}版")
    chapter = str(metadata.get("chapter") or "").strip()
    section = str(metadata.get("section") or "").strip()
    if chapter:
        parts.append(chapter)
    if section:
        parts.append(section)
    page = metadata.get("page")
    if page not in (None, ""):
        parts.append(f"第{page}页")
    return " ".join(parts)


def _plain_content(item: dict) -> str:
    """分段给读者看时去掉工具给模型用的方括号来源，只留切片原文。"""
    content = str(item.get("content") or "")
    meta = dict(item.get("metadata") or {})
    if not meta.get("source"):
        meta["source"] = item.get("source") or ""
    prefix = f"[{cite(meta)}] "
    if content.startswith(prefix):
        return content[len(prefix):]
    return content


def _group_hits(hits: list) -> list[tuple[str, list]]:
    groups: list[tuple[str, list]] = []
    index: dict[str, list] = {}
    for item in hits:
        if not isinstance(item, dict):
            continue
        meta = dict(item.get("metadata") or {})
        name = str(meta.get("source") or item.get("source") or "")
        if name not in index:
            bucket: list = []
            index[name] = bucket
            groups.append((name, bucket))
        index[name].append(item)
    return groups


def _format_groups(groups: list[tuple[str, list]]) -> str:
    parts = []
    for _name, grouped in groups:
        body = "\n\n".join(_plain_content(item) for item in grouped)
        labels = []
        for item in grouped:
            meta = dict(item.get("metadata") or {})
            if not meta.get("source"):
                meta["source"] = item.get("source") or ""
            label = cite(meta)
            if label and label not in labels:
                labels.append(label)
        parts.append(body + "\n\n参考来源：" + "、".join(labels))
    answer = "\n\n".join(parts)
    if _quotes_conflict(groups):
        answer += "\n\n两边不一致。"
    return answer


def format_cited_segments(hits: list) -> str | None:
    """两份及以上当前文档时，按文件分段，每段带自己的来源。一份时返回 None。"""
    if not isinstance(hits, list):
        return None
    groups = _group_hits(hits)
    if len(groups) < 2:
        return None
    return _format_groups(groups)


def format_table_citation(hits: list) -> str | None:
    """命中表格时按原文引用，页码留在该表自己的来源上。没有表格时返回 None。"""
    if not isinstance(hits, list):
        return None
    groups = _group_hits(hits)
    has_table = any(
        str((item.get("metadata") or {}).get("content_type") or "") == "table"
        for _name, grouped in groups
        for item in grouped
    )
    if not has_table or not groups:
        return None
    return _format_groups(groups)


def _quotes_conflict(groups: list[tuple[str, list]]) -> bool:
    """同一句话只换了天数或参数时，才算冲突。不同事项的两段原文不算。"""
    texts = [[_plain_content(item) for item in grouped] for _name, grouped in groups]
    for index, left_chunks in enumerate(texts):
        for right_chunks in texts[index + 1:]:
            for left in left_chunks:
                left_numbers = _NUMBER.findall(left)
                if not left_numbers:
                    continue
                left_key = _NUMBER.sub("#", left)
                for right in right_chunks:
                    if left == right:
                        continue
                    if _NUMBER.sub("#", right) == left_key and _NUMBER.findall(right) != left_numbers:
                        return True
    return False


def sources_from_tool_output(tool_output: str) -> List[str]:
    """从检索工具的 JSON 里取来源。未命中时没有来源。"""
    try:
        data = json.loads(tool_output)
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    sources = []
    for item in data:
        if not isinstance(item, dict):
            continue
        meta = dict(item.get("metadata") or {})
        if not meta.get("source"):
            meta["source"] = item.get("source") or ""
        label = cite(meta)
        if label and label not in sources:
            sources.append(label)
    return sources


def location_str(metadata: Dict[str, Any]) -> str:
    """把 chunk 元数据里的章节信息拼成可读标注，如 “第3章 采购流程 / 3.1 采购申请”"""
    chapter = metadata.get("chapter")
    section = metadata.get("section")
    parts = []
    if chapter:
        parts.append(str(chapter))
    if section:
        parts.append(str(section))
    return " / ".join(parts)


@dataclass
class RetrievalResult:
    """单条检索结果（统一输出格式）"""

    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    id: str = ""
    source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """转为普通 dict（可 JSON 序列化）"""
        return {
            "content": self.content,
            "metadata": self.metadata,
            "score": self.score,
            "id": self.id,
            "source": self.source,
        }

    def to_json(self) -> str:
        """转为 JSON 字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False)


def create_retrieval_tool(
    retriever,
    max_top_k: int = 5,
    min_score: float = 0.0,
    max_content: int = 500,
    pipeline_top_k: Optional[int] = None,
):
    """创建 LangChain RAG 检索 Tool

    参数:
        retriever:      Retriever 实例
        max_top_k:      单次检索最大返回条数（限制在 3-5，防止上下文过长）
        min_score:      相似度阈值，低于该值的片段会被过滤（0 表示不过滤）
        max_content:    单条内容最大字符数，超出部分截断
        pipeline_top_k: 传给三层流水线的上下文 K（None = 走 config.retrieve.top_k）
    """

    @tool("rag_retrieve")
    def rag_retrieve(query: str, top_k: Optional[int] = None) -> str:
        """从知识库中检索与问题最相关的文档片段。

        输入一个查询问题，返回按相关度排序的文本块列表（含内容、来源、所在章节、相似度分数）。
        适合回答前先检索参考资料，再基于检索结果回答。
        """
        # ---- RAG 检索控制 ----
        # 1. top_k 上限：防止返回太多内容撑爆上下文
        k = min(top_k or max_top_k, max_top_k)
        if k < 1:
            k = max_top_k

        # 2. 执行检索（走三层流水线：召回/重排/Token 预算，再在工具层截断）
        results = retriever.retrieve(query, top_k=pipeline_top_k)

        # 3. 分数阈值过滤 + 内容截断
        output = []
        for res in results[:k]:
            if res.score < min_score:
                continue
            source = res.metadata.get("source", "未知来源")
            content = res.content
            if max_content and len(content) > max_content:
                content = content[:max_content] + "..."
            content = f"[{cite(res.metadata)}] {content}"
            output.append(
                RetrievalResult(
                    content=content,
                    metadata=res.metadata,
                    score=round(res.score, 4),
                    id=res.metadata.get("id", ""),
                    source=source,
                )
            )

        # 4. 未找到处理：检索不到结果时返回明确的标记，
        #    而不是空数组。Agent 据此决定是否告诉用户"知识库里没有相关信息"。
        if not output:
            return json.dumps(
                {
                    "not_found": True,
                    "message": "知识库中未找到与问题相关的内容",
                    "query": query,
                    "results": [],
                },
                ensure_ascii=False,
                indent=2,
            )

        # 5. 返回 JSON 字符串（Agent 更容易解析）
        return json.dumps(
            [r.to_dict() for r in output],
            ensure_ascii=False,
            indent=2,
        )

    # 挂载检索控制参数（存入 LangChain Tool 原生 metadata 字段）
    rag_retrieve.metadata = {
        "rag_config": {
            "max_top_k": max_top_k,
            "min_score": min_score,
            "max_content": max_content,
        }
    }
    return rag_retrieve
