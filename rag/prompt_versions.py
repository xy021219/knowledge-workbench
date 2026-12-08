"""阶段 17：提示词版本。

版本号与提示词文本放在一起，改文本必须同时改数字。`PROMPT_DIGESTS` 是文本的
哈希前八位，测试用它守住「改文本不改数字」这件事——文本变了而版本号没变时，
哈希断言会失败。

这里只做记录。版本号写进 `query_trace.steps.handoffs` 的 `prompt_version`，
旧提问不回填当前值。
"""

import hashlib

# 每处说明一个版本号。改提示词正文时，这里的数字加一，下面的摘要一起改。
# 前四项在产品问答路径上；后三项不在（Gradio 的采购助手、旧 Generator），
# 登记它们是为了将来启用时不会出现「未登记」。
PROMPT_VERSIONS = {
    "compose": 1,
    "knowledge": 1,
    "rag_tool": 1,
    "compare_tool": 1,
    "rerank": 1,
    "summary": 1,
    "generate": 1,
    "agent_sim": 1,
}


def _digest(text: str) -> str:
    """提示词文本的指纹，取前八位十六进制。"""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:8]


def compose_fingerprint() -> str:
    from rag.agent import COMPOSE_SYSTEM_PROMPT

    return _digest(COMPOSE_SYSTEM_PROMPT)


def knowledge_fingerprint() -> str:
    from rag.agent import KNOWLEDGE_SYSTEM_PROMPT

    return _digest(KNOWLEDGE_SYSTEM_PROMPT)


def rag_tool_fingerprint() -> str:
    from rag.mcp_server import RAG_DESCRIPTION

    return _digest(RAG_DESCRIPTION)


def compare_tool_fingerprint() -> str:
    from rag.mcp_server import COMPARE_DESCRIPTION

    return _digest(COMPARE_DESCRIPTION)


def rerank_fingerprint() -> str:
    from rag.reranker import RERANK_SYSTEM_PROMPT

    return _digest(RERANK_SYSTEM_PROMPT)


def summary_fingerprint() -> str:
    from rag.memory import SUMMARY_PROMPT

    return _digest(SUMMARY_PROMPT)


def generate_fingerprint() -> str:
    from rag.generator import SYSTEM_PROMPT

    return _digest(SYSTEM_PROMPT)


def agent_sim_fingerprint() -> str:
    from rag.agent import AGENT_SYSTEM_PROMPT

    return _digest(AGENT_SYSTEM_PROMPT)


# 版本号对应的文本指纹。文本一改，这里就与上面的指纹不一致。
PROMPT_DIGESTS = {
    "compose": "124b344e",
    "knowledge": "617a8107",
    "rag_tool": "abc7dd81",
    "compare_tool": "c823025f",
    "rerank": "a1e42b6d",
    "summary": "be1ed477",
    "generate": "98161069",
    "agent_sim": "ea8d3564",
}


class UnknownPromptName(KeyError):
    """请求了一个没有登记的说明名。宁可报错，也不往 trace 里写一个编造的版本号。"""


def prompt_version(*parts: str) -> str:
    """把几处说明拼成一个版本串，例如 `knowledge:1+rag_tool:1`。

    没给任何部分时返回空串——表示这一步没有用提示词。
    给了未登记的名字时抛 `UnknownPromptName`：`名字:0` 会让人以为那一版确实叫 0，
    而实际是漏了登记，写进 trace 就变成一条错数据。
    """
    names = [str(item) for item in parts if item]
    if not names:
        return ""
    unknown = [name for name in names if name not in PROMPT_VERSIONS]
    if unknown:
        raise UnknownPromptName(
            "未登记的提示词名：" + "、".join(unknown)
            + "。先把它加进 PROMPT_VERSIONS 和 PROMPT_DIGESTS。"
        )
    return "+".join(f"{name}:{PROMPT_VERSIONS[name]}" for name in names)


def safe_prompt_version(*parts: str) -> str:
    """写 trace 用的版本串。名字没登记时不写一个假版本，而是留 `unregistered`。

    这和 `prompt_version` 的分工：函数本身对未知名报错（开发和测试时会立刻发现），
    但已经跑在产品路径上的调用点不该因为观测字段把提问弄挂，所以这里兜一层。
    留的标记一眼能看出「这里有名字没登记」，比 `:0` 诚实。
    """
    try:
        return prompt_version(*parts)
    except UnknownPromptName:
        return "unregistered"


def describe_versions() -> dict:
    """当前各处版本号与文本指纹，供测试和排查查看。"""
    readers = {
        "compose": compose_fingerprint,
        "knowledge": knowledge_fingerprint,
        "rag_tool": rag_tool_fingerprint,
        "compare_tool": compare_tool_fingerprint,
        "rerank": rerank_fingerprint,
        "summary": summary_fingerprint,
        "generate": generate_fingerprint,
        "agent_sim": agent_sim_fingerprint,
    }
    return {
        name: {"version": PROMPT_VERSIONS[name], "digest": reader()}
        for name, reader in readers.items()
    }
