"""阶段 15：检索前的问句变体。

只产生问句字符串，不改四步。原句永远在第一位，也永远参与检索。
总开关关闭时这里只返回原句一句，不做任何改写，也不调用模型。
"""

from config import config

RULE_QUERIES = ("对照", "按新版回答")


def variant_queries(query: str, *, model=None) -> list[str]:
    """这次提问要用来检索的问句。第一句永远是用户原句。

    关闭时只返回原句。打开时按开关补上改写、退一步提问的句子，
    条数受 `query_variant.multi_limit` 约束，原句不因为超限被挤掉。
    """
    return [item["text"] for item in labelled_queries(query, model=model)]


def labelled_queries(query: str, *, model=None) -> list[dict]:
    """和 `variant_queries` 一样，但每条带上角色：原句、改写或泛化。

    角色用来给复盘标明这一句是哪一种变体，不改检索行为。
    """
    text = (query or "").strip()
    if not text:
        return []
    section = config.query_variant
    if not section.enabled:
        return [{"text": text, "role": "原句"}]
    if any(mark in text for mark in RULE_QUERIES):
        # 对照和按新版仍由规则先命中，不在这里改写问句。
        return [{"text": text, "role": "原句"}]

    collected = [{"text": text, "role": "原句"}]
    if section.rewrite:
        rewritten = rewrite_query(text, model=model)
        if rewritten:
            collected.append({"text": rewritten, "role": "改写"})
    if section.step_back:
        stepped = step_back_query(text, model=model)
        if stepped:
            collected.append({"text": stepped, "role": "泛化"})

    return _dedupe_capped(collected, section.multi_limit)


def rewrite_query(query: str, *, model=None) -> str:
    """把口语问句收成一句更接近章节标题的话。失败或超长时返回空串。"""
    section = config.query_variant
    answer = _ask_model(
        "把下面这句口语问句改写成一句更接近文档章节标题的问句，只输出这一句，不要解释。\n"
        f"问句：{query}",
        model=model,
    )
    answer = " ".join(answer.split()).strip("。 ")
    if not answer:
        return ""
    limit = max(int(section.rewrite_max_chars or 0), 0)
    if limit and len(answer) > limit:
        return ""
    if answer == query:
        return ""
    return answer


def step_back_query(query: str, *, model=None) -> str:
    """先问一句更泛的概念句。配置里写了就用它，没写才问模型。失败时返回空串。"""
    section = config.query_variant
    fixed = " ".join(str(section.step_back_text or "").split()).strip()
    if fixed:
        return "" if fixed == query else fixed
    answer = _ask_model(
        "把下面这句具体问题退一步，改问一个更泛的概念问题，只输出这一句，不要解释。\n"
        f"问题：{query}",
        model=model,
    )
    answer = " ".join(answer.split()).strip("。 ")
    if not answer or answer == query:
        return ""
    return answer


def _dedupe_capped(items: list[dict], limit) -> list[dict]:
    """按文本去重并截到上限。原句在第一位，不会被挤掉。"""
    try:
        cap = int(limit)
    except (TypeError, ValueError):
        cap = 0
    if cap <= 0:
        cap = len(items) or 1
    seen: list[dict] = []
    texts: set[str] = set()
    for item in items:
        text = " ".join(str(item.get("text") or "").split()).strip()
        if not text or text in texts:
            continue
        texts.add(text)
        seen.append({"text": text, "role": item.get("role") or "原句"})
        if len(seen) >= cap:
            break
    if seen:
        return seen
    return items[:1]


def _ask_model(prompt: str, *, model=None) -> str:
    """问一句。模型不可用或返回空串时退回空串，不让提问失败。"""
    if model is None:
        model = _route_model
    try:
        return str(model(prompt) or "")
    except Exception:
        return ""


def _route_model(prompt: str) -> str:
    """借分流的 key，不借用主回答或 Embedding 的 key。"""
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=config.route.model,
        api_key=config.route.api_key,
        base_url=config.route.base_url,
        temperature=0,
        extra_body={"thinking": {"type": "disabled"}},
    )
    message = llm.invoke([HumanMessage(content=prompt)])
    return str(getattr(message, "content", "") or "")
