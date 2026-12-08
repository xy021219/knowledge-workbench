"""阶段 18：追问里的指代，从会话里补齐成一句能检索的问句。

只改**这次送去检索的问句**，不动四步、不动 K、不动阈值。补法用规则，不问模型：

- 认出「刚才说的那个」「它」「上面那个」这类指代说法；
- 从会话里取最近一条**用户**问句，截出前半句当作话题；
- 把话题放在这次问句前面：「年假 刚才说的那个是多少」。

为什么不用模型改写：改写不保证有效（阶段 15 的评测也显示打开变体没有增益），
而这里的指代有一个确定的来源——上一句用户问过的话。规则能做的事不需要模型，
少一次调用、少一条不可控的路径。

为什么不做「替换代词」：替换要先判断「那个」到底指上一句里的哪个词，判断错了
比不补更糟。前置话题不改变原句，用户问的每个字仍在，检索抓错时复盘里也看得出
是哪一句被补过。
"""

from config import config

# 指代说法。命中任意一个才尝试补齐；没有这些词就不动问句。
PRONOUN_MARKERS = (
    "刚才说的那个",
    "刚才那个",
    "刚才说的",
    "上面那个",
    "上面说的",
    "前面说的",
    "前面那个",
    "那个数",
    "它",
    "这个",
    "那个",
)

# 上一句里的疑问词。从**第一个**命中的位置截断，前面那段当作话题。
QUESTION_WORDS = (
    "有没有",
    "是多少",
    "是什么",
    "怎么样",
    "怎么算",
    "怎么",
    "多少",
    "几天",
    "多久",
    "哪些",
    "哪个",
    "什么",
    "如何",
    "是否",
    "呢",
    "吗",
    "吧",
)

# 截断之后还留在首尾的虚词。
EDGE_PARTICLES = " 　的了有是呀啊"


def has_pronoun(query: str) -> bool:
    """这句是不是在指上一轮说过的东西。"""
    text = str(query or "")
    return any(mark in text for mark in PRONOUN_MARKERS)


def previous_question(history) -> str:
    """会话里最近一条用户问句。取不到时返回空串。"""
    for item in reversed(list(history or [])):
        if not isinstance(item, dict):
            continue
        if item.get("role") != "user":
            continue
        text = " ".join(str(item.get("content") or "").split()).strip()
        if text:
            return text
    return ""


def topic_of(question: str) -> str:
    """从一句问句里取出话题。去不干净时返回空串，调用方就退回原句。

    做法是从**第一个疑问词**处截断，只留前半句：问句的主语和限定通常在前面，
    「年假有几天」截成「年假」，「病假有多少天」截成「病假」。
    截完再削掉首尾的虚词。
    """
    text = " ".join(str(question or "").split()).strip()
    if not text:
        return ""
    cut = len(text)
    for word in QUESTION_WORDS:
        index = text.find(word)
        if 0 <= index < cut:
            cut = index
    text = text[:cut].strip(EDGE_PARTICLES)
    # 话题太短说明没取到东西（例如上一句本身就只是「那个呢」）。
    if len(text) < 2:
        return ""
    # 话题本身还是指代说法，等于没取到东西，不能拿它去补下一句。
    if has_pronoun(text):
        return ""
    return text[: config.agent.query_max_chars]


def complete_query(query: str, history) -> str:
    """这次实际送去检索的问句。

    不满足条件时原样返回，调用方据此判断有没有补过。
    """
    text = " ".join(str(query or "").split()).strip()
    if not text:
        return text
    # 对照和按新版由规则先命中，改写问句会让规则匹配不上。
    if "对照" in text or "按新版回答" in text:
        return text
    if not has_pronoun(text):
        return text
    topic = topic_of(previous_question(history))
    if not topic:
        return text
    if topic in text:
        # 原句里已经带了话题，不用补。
        return text
    limit = max(int(getattr(config.agent, "query_max_chars", 0) or 0), 0)
    completed = f"{topic} {text}"
    if limit and len(completed) > limit:
        # 超过检索问句上限就不补，避免被参数校验当成超长拒掉。
        return text
    return completed
