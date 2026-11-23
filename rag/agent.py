"""
Agent 模块（LangChain Agent）

把 RAG 检索封装为 Tool，注册到 LangChain Agent：
    - Agent 根据问题自主决定是否调用检索工具
    - 检索结果作为参考上下文，由 LLM 生成最终回答
    - 支持流式输出

对外接口与 Generator 对齐：
    answer(query)         -> dict  {answer, sources, contexts}
    answer_stream(query)  -> 生成器，yield 文本，return dict
"""

import json
import re
from typing import Dict, Generator, List, Optional

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from config import config
from .retriever import Retriever
from .sim_tools import SIM_TOOLS


# Agent 系统提示词
AGENT_SYSTEM_PROMPT = """你是一个采购智能助手，掌握知识库检索和多个采购工具。

可用工具及使用时机：
1. rag_retrieve —— 知识库检索。回答专业问题前先检索参考资料（如采购制度、合同模板、物料规范）。
2. query_material —— 查询物料主数据。用户问"XX 是什么物料/什么分类/单位是什么"时用。
3. query_material_price —— 查询物料采购价格。用户问"XX 多少钱/采购价/哪家便宜/报价"时用。
4. query_supplier —— 查询供应商信息。用户问"XX 供应商/联系方式/交货期/评级"时用。
5. create_quotation_request —— 发起询价。用户要求"给 XX 询价/要报价"时用。
6. create_purchase_order —— 创建采购订单。用户确认要"下单/采购 XX 数量"时用。
7. list_purchase_orders —— 查询采购订单列表。用户问"有哪些采购订单/下单记录"时用。

工作方式：
1. 先判断用户意图，选择最合适的工具调用。
2. 如果用户的问题涉及知识库内容（采购制度、合同模板、流程规范等），先 rag_retrieve 检索。
3. 涉及价格、供应商时，先查清物料编码和供应商编码，基于工具返回的真实数据回答，不要编造。
4. 创建采购订单前，确认物料、供应商、数量、价格都明确；价格不明时先查报价或询问用户。
5. rag_retrieve 返回的每个片段会带有章节标注（如 [第3章 采购流程 / 3.1 采购申请]），
   回答时可用它说明依据出自文档的哪一章哪一节。
6. 回答清晰、准确，涉及数据时给出具体数值。
7. 回答不要使用 emoji 表情符号，用纯文本 + 表格。

未找到处理：
- 如果 rag_retrieve 返回 not_found=true，说明知识库中没有相关信息，
  请明确告诉用户"根据知识库中的内容，我无法回答这个问题"，
  不要编造答案，也不要用空话敷衍。

记忆边界：
- 对话历史（用户之前的提问和你的回答）是"记忆"，用于理解上下文（如"刚才说的那个"）。
- 文档知识只能通过 rag_retrieve 获取，不要假设对话历史里有文档内容。"""


KNOWLEDGE_SYSTEM_PROMPT = """你是知识库问答助手。

工作方式：
1. 回答文档里的问题前，先调用 rag_retrieve。
2. 文档内容只能通过这个工具获得。对话历史只用来理解上下文，例如「刚才说的那个」。
3. 如果 rag_retrieve 返回 not_found=true，明确告诉用户知识库中没有相关信息，不要编造答案。
4. 检索片段带有章节标注时，可以说明依据出自哪一章哪一节。
5. 回答不要使用 emoji。"""


def adopt_new_version(handed: dict) -> str:
    """协调者按对照专员交来的差异汇总。采用的是新版原文，来源只写新版。"""
    points = list((handed or {}).get("points") or [])
    newer = _newer_version_sources(list((handed or {}).get("sources") or []))
    blocks = []
    for point in points:
        place = " ".join(
            part for part in (
                point.get("new_chapter") or point.get("old_chapter") or "",
                point.get("new_section") or point.get("old_section") or "",
            ) if part
        )
        lines = [place] if place else []
        if point.get("new_text"):
            lines.append("按新版：" + point["new_text"])
        if point.get("old_text"):
            lines.append("旧版原来是：" + point["old_text"])
        if lines:
            blocks.append("\n".join(lines))
    answer = "\n\n".join(blocks)
    if newer:
        answer += "\n\n参考来源：" + "、".join(newer)
    return answer


def _newer_version_sources(sources: list[str]) -> list[str]:
    numbers = []
    for source in sources:
        match = re.search(r"第(\d+)版", source)
        if match:
            numbers.append(int(match.group(1)))
    if not numbers:
        return sources
    newest = max(numbers)
    kept = [source for source in sources if f"第{newest}版" in source]
    return kept or sources


def retrieval_specialist(retriever, query: str) -> str:
    """检索专员只调用现有的 rag_retrieve，把工具结果原样交出去。"""
    tool = retriever.to_tool()
    if getattr(tool, "name", "rag_retrieve") != "rag_retrieve":
        raise RuntimeError("检索专员只能使用 rag_retrieve")
    raw = tool.invoke({"query": query})
    from .tools import sources_from_tool_output

    if tool_output_is_not_found(raw):
        handed = "not_found"
    else:
        handed = sources_from_tool_output(raw)
    handoffs = list(getattr(retriever, "handoffs", []) or [])
    handoffs.append({
        "role": "检索专员",
        "tool": "rag_retrieve",
        "handed": handed,
    })
    retriever.handoffs = handoffs
    return raw


def tool_output_is_not_found(tool_output: str) -> bool:
    """检索工具用 not_found 表示没有命中，而不是空列表。"""
    try:
        data = json.loads(tool_output)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get("not_found") is True


class Agent:
    """基于 LangChain Agent 的知识库问答助手"""

    def __init__(
        self,
        retriever: Retriever,
        max_top_k: int = 5,
        min_score: float = 0.0,
        max_content: int = 500,
        pipeline_top_k: int = None,
        include_sim_tools: bool = True,
    ):
        self.retriever = retriever
        self.max_top_k = max_top_k
        self.min_score = min_score
        self.max_content = max_content
        self.pipeline_top_k = pipeline_top_k
        self.include_sim_tools = include_sim_tools
        self._agent = None

    def tools(self):
        """Gradio 仍带采购模拟工具。问答 API 只注册知识库检索。"""
        rag_tool = self.retriever.to_tool(
            max_top_k=self.max_top_k,
            min_score=self.min_score,
            max_content=self.max_content,
            pipeline_top_k=self.pipeline_top_k,
        )
        if self.include_sim_tools:
            return [rag_tool, *SIM_TOOLS]
        return [rag_tool]

    def _get_agent(self):
        """延迟创建 Agent（首次调用时初始化）"""
        if self._agent is not None:
            return self._agent

        # 1. LLM
        llm = ChatOpenAI(
            model=config.llm.model,
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            temperature=config.llm.temperature,
            max_tokens=config.llm.max_tokens,
        )

        # 3. 上下文压缩中间件（对话过长时压缩历史，防止上下文撑爆）
        #    压缩模型独立配置（.env 的 SUMMARY_*），与主 LLM 分离
        middleware = []
        if config.summary.api_key and "your-api-key" not in config.summary.api_key:
            summary_llm = ChatOpenAI(
                model=config.summary.model,
                api_key=config.summary.api_key,
                base_url=config.summary.base_url,
                temperature=0,
            )
            middleware.append(
                SummarizationMiddleware(
                    model=summary_llm,
                    # 消息数超过 3 条时触发压缩（配合外部只保留最近 3 条历史）
                    trigger=("messages", 3),
                    # 压缩后保留最近 2 条原文，更早的变成摘要
                    keep=("messages", 2),
                )
            )

        # 4. 注册 Agent。问答 API 不带采购模拟工具，提示词也不提它们。
        prompt = AGENT_SYSTEM_PROMPT if self.include_sim_tools else KNOWLEDGE_SYSTEM_PROMPT
        self._agent = create_agent(
            model=llm,
            tools=self.tools(),
            system_prompt=prompt,
            middleware=middleware,
        )
        return self._agent

    def _sources_from_tool_output(self, tool_output: str) -> List[str]:
        """从工具输出中提取来源列表（供 app.py 展示）"""
        from .tools import sources_from_tool_output

        return sources_from_tool_output(tool_output)

    def _extract_sources(self, state: dict) -> List[str]:
        """从 Agent 执行状态中提取检索来源"""
        sources = []
        for msg in state.get("messages", []):
            # 工具调用消息里包含检索结果
            for tool_call in getattr(msg, "tool_calls", None) or []:
                if tool_call.get("name") == "rag_retrieve":
                    args = tool_call.get("args", {})
                    if "query" in args:
                        pass  # 只有查询，来源在 tool 结果里
            # 工具返回消息
            if getattr(msg, "type", "") == "tool":
                content = getattr(msg, "content", "")
                if content:
                    for s in self._sources_from_tool_output(content):
                        if s not in sources:
                            sources.append(s)
        return sources

    def _build_messages(self, query: str, history: Optional[List[Dict[str, str]]] = None):
        """构造 Agent 输入消息

        记忆与 RAG 的边界：
            - history 参数是"对话历史"（记忆），以消息形式注入，供模型理解上下文
            - 文档知识不在 history 里，而是通过 rag_retrieve 工具调用获取
        """
        messages = []
        for item in history or []:
            role = item.get("role", "user")
            content = item.get("content", "")
            if role == "system":
                # 历史摘要（由 SqliteMemoryStore 压缩生成）
                messages.append(("system", content))
            elif role == "assistant":
                messages.append(("ai", content))
            else:
                messages.append(("human", content))
        messages.append(("human", query))
        return messages

    def answer(self, query: str, history: Optional[List[Dict[str, str]]] = None) -> dict:
        """完整的 RAG 问答流程（非流式）

        参数:
            query:   用户问题
            history: 对话历史（记忆），格式 [{"role": "user"/"assistant", "content": "..."}]

        返回 dict:
            answer:  回答文本
            sources: 引用来源列表
            contexts: 检索到的参考片段
        """
        if not query or not query.strip():
            return {"answer": "", "sources": [], "contexts": []}

        agent = self._get_agent()
        state = agent.invoke({"messages": self._build_messages(query.strip(), history)})

        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        answer_text = getattr(last, "content", "") if last else ""

        sources = self._extract_sources(state)
        not_found = any(
            tool_output_is_not_found(getattr(msg, "content", "") or "")
            for msg in messages
            if getattr(msg, "type", "") == "tool"
        )

        return {
            "answer": answer_text,
            "sources": sources,
            "contexts": [],
            "not_found": not_found,
        }

    def answer_stream(
        self,
        query: str,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Generator[str, None, dict]:
        """流式问答（逐字输出）

        agent.stream() 返回节点级 chunk（{'model': ...} / {'tools': ...}），
        其中 model 节点的 messages 里是 AIMessage，累加 content 即流式文本。

        用法:
            gen = agent.answer_stream("什么是RAG？", history=history)
            for chunk_text in gen:
                print(chunk_text, end="")  # 逐块输出
            result = gen.send(None)  # 获取最终结果（含 sources）

        返回:
            生成器，yield 回答文本片段，最后 return 完整结果 dict
        """
        if not query or not query.strip():
            yield ""
            return {"answer": "", "sources": [], "contexts": [], "not_found": False}

        agent = self._get_agent()

        full_answer = ""
        all_sources: List[str] = []
        seen_ai_content = False
        not_found = False

        for chunk in agent.stream(
            {"messages": self._build_messages(query.strip(), history)}
        ):
            # 每个 chunk 是 {节点名: {"messages": [...]}}
            for node, value in chunk.items():
                if not isinstance(value, dict):
                    continue
                msgs = value.get("messages", [])
                for msg in msgs:
                    # 模型节点：AIMessage 的 content 是回答增量
                    if getattr(msg, "type", "") == "ai" and getattr(msg, "content", ""):
                        seen_ai_content = True
                        full_answer += msg.content
                        yield msg.content
                    # 工具节点：ToolMessage 里有检索来源
                    elif getattr(msg, "type", "") == "tool":
                        content = getattr(msg, "content", "") or ""
                        if tool_output_is_not_found(content):
                            not_found = True
                        for s in self._sources_from_tool_output(content):
                            if s not in all_sources:
                                all_sources.append(s)

        # 极端情况：没有任何 AI 内容（可能流式被截断）
        if not seen_ai_content:
            # 回退：用 invoke 拿一次完整回答
            result = self.answer(query, history=history)
            if result["answer"]:
                full_answer = result["answer"]
                yield full_answer
            all_sources = result["sources"]
            not_found = result["not_found"]

        return {
            "answer": full_answer,
            "sources": all_sources,
            "contexts": [],
            "not_found": not_found,
        }
