"""阶段 14：问答编排的图。

批次 1 只把现有编排搬进图。节点调用 `rag.agent` 里已有的函数，答复、状态和移交
与改动前一致。检查点只用进程内的内存实现，不建表，也不写数据库。

图写在代码里，节点是分流、检索、对照、核对。运行中不长出新节点。
"""

import json
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

NOT_FOUND_MESSAGE = "知识库中未找到与问题相关的内容"
SOURCE_MARKER = "\n\n参考来源："


class AnswerState(TypedDict, total=False):
    """一次提问在图上流转的状态。result 是这次提问的返回值。

    handoffs 和 answer_status 也放进状态，续跑时才能接着用，不重跑已经完成的检索。
    """

    ruled: bool
    choice: str
    raw: str | None
    stop: bool
    result: dict
    handoffs: list
    answer_status: str
    segment_answer: str
    degraded: dict
    pending_answer: str | None
    confirmed: bool


def ruled_question(query: str) -> bool:
    """规则先命中。「对照」和「按新版回答」不交给模型改判。"""
    text = query or ""
    return ("按新版回答" in text) or ("对照" in text)


def _emit(piece) -> None:
    """把状态或正文交给外壳。字典是状态，字符串是正文。"""
    get_stream_writer()(piece)


def _grounded_hits(new_hits) -> str:
    """第二次核对用检索原文，不再把模型补写的数字交回去。"""
    from rag.tools import cite

    if not isinstance(new_hits, list) or not new_hits:
        return ""
    parts = []
    for item in new_hits:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content") or "").strip()
        meta = dict(item.get("metadata") or {})
        if not meta.get("source"):
            meta["source"] = item.get("source") or ""
        label = cite(meta)
        prefix = f"[{label}] "
        if content.startswith(prefix):
            content = content[len(prefix):].strip()
        if content:
            parts.append(content + SOURCE_MARKER + label)
    return "\n\n".join(parts)


def build_graph(retriever, query: str, history, *, checkpointer=None):
    """这次提问的图。节点只调用已有函数，不在这里改检索和核对。

    checkpointer 为空时用进程内的内存实现，测试和评测不需要数据库。
    """
    from rag.agent import (
        BLOCKED_ANSWER,
        DEGRADE_NOTICE,
        SKIP_ANSWER,
        accept_or_retry,
        adopt_new_version,
        compose_answer,
        coordinate,
        corpus_from_compare,
        corpus_from_tool_output,
        degrade_fragments,
        retrieval_specialist,
        retrieve_for_question,
        stamp_handoff,
        tool_output_is_not_found,
    )
    from rag.mcp_host import bind_retriever, fetch_compare
    from rag.tools import format_cited_segments, format_table_citation

    def checked(answer: str) -> dict:
        """核对之后的状态和正文，与原来的 emit_checked 一致。"""
        if getattr(retriever, "answer_status", None) == "核对未通过":
            _emit({"status": "核对未通过"})
        _emit(answer)
        return {"answer": answer, "sources": [], "not_found": False}

    def quoted_from(new_raw: str, previous: str) -> str:
        if tool_output_is_not_found(new_raw):
            return previous
        try:
            new_hits = json.loads(new_raw)
        except (TypeError, ValueError):
            return previous
        return (
            format_cited_segments(new_hits)
            or format_table_citation(new_hits)
            or _grounded_hits(new_hits)
            or previous
        )

    def enter(state: AnswerState) -> None:
        """节点之间不共享 contextvar，每个节点进来重新绑定这次的检索器。

        续跑时把已经提交的移交和状态恢复到检索器上，已完成的步骤不重跑。
        """
        bind_retriever(retriever)
        if state.get("handoffs") is not None:
            retriever.handoffs = list(state["handoffs"])
        for key in ("answer_status", "segment_answer", "degraded"):
            if state.get(key) is not None:
                setattr(retriever, key, state[key])

    def snapshot(extra: dict | None = None) -> dict:
        """把这次节点跑完之后的移交和状态一起写进检查点。"""
        out = dict(extra or {})
        out["handoffs"] = list(getattr(retriever, "handoffs", []) or [])
        status = getattr(retriever, "answer_status", None)
        if status:
            out["answer_status"] = status
        segment = getattr(retriever, "segment_answer", None)
        if segment:
            out["segment_answer"] = segment
        degraded = getattr(retriever, "degraded", None)
        if degraded:
            out["degraded"] = degraded
        return out

    def wrap(fn):
        """每个节点进来先恢复上一次提交的移交和状态，出去时一起写进检查点。"""

        def run(state: AnswerState) -> dict:
            enter(state)
            return snapshot(fn(state) or {})

        return run

    def route(state: AnswerState) -> dict:
        if state.get("ruled"):
            _emit({"status": "正在检索"})
            bind_retriever(retriever)
            return {"choice": "ruled"}
        choice = coordinate(retriever, query)
        if choice == "skip":
            retriever.answer_status = "已答复"
            _emit(SKIP_ANSWER)
            return {
                "choice": "skip",
                "stop": True,
                "result": {"answer": SKIP_ANSWER, "sources": [], "not_found": False},
            }
        if choice != "lookup":
            retriever.answer_status = "已答复"
            _emit(BLOCKED_ANSWER)
            return {
                "choice": "blocked",
                "stop": True,
                "result": {"answer": BLOCKED_ANSWER, "sources": [], "not_found": False},
            }
        _emit({"status": "正在检索"})
        bind_retriever(retriever)
        return {"choice": "lookup"}

    def retrieve(state: AnswerState) -> dict:
        if state.get("choice") == "ruled":
            return {"raw": retrieval_specialist(retriever, query)}
        raw = retrieve_for_question(retriever, query, history)
        if getattr(retriever, "answer_status", None) == "超时":
            return {
                "stop": True,
                "result": {
                    "answer": "",
                    "sources": [],
                    "not_found": False,
                    "timed_out": True,
                    "failed": False,
                },
            }
        if raw is None:
            retriever.answer_status = "已答复"
            _emit(BLOCKED_ANSWER)
            return {
                "stop": True,
                "result": {"answer": BLOCKED_ANSWER, "sources": [], "not_found": False},
            }
        return {"raw": raw}

    def compare(state: AnswerState) -> dict:
        store = getattr(retriever, "vector_store", None)
        if not state.get("ruled"):
            return {}
        if store is None or getattr(store, "engine", None) is None:
            return {}
        fetched = fetch_compare(retriever, query)
        if not fetched:
            return {}
        if fetched[0] == "adopt":
            _kind, _compared, handoff = fetched
            answer = adopt_new_version(handoff["handed"])
            handoffs = list(getattr(retriever, "handoffs", []) or [])
            stamp_handoff(handoff, json.dumps(handoff.get("handed") or {}, ensure_ascii=False))
            handoffs.append(handoff)
            retriever.handoffs = handoffs
            _emit({"status": "正在核对"})
            bind_retriever(retriever)
            answer = accept_or_retry(
                retriever,
                query,
                answer,
                corpus_from_compare(handoff["handed"]),
                retry=False,
            )
            if getattr(retriever, "answer_status", None) == "已答复":
                retriever.answer_status = "待确认"
                return {
                    "pending_answer": answer,
                    "stop": True,
                    "result": {
                        "answer": answer,
                        "sources": [],
                        "not_found": False,
                        "pending": True,
                    },
                }
            return {"stop": True, "result": checked(answer)}
        if fetched[0] == "compare":
            _kind, answer, handoff = fetched
            handoffs = list(getattr(retriever, "handoffs", []) or [])
            stamp_handoff(handoff, json.dumps(handoff.get("handed") or {}, ensure_ascii=False))
            handoffs.append(handoff)
            retriever.handoffs = handoffs
            _emit({"status": "正在核对"})
            bind_retriever(retriever)
            answer = accept_or_retry(
                retriever,
                query,
                answer,
                corpus_from_compare(handoff["handed"]),
                retry=False,
            )
            return {"stop": True, "result": checked(answer)}
        return {}

    def notfound(state: AnswerState) -> dict:
        raw = state.get("raw") or ""
        if not tool_output_is_not_found(raw):
            return {}
        retriever.answer_status = "已答复"
        message = json.loads(raw).get("message") or NOT_FOUND_MESSAGE
        _emit({"status": "未找到"})
        _emit(message)
        return {
            "stop": True,
            "result": {"answer": message, "sources": [], "not_found": True},
        }

    def check(state: AnswerState) -> dict:
        raw = state.get("raw") or ""
        try:
            hits = json.loads(raw)
        except (TypeError, ValueError):
            hits = None
        quoted = (
            getattr(retriever, "segment_answer", None)
            or format_cited_segments(hits)
            or format_table_citation(hits)
        )
        if quoted:
            _emit({"status": "正在核对"})
            bind_retriever(retriever)
            answer = accept_or_retry(
                retriever,
                query,
                quoted,
                corpus_from_tool_output(raw),
                retry=True,
                rebuild=lambda new_raw: quoted_from(new_raw, quoted),
                raw=raw,
            )
            return {"stop": True, "result": checked(answer)}

        generated = compose_answer(query, history, raw)
        parts = []
        try:
            while True:
                parts.append(next(generated))
        except StopIteration as stop:
            outcome = stop.value or {}
        else:
            outcome = {}
        if outcome.get("step"):
            handoffs = list(getattr(retriever, "handoffs", []) or [])
            handoffs.append(outcome["step"])
            retriever.handoffs = handoffs
        if outcome.get("failed") and not outcome.get("timed_out"):
            fragments = degrade_fragments(raw)
            retriever.answer_status = "回答模型不可用"
            retriever.degraded = {"notice": DEGRADE_NOTICE, "fragments": fragments}
            return {
                "stop": True,
                "result": {
                    "answer": "",
                    "sources": [],
                    "not_found": False,
                    "failed": True,
                    "degraded": True,
                    "notice": DEGRADE_NOTICE,
                    "fragments": fragments,
                },
            }
        if outcome.get("timed_out"):
            retriever.answer_status = "超时"
            return {
                "stop": True,
                "result": {
                    "answer": "",
                    "sources": [],
                    "not_found": False,
                    "timed_out": True,
                    "failed": False,
                },
            }
        full = outcome.get("answer") or "".join(parts)
        sources = outcome.get("sources") or []
        visible = full
        if sources and SOURCE_MARKER not in full:
            visible = full + SOURCE_MARKER + "、".join(sources)
        _emit({"status": "正在核对"})
        bind_retriever(retriever)
        answer = accept_or_retry(
            retriever,
            query,
            visible,
            corpus_from_tool_output(raw),
            retry=True,
            rebuild=lambda new_raw: quoted_from(new_raw, visible),
            raw=raw,
        )
        if answer == visible:
            _emit(full)
            return {
                "stop": True,
                "result": {
                    "answer": full,
                    "sources": sources,
                    "not_found": bool(outcome.get("not_found")),
                },
            }
        return {"stop": True, "result": checked(answer)}

    def after(node_name: str):
        def pick(state: AnswerState) -> str:
            return "stop" if state.get("stop") else "go"

        return pick

    def confirm_gate(state: AnswerState) -> dict:
        """待确认的暂停点。人点了之后用 Command(resume=...) 接着跑。

        这个节点只读状态、不发工具：续跑时重跑它不会重复检索，也不会重复写移交。
        """
        decision = interrupt({
            "status": "待确认",
            "answer": state.get("pending_answer") or "",
        })
        return {"confirmed": decision == "confirm"}

    def settle(state: AnswerState) -> dict:
        """确认或拒绝之后的结果。确认才把拟答复交出去。"""
        answer = state.get("pending_answer") or ""
        if state.get("confirmed"):
            retriever.answer_status = "已答复"
            return {"stop": True, "result": checked(answer)}
        retriever.answer_status = "待确认"
        return {
            "stop": True,
            "result": {
                "answer": answer,
                "sources": [],
                "not_found": False,
                "pending": True,
            },
        }

    graph = StateGraph(AnswerState)
    graph.add_node("route", wrap(route))
    graph.add_node("retrieve", wrap(retrieve))
    graph.add_node("compare", wrap(compare))
    graph.add_node("notfound", wrap(notfound))
    graph.add_node("check", wrap(check))
    graph.add_node("confirm", wrap(confirm_gate))
    graph.add_node("settle", wrap(settle))
    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route", after("route"), {"stop": END, "go": "retrieve"}
    )
    graph.add_conditional_edges(
        "retrieve", after("retrieve"), {"stop": END, "go": "compare"}
    )
    graph.add_conditional_edges(
        "compare",
        lambda state: "pending" if state.get("pending_answer") else ("stop" if state.get("stop") else "go"),
        {"pending": "confirm", "stop": END, "go": "notfound"},
    )
    graph.add_conditional_edges(
        "notfound", after("notfound"), {"stop": END, "go": "check"}
    )
    graph.add_edge("check", END)
    graph.add_conditional_edges(
        "confirm",
        lambda state: "settle" if state.get("confirmed") is not None else END,
        {"settle": "settle", END: END},
    )
    graph.add_edge("settle", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def resume_answer(retriever, query: str, history, *, checkpointer, thread_id, decision: str):
    """人点确认或拒绝之后，从待确认那个暂停点接着跑。

    续跑要能重新走工具，所以调用方要先 bind_retriever。返回这次的结果；
    续跑不写会话消息，写消息仍由接口负责。
    """
    from langgraph.types import Command

    graph = build_graph(retriever, query, history, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": str(thread_id)}}
    state: dict = {}
    for mode, chunk in graph.stream(
        Command(resume=decision), config, stream_mode=["values"]
    ):
        if mode == "values":
            state = chunk or {}
    if state.get("__interrupt__"):
        # 仍然停在暂停点，这次没接着跑。
        return {
            "answer": state.get("pending_answer") or "",
            "sources": [],
            "not_found": False,
            "pending": True,
        }
    return state.get("result") or {"answer": "", "sources": [], "not_found": False}


def run_answer(retriever, query: str, history, *, checkpointer=None, thread_id=None):
    """运行这一次提问。产出状态和正文，最后用返回值给出这次的结果。

    给了检查点器和 thread_id 就写进 PostgreSQL；两者都没有时用进程内的内存实现。
    thread_id 用 query_trace 那一行的 id，复盘仍以 query_trace 为准。
    """
    graph = build_graph(retriever, query, history, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": str(thread_id or uuid4())}}
    state: dict = {}
    for mode, chunk in graph.stream(
        {"ruled": ruled_question(query)}, config, stream_mode=["custom", "values"]
    ):
        if mode == "custom":
            yield chunk
        else:
            state = chunk or {}
    if state.get("__interrupt__"):
        # 图停在待确认。返回值和现在一样标 pending，卡片仍从 query_trace 还原。
        return {
            "answer": state.get("pending_answer") or "",
            "sources": [],
            "not_found": False,
            "pending": True,
        }
    return state.get("result") or {"answer": "", "sources": [], "not_found": False}
