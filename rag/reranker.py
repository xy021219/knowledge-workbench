"""
LLM API Reranker（精排）模块

这是"重排 K"层：把召回阶段拿到的候选片段，交给一个"打分 LLM"
逐条判断"这段内容是否真的回答了用户的问题"，输出 0~10 的分数，
再按分数精排，把真正相关的排到前面。

为什么用 LLM 打分而不是复用向量相似度？
    向量相似度衡量的是"语义相近"，但"相近"不等于"能回答问题"。
    比如用户问"付款流程"，向量可能召回"发票付款条款"里含"付款"的段落，
    而 LLM 能理解提问意图，对每条候选给出更贴合问题的判断。

实现要点：
    - 复用 OpenAI 兼容端点（与 config.llm 同体系，RERANK_* 为空时自动沿用主 LLM）
    - 每批最多打分 batch_size 条候选，避免单次请求过长
    - 要求 LLM 只输出 JSON（{"reasons": [...], "scores": [...]}），可稳定解析
    - 某批失败时按 retries 重试；仍失败则保留该批原顺序，不中断整条链路
"""

import json
import re
import threading
from typing import List

from config import config
from .tools import location_str
from .vector_store import SearchResult


# 打分指令：让 LLM 对每条候选输出 0~10 整数分和一句话理由
RERANK_SYSTEM_PROMPT = """你是一个专业的文档相关性打分器。你的任务：判断给定的【候选片段】是否真的能回答【用户问题】。

打分标准（0~10 分）：
- 9~10：片段直接回答了问题，含明确答案
- 6~8：片段与问题高度相关，能提供关键依据或部分答案
- 3~5：片段沾边，但只是背景或部分相关
- 1~2：片段提及了问题中的词，但内容与问题无关
- 0：完全无关

要求：
1. 只输出一个 JSON 对象，不要输出任何其他文字。
2. JSON 格式固定为：{"scores": [0到10的整数，与候选一一对应], "reasons": ["每条的一句话理由", ...]}
3. scores 和 reasons 的长度必须与候选片段数量完全一致。"""


def _strip_code_fence(text: str) -> str:
    """去掉 LLM 可能输出的 ```json ... ``` 代码围栏"""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class LLMReranker:
    """基于 LLM API 的候选精排器"""

    def __init__(self):
        self._client = None
        self._model = None
        # 每线程一个客户端。和 rag/embedding.py 同一个原因：这个精排器实例
        # 被 MCP 服务的多个工作线程共用，OpenAI SDK 的连接池不保证跨线程安全。
        self._local = threading.local()

    def _get_client(self) -> "OpenAI":
        """延迟创建打分 LLM 客户端（RERANK_* 为空时沿用主 LLM 配置）

        客户端按线程取。关掉 keep-alive 的理由和嵌入那边一样：线程会被复用，
        空闲连接会被对端先关掉，复用死连接会报 SSL EOF。
        """
        client = getattr(self._local, "client", None)
        if client is not None:
            return client
        import httpx
        from openai import OpenAI

        client = OpenAI(
            api_key=config.rerank.api_key or config.llm.api_key,
            base_url=config.rerank.base_url or config.llm.base_url,
            http_client=httpx.Client(limits=httpx.Limits(max_keepalive_connections=0)),
        )
        self._local.client = client
        self._model = config.rerank.model or config.llm.model
        return client

    def rerank(self, query: str, candidates: List[SearchResult]) -> List[SearchResult]:
        """对候选片段按"能否回答问题"打分精排

        参数:
            query:       用户问题
            candidates:  召回阶段产出的候选池（含完整 content 与 metadata）

        返回:
            按精排分倒序的 SearchResult 列表。
            打分结果写入 metadata["rerank_score"] / metadata["rerank_reason"]，
            score 字段也更新为精排分（0~10 归一化到 0~1），便于统一阈值过滤。
        """
        if not candidates or not config.rerank.enabled:
            return candidates

        results: List[SearchResult] = []
        batch_size = max(1, config.rerank.batch_size)
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start : start + batch_size]
            scores, reasons = self._score_batch(query, batch)
            for res, sc, reason in zip(batch, scores, reasons):
                # 归一化到 0~1 并附加原始信息
                res.metadata["rerank_score"] = sc
                res.metadata["rerank_reason"] = reason
                res.metadata["rerank_raw"] = sc
                res.score = round(sc / 10.0, 4)
                results.append(res)

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def _score_batch(self, query: str, batch: List[SearchResult]):
        """给一批候选打分；失败按 retries 重试，仍失败则整批给 0 分并保序"""
        client = self._get_client()
        user_prompt = self._build_prompt(query, batch)
        last_err: Exception | None = None
        for _ in range(config.rerank.retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": RERANK_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=config.rerank.temperature,
                    max_tokens=config.rerank.max_tokens,
                )
                text = resp.choices[0].message.content or ""
                scores, reasons = self._parse_response(text, len(batch))
                return scores, reasons
            except Exception as e:  # 网络/解析失败等，记录后重试
                last_err = e
        # 全部重试失败：给整批打 0 分，保序放回（保证链路不中断）
        print(f"[Reranker] 打分失败，本批按 0 分处理: {last_err}")
        return [0] * len(batch), ["rerank_failed"] * len(batch)

    def _build_prompt(self, query: str, batch: List[SearchResult]) -> str:
        """组装打分请求：问题 + 编号后的候选片段"""
        parts = [f"【用户问题】\n{query}\n", "【候选片段】"]
        for i, res in enumerate(batch):
            loc = location_str(res.metadata)
            head = f"{i}. "
            if loc:
                head += f"[{loc}] "
            parts.append(f"{head}{res.content}")
        parts.append("请对每个候选片段打分并给出理由，只输出 JSON。")
        return "\n\n".join(parts)

    def _parse_response(self, text: str, expected: int):
        """解析打分 LLM 的 JSON 输出；容错缺失字段/数量不符"""
        try:
            data = json.loads(_strip_code_fence(text))
        except Exception:
            # 尝试从文本里提取 JSON 对象
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                return [0] * expected, ["parse_failed"] * expected
            try:
                data = json.loads(_strip_code_fence(m.group(0)))
            except Exception:
                return [0] * expected, ["parse_failed"] * expected

        scores = data.get("scores") or []
        reasons = data.get("reasons") or []
        # 数量不符时补齐（宁可 0 分也不让索引错位）
        if len(scores) < expected:
            scores = scores + [0] * (expected - len(scores))
        if len(reasons) < expected:
            reasons = reasons + [""] * (expected - len(reasons))
        return scores[:expected], reasons[:expected]
