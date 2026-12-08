"""
三层 K 检索流水线测试脚本（召回 -> 融合 -> 重排 -> Token 预算）

不需要 LLM API Key / Embedding API：
    - BM25 词法召回：纯本地（rank_bm25 已随 requirements 安装）
    - Reranker LLM 打分：用假客户端 mock，验证 JSON 解析与排序逻辑
    - Pipeline：用桩 SearchResult 直接喂，验证过滤/去重/Token 预算

运行方式：
    python test_pipeline.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rag.vector_store import SearchResult
from rag.bm25_store import BM25Store, _tokenize
from rag.fusion import fuse_results
from rag.reranker import LLMReranker, _strip_code_fence
from rag.pipeline import Pipeline, format_context
from config import config


def separator(title):
    print(f"\n{'=' * 50}")
    print(f"  {title}")
    print(f"{'=' * 50}")


def mk(content, cid, source="doc.txt", chapter=None, section=None, score=0.0):
    """构造带元数据的检索结果"""
    meta = {"id": cid, "source": source}
    if chapter:
        meta["chapter"] = chapter
    if section:
        meta["section"] = section
    return SearchResult(content=content, metadata=meta, score=score)


# ---------- 1. BM25 ----------

def test_tokenize():
    """中文/英文/数字混排分词"""
    separator("测试 1: 中文分词")
    assert _tokenize("RAG检索QA-2026") == ["rag", "检", "索", "qa", "2026"]
    assert _tokenize("") == []
    print("  分词结果: ['rag','检','索','qa','2026']")
    print("  [PASS] 分词通过")


def test_bm25_rank():
    """BM25 应把含精确术语的文档排前面"""
    separator("测试 2: BM25 词法召回")
    docs = [
        mk("公司采购管理办法规定，单次采购金额超过五万元需要招标。", "c1"),
        mk("今天天气晴朗，适合出去散步。", "c2"),
        mk("采购流程包括申请、比价、审批、下单四个环节。", "c3"),
        mk("研发部申请采购一批开发工具。", "c4"),
    ]
    store = BM25Store()
    store.rebuild(docs)
    print(f"  索引文本块数: {store.size}")
    results = store.search("采购流程是怎样的", top_k=3)
    print(f"  查询「采购流程是怎样的」top3:")
    for i, r in enumerate(results):
        print(f"    {i + 1}. [{r.score:.3f}] {r.content[:30]}...")
    top_ids = [r.metadata["id"] for r in results]
    assert "c3" in top_ids, "含'采购流程'的应被召回"
    assert results[0].metadata["id"] == "c3", "最相关术语应排第一"
    print("  [PASS] BM25 词法召回通过")


# ---------- 2. 融合 ----------

def test_fusion_rrf():
    """RRF 融合：跨两条路的文档应优于只在单路的"""
    separator("测试 3: RRF 融合去重")
    vec = [
        mk("A 文档内容", "c1", score=0.9),
        mk("B 文档内容", "c2", score=0.8),
        mk("C 文档内容", "c3", score=0.7),
    ]
    bm25 = [
        mk("C 文档内容", "c3", score=0.95),  # 与向量重叠
        mk("D 文档内容", "c4", score=0.6),
    ]
    fused = fuse_results(vec, bm25, method="rrf", rrf_k=60)
    ids = [r.metadata["id"] for r in fused]
    print(f"  融合结果顺序: {ids}")
    assert "c1" in ids and "c2" in ids and "c3" in ids and "c4" in ids, "候选不应丢失"
    assert len(ids) == len(set(ids)), "不应有重复 chunk"
    assert fused[0].metadata["id"] == "c3", "跨两条路的 c3 应排最前"
    print("  [PASS] RRF 融合去重通过")


def test_fusion_weighted():
    """加权融合：按权重综合两条路的归一化分数"""
    separator("测试 4: 加权归一化融合")
    vec = [
        mk("A 文档内容", "c1", score=1.0),   # 向量路最高
        mk("B 文档内容", "c2", score=0.8),
    ]
    bm25 = [
        mk("A 文档内容", "c1", score=1.0),   # 词法路也最高（双路命中且都强）
        mk("C 文档内容", "c3", score=0.6),
    ]
    fused = fuse_results(vec, bm25, method="weighted", bm25_weight=0.5)
    by_id = {r.metadata["id"]: r.score for r in fused}
    print(f"  加权融合分数: {by_id}")
    assert "c1" in by_id and "c2" in by_id and "c3" in by_id
    # c1 双路都是各自最高 -> 归一化后 = 1.0，应严格高于只在单路 1.0 的 c3
    assert by_id["c1"] == 1.0
    assert by_id["c1"] > by_id["c3"], "双路命中且都最强应占优"
    assert fused[0].metadata["id"] == "c1"
    print("  [PASS] 加权融合通过")


def test_fusion_empty():
    """单路为空时退化为另一路"""
    separator("测试 5: 单路退化")
    vec = [mk("A 内容", "c1", score=0.5)]
    fused = fuse_results(vec, [], method="rrf")
    assert [r.metadata["id"] for r in fused] == ["c1"]
    print("  [PASS] 单路退化通过")


def test_bm25_weight_bias():
    """采购场景：bm25_weight=0.6 时词法强命中（精确型号）应压过纯语义命中"""
    separator("测试 5b: BM25 权重偏向（采购场景）")
    # 向量路：c1 语义最贴近（0.95），c2 次之（0.80）
    vec = [
        mk("关于 PLC 控制器采购的说明与验收标准。", "c1", score=0.95),
        mk("物料编码 MAT-C001 对应的 PLC 控制器技术规格。", "c2", score=0.80),
    ]
    # BM25 路：c2 精确命中 "MAT-C001"（词法分最高），c1 分较低
    bm25 = [
        mk("物料编码 MAT-C001 对应的 PLC 控制器技术规格。", "c2", score=0.98),
        mk("关于 PLC 控制器采购的说明与验收标准。", "c1", score=0.30),
    ]
    # weighted: 0.6 偏向词法
    fused = fuse_results(vec, bm25, method="weighted", bm25_weight=0.6)
    by_id = {r.metadata["id"]: r.score for r in fused}
    print(f"  融合分数: {by_id}")
    # 各自路内 min-max 归一化：
    #   向量路(0.95/0.80): c1=1.0, c2=0.0
    #   BM25 路(0.98/0.30): c2=1.0, c1=0.0
    # 融合(0.4*向量 + 0.6*BM25): c1=0.40, c2=0.60 -> c2 因高 BM25 权重胜出
    assert fused[0].metadata["id"] == "c2", "词法强命中应因高 BM25 权重排第一"
    assert by_id["c2"] == 0.6
    print(f"  排序: {[r.metadata['id'] for r in fused]}")
    print("  [PASS] BM25 权重偏向通过")


# ---------- 3. Reranker ----------

def test_parse_response():
    """打分 LLM 的 JSON 解析（含代码围栏/数量补齐容错）"""
    separator("测试 6: LLM 打分响应解析")
    r = LLMReranker()
    # 正常 JSON
    scores, reasons = r._parse_response('{"scores": [9, 3], "reasons": ["直接回答", "部分沾边"]}', 2)
    assert scores == [9, 3] and len(reasons) == 2
    # 带代码围栏
    text = '```json\n{"scores": [8], "reasons": ["可以"]}\n```'
    scores2, _ = r._parse_response(text, 1)
    assert scores2 == [8]
    # 数量不足 -> 补齐
    scores3, _ = r._parse_response('{"scores": [7], "reasons": ["x"]}', 3)
    assert scores3 == [7, 0, 0]
    assert _strip_code_fence("```json\n{}") == "{}"
    print("  [PASS] 打分响应解析通过")


class _FakeResp:
    """模拟 OpenAI 响应：resp.choices[0].message.content"""
    class _Msg:
        def __init__(self, content):
            self.content = content

    class _Choice:
        def __init__(self, content):
            self.message = _FakeResp._Msg(content)

    def __init__(self, content):
        self.choices = [self._Choice(content)]


def test_rerank_order():
    """rerank 应按 LLM 打分重排候选"""
    separator("测试 7: LLM rerank 排序")
    r = LLMReranker()

    class _FakeChat:
        def __init__(self):
            self.completions = self

        def create(self, *args, **kwargs):
            prompt = kwargs.get("messages", [{}])[-1]["content"]
            # 简化模拟真实打分：片段文本含"钢板"的给 9 分，否则 1 分
            scores = []
            reasons = []
            for m in re.finditer(r"(\d+)\.\s*(.{0,50})", prompt):
                idx = int(m.group(1))
                text = m.group(2)
                if "钢板" in text:
                    scores.append((idx, 9))
                    reasons.append((idx, "直接相关"))
                else:
                    scores.append((idx, 1))
                    reasons.append((idx, "无关"))
            scores.sort()
            reasons.sort()
            return _FakeResp(
                json.dumps(
                    {
                        "scores": [s for _, s in scores],
                        "reasons": [x for _, x in reasons],
                    },
                    ensure_ascii=False,
                )
            )

    class _FakeClient:
        chat = _FakeChat()

    # 客户端改成了每线程一个（见 rag/reranker.py 的 _get_client），
    # 所以要注入到线程本地存储里，不能只改实例属性。
    r._local.client = _FakeClient()
    r._model = "fake-model"
    candidates = [
        mk("关于钢板采购价格的说明。", "c1"),
        mk("今天食堂菜单有红烧肉。", "c2"),
    ]
    ranked = r.rerank("钢板价格是多少", candidates)
    assert ranked[0].metadata["id"] == "c1", "提到'钢板'的应被排前"
    assert ranked[0].metadata["rerank_score"] == 9
    print(f"  重排顺序: {[x.metadata['id'] for x in ranked]}")
    print("  [PASS] LLM rerank 排序通过")


# ---------- 4. Pipeline ----------

class _FakeEmb:
    """假 embedding：不联网，返回任意占位向量"""
    def embed_query(self, text):
        return [0.0]


class _FakeVS:
    """桩 VectorStore：返回固定的召回结果，不触发真实 Embedding API"""
    def __init__(self, docs):
        self.docs = docs
        self.embedding_model = _FakeEmb()

    def get_all(self):
        return list(self.docs)

    def search(self, query_vector, top_k=5):
        # 模拟向量召回：按 score 倒序
        return sorted(self.docs, key=lambda x: x.score, reverse=True)[:top_k]


def test_pipeline_filter_and_budget():
    """Pipeline 应执行 阈值过滤 -> Token 预算 -> top_k 截断"""
    separator("测试 8: Pipeline 阈值 + Token 预算")
    vs = _FakeVS([
        mk("第一段相关内容" * 10, "c1", score=0.9),
        mk("第二段部分相关内容", "c2", score=0.6),
        mk("第三段低相关", "c3", score=0.2),
    ])
    p = Pipeline(vs)
    p.bm25_store = None  # 禁用 BM25，单靠桩向量

    old_fusion = config.recall.fusion
    old_rerank = config.rerank.enabled
    old_min = config.filter.min_score
    old_budget = config.filter.max_tokens
    old_topk = config.retrieve.top_k
    config.recall.fusion = "rrf"
    config.rerank.enabled = False  # 不调真实 LLM
    config.filter.min_score = 0.5
    config.filter.max_tokens = 30
    config.retrieve.top_k = 2
    try:
        results = p.run("测试查询")
        print(f"  返回 {len(results)} 条")
        for r in results:
            print(f"    - {r.metadata['id']} score={r.score:.2f}")
        # 阈值 0.5 过滤掉 c3；预算 30 只装得下一条长文 -> 最终 1 条
        assert len(results) == 1
        assert results[0].metadata["id"] == "c1"
    finally:
        config.recall.fusion = old_fusion
        config.rerank.enabled = old_rerank
        config.filter.min_score = old_min
        config.filter.max_tokens = old_budget
        config.retrieve.top_k = old_topk
    print("  [PASS] Pipeline 阈值 + Token 预算通过")


def test_pipeline_fallback():
    """全被阈值过滤后应兜底保留最高分片段"""
    separator("测试 9: Pipeline 兜底")
    vs = _FakeVS([
        mk("唯一一段低分内容", "c1", score=0.1),
    ])
    p = Pipeline(vs)
    p.bm25_store = None

    old_fusion = config.recall.fusion
    old_rerank = config.rerank.enabled
    old_min = config.filter.min_score
    config.recall.fusion = "rrf"
    config.rerank.enabled = False
    config.filter.min_score = 0.5
    try:
        results = p.run("测试")
        assert len(results) == 1 and results[0].metadata["id"] == "c1"
        dropped_ids = {item["id"] for item in p.last_trace["dropped"]}
        assert "c1" not in dropped_ids
        assert p.last_trace["context"][0]["id"] == "c1"
        print("  [PASS] Pipeline 兜底通过")
    finally:
        config.recall.fusion = old_fusion
        config.rerank.enabled = old_rerank
        config.filter.min_score = old_min


def test_candidate_k_truncation():
    """候选截断：召回池 20 -> candidate_k=10 时只送 10 条进精排"""
    separator("测试 9b: candidate_k 精排候选截断")

    class _CountingReranker:
        """记录收到多少候选的假 reranker（直接透传，不联网）"""
        def __init__(self):
            self.received = 0

        def rerank(self, query, candidates):
            self.received = len(candidates)
            return candidates

    docs = [mk(f"文档内容{i}", f"c{i}", score=(20 - i) / 20.0) for i in range(1, 21)]
    vs = _FakeVS(docs)
    p = Pipeline(vs)
    p.bm25_store = None

    counting = _CountingReranker()
    p.reranker = counting

    old_fusion = config.recall.fusion
    old_use_bm25 = config.recall.use_bm25
    old_candidate_k = config.rerank.candidate_k
    old_rerank = config.rerank.enabled
    old_min = config.filter.min_score
    old_budget = config.filter.max_tokens
    old_topk = config.retrieve.top_k
    config.recall.fusion = "rrf"
    config.recall.use_bm25 = False
    config.rerank.enabled = True
    config.rerank.candidate_k = 10
    config.filter.min_score = 0.0
    config.filter.max_tokens = 100000
    config.retrieve.top_k = 20
    try:
        results = p.run("测试查询")
        print(f"  送入精排的候选数: {counting.received}")
        assert counting.received == 10, f"应只送 10 条进精排，实际 {counting.received}"
        # 分数最高的 10 条被送入（c1~c10 分数最高）
        assert results[0].metadata["id"] == "c1"
    finally:
        config.recall.fusion = old_fusion
        config.recall.use_bm25 = old_use_bm25
        config.rerank.candidate_k = old_candidate_k
        config.rerank.enabled = old_rerank
        config.filter.min_score = old_min
        config.filter.max_tokens = old_budget
        config.retrieve.top_k = old_topk
    print("  [PASS] candidate_k 截断通过")


def test_format_context():
    """统一上下文拼接：编号 + 来源 + 章节"""
    separator("测试 10: 上下文拼接")
    results = [
        mk("内容A", "c1", source="制度.txt", chapter="第二章 采购流程", section="2.2 供应商选择"),
        mk("内容B", "c2", source="制度.txt"),
    ]
    context, sources = format_context(results)
    print(f"  sources: {sources}")
    assert "制度.txt 第二章 采购流程 2.2 供应商选择" in context
    assert "【参考片段1】" in context and "【参考片段2】" in context
    assert sources == [
        "制度.txt 第二章 采购流程 2.2 供应商选择",
        "制度.txt",
    ], "同一处来源去重，不同章节仍分开"
    print("  [PASS] 上下文拼接通过")


def main():
    print("\n" + "=" * 50)
    print("  三层 K 检索流水线 - 单元测试")
    print("=" * 50)
    try:
        test_tokenize()
        test_bm25_rank()
        test_fusion_rrf()
        test_fusion_weighted()
        test_fusion_empty()
        test_bm25_weight_bias()
        test_parse_response()
        test_rerank_order()
        test_pipeline_filter_and_budget()
        test_pipeline_fallback()
        test_candidate_k_truncation()
        test_format_context()
        separator("测试总结")
        print("  所有测试通过！")
        print("  三层 K 流水线工作正常：召回(BM25+向量) -> 融合去重 -> Rerank -> Token 预算")
        print()
    except Exception as e:
        print(f"\n  [FAIL] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
