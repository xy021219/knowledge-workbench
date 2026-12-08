"""精排客户端的并发约束：每线程一个，且不做 keep-alive。

和 `test_embedding_concurrency.py` 同一类问题：`LLMReranker` 由 `Pipeline` 持有，
而 `Pipeline` 在 MCP 服务的多个工作线程里被共用。原来客户端是实例级单例，
多线程并发打分时会共用同一个 httpx 连接池，压测里表现为 SSL 连接错误。

另外这一组钉住 `batch_size` 与 `candidate_k` 的关系：10 条候选应当一批打完。
改成 8 会多一次模型往返，按压测拆解这是检索耗时的主要部分。
"""

import os
import threading

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from config import config
from rag.reranker import LLMReranker


class _FakeResp:
    def __init__(self, text):
        class Choice:
            class Message:
                content = text

            message = Message()

        self.choices = [Choice()]


class _SerialClient:
    """每个实例有独立编号，用来区分是不是同一个客户端。

    `LLMReranker._get_client` 用 `from openai import OpenAI` 在函数内导入，
    所以测试替换 `openai.OpenAI` 就能生效（和 embedding 那边一致）。
    """

    counter = 0
    calls = 0
    lock = threading.Lock()

    def __init__(self, **kwargs):
        del kwargs
        with _SerialClient.lock:
            _SerialClient.counter += 1
            self.serial = _SerialClient.counter
        self.chat = self
        self.completions = self

    def create(self, *args, **kwargs):
        del args, kwargs
        with _SerialClient.lock:
            _SerialClient.calls += 1
        return _FakeResp('{"scores": [9], "reasons": ["相关"]}')


@pytest.fixture
def reranker(monkeypatch):
    _SerialClient.counter = 0
    _SerialClient.calls = 0
    monkeypatch.setattr("openai.OpenAI", _SerialClient)
    return LLMReranker()


def _mk(content, ident):
    from rag.vector_store import SearchResult

    return SearchResult(
        content=content, metadata={"source": "手册.txt", "id": ident}, score=0.5,
    )


# ------------------------------------------------------- 每线程一个客户端


def test_each_thread_gets_its_own_client(reranker):
    """四个线程各打一次分，应当有四个不同的客户端。"""
    serials = {}
    barrier = threading.Barrier(4)

    def worker(index):
        barrier.wait()
        reranker.rerank("年假", [_mk("员工每年年假为五天。", f"c{index}")])
        serials[index] = reranker._local.client.serial

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(set(serials.values())) == 4, (
        f"四个线程应当各有一个精排客户端，实际编号是 {serials}——"
        "共用同一个客户端会在并发下报 SSL 错误"
    )


def test_the_same_thread_reuses_its_client(reranker):
    """同一线程连续打分复用同一个客户端。"""
    reranker.rerank("年假", [_mk("五天", "a")])
    first = reranker._local.client.serial
    reranker.rerank("病假", [_mk("三天", "b")])
    assert reranker._local.client.serial == first


def test_keepalive_is_disabled(monkeypatch):
    """关掉 keep-alive，避免复用被对端关掉的连接。

    不在建好的 httpx.Client 上读 `_limits`（那是私有属性且版本间会变），
    而是替换 `httpx.Client` 本身，看构造时传了什么。
    """
    import httpx

    captured = {}

    class _CapturingClient(httpx.Client):
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _CapturingClient)
    monkeypatch.setattr("openai.OpenAI", _SerialClient)
    LLMReranker()._get_client()

    limits = captured.get("limits")
    assert limits is not None, "应当传入 httpx.Limits"
    assert limits.max_keepalive_connections == 0, (
        "keep-alive 必须关掉，否则会复用被对端关掉的连接，报 SSL EOF"
    )


def test_concurrent_scoring_does_not_raise(reranker):
    """并发打分不抛异常。"""
    errors = []
    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        try:
            for _ in range(3):
                reranker.rerank("年假", [_mk("员工每年年假为五天。", "x")])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, f"并发打分出错：{errors[:3]}"


# ------------------------------------------------------- 批量与往返次数


def test_ten_candidates_fit_in_one_batch():
    """10 条候选应当一批打完。

    改 `batch_size` 之前是 8，10 条要分两批。压测拆解显示检索占 76%，
    其中精排的往返次数是大头，所以这里把「一批装得下」钉住。
    """
    assert config.rerank.batch_size >= config.rerank.candidate_k, (
        f"batch_size={config.rerank.batch_size} 小于 candidate_k="
        f"{config.rerank.candidate_k}，会多走一次模型往返"
    )
    assert config.rerank.batch_size == 10
    assert config.rerank.candidate_k == 10


def test_only_one_call_for_the_usual_candidate_count(reranker):
    """默认 10 条候选只调用一次模型。"""
    candidates = [_mk(f"候选{i}", f"c{i}") for i in range(config.rerank.candidate_k)]
    reranker.rerank("年假", candidates)
    assert _SerialClient.calls == 1, (
        f"10 条候选应当只调用一次，实际 {_SerialClient.calls} 次"
    )


def test_more_candidates_than_a_batch_still_splits(reranker):
    """候选数超过 batch_size 时仍分批，不把请求无限拉长。"""
    candidates = [_mk(f"候选{i}", f"c{i}") for i in range(25)]
    reranker.rerank("年假", candidates)
    assert _SerialClient.calls == 3, (
        f"25 条按每批 10 算应当 3 次，实际 {_SerialClient.calls} 次"
    )


def test_rerank_is_skipped_when_disabled(reranker, monkeypatch):
    """精排关闭时不调用模型，直接按原顺序返回。"""
    monkeypatch.setattr(config.rerank, "enabled", False)
    candidates = [_mk("a", "a"), _mk("b", "b")]
    out = reranker.rerank("年假", candidates)
    assert _SerialClient.calls == 0
    assert out == candidates
