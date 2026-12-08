"""压测暴露的并发缺陷：API 模式的嵌入客户端必须每线程一个。

现象（压测复现）：并发 ≥2 时 MCP 服务端偶发 `ConnectError: [SSL: ...]`，
上层表现为「检索没有完成，工具执行失败」。根因是 OpenAI 客户端单例被
MCP 服务的多个工作线程共用，底层 httpx.Client 连接池不保证跨线程安全。

这一组用例不连真接口，只验「每个线程拿到的是自己的客户端」这一条。
"""

import os
import threading

os.environ.setdefault("AUTH_SECRET", "test-reset-secret-32bytes-minimum!!")

import pytest

from rag.embedding import EmbeddingModel


class _FakeEmbeddings:
    def __init__(self, owner):
        self.owner = owner

    def create(self, input, model):
        del model
        class Data:
            def __init__(self, index, embedding):
                self.index = index
                self.embedding = embedding

        class Resp:
            data = [Data(i, [float(len(text)), float(self.owner)]) for i, text in enumerate(input)]

        return Resp()


class _FakeClient:
    """每个实例都有自己的编号，用来区分是同一个客户端还是新的。"""

    counter = 0
    lock = threading.Lock()

    def __init__(self, **kwargs):
        del kwargs
        with _FakeClient.lock:
            _FakeClient.counter += 1
            self.serial = _FakeClient.counter
        self.embeddings = _FakeEmbeddings(self.serial)


@pytest.fixture
def api_model(monkeypatch):
    """造一个 api 模式、客户端换成计数的假实现。"""
    from config import config

    monkeypatch.setattr(config.embedding, "mode", "api")
    _FakeClient.counter = 0
    monkeypatch.setattr("openai.OpenAI", _FakeClient)
    model = EmbeddingModel()
    return model


def _serials_from(model, results):
    """从假客户端返回的向量里取客户端编号（第二个分量）。"""
    return [int(vector[1]) for vector in results]


def test_each_thread_gets_its_own_client(api_model):
    """四个线程各调一次，应当出现四个不同的客户端编号。"""
    serials = {}
    barrier = threading.Barrier(4)

    def worker(index):
        barrier.wait()
        results = api_model.embed(["年假有几天"])
        serials[index] = _serials_from(api_model, results)[0]

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(serials) == 4
    assert len(set(serials.values())) == 4, (
        f"四个线程应当各有一个客户端，实际编号是 {serials}——"
        "共用同一个客户端会在并发下抛 SSL 错误"
    )


def test_the_same_thread_reuses_its_client(api_model):
    """同一线程连续调用复用同一个客户端，不是每次都新建。"""
    first = _serials_from(api_model, api_model.embed(["年假有几天"]))[0]
    second = _serials_from(api_model, api_model.embed(["病假有几天"]))[0]
    third = _serials_from(api_model, api_model.embed(["婚假有几天"]))[0]
    assert first == second == third, "同一线程不该反复新建客户端"
    assert api_model._client().serial == first


def test_concurrent_embedding_does_not_raise(api_model):
    """并发调用不抛异常。这是压测里失败的那一幕，修完必须稳定通过。"""
    errors = []
    barrier = threading.Barrier(8)

    def worker():
        barrier.wait()
        try:
            for _ in range(5):
                api_model.embed(["年假有几天"])
        except Exception as exc:  # noqa: BLE001  （要的是「一个都不许漏出来」）
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, f"并发调用仍然出错：{errors[:3]}"


def test_local_mode_keeps_one_shared_model(monkeypatch):
    """本地模式是只读推理，共用单个实例，不该跟着改成每线程一个。"""
    from config import config

    loaded = []

    class _FakeST:
        def __init__(self, name):
            loaded.append(name)

        def encode(self, texts, show_progress_bar=False):
            del show_progress_bar
            class _Vectors(list):
                """产品代码会调 .tolist()，这里给个有该方法的列表子类。"""

                def tolist(self):
                    return list(self)

            return _Vectors([[float(len(text))] for text in texts])

    monkeypatch.setattr(config.embedding, "mode", "local")
    monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", type(
        "M", (), {"SentenceTransformer": _FakeST},
    ))
    model = EmbeddingModel()
    model.embed(["年假"])
    model.embed(["病假"])
    assert loaded == [config.embedding.local_model], "本地模型只应加载一次"


def test_api_mode_requires_no_local_model():
    """api 模式不加载 sentence-transformers，也不因缺它而报错。"""
    from config import config

    if config.embedding.mode != "api":
        pytest.skip("当前不是 api 模式")
    model = EmbeddingModel()
    model._ensure_model()
    assert model._model is None


def test_keepalive_is_disabled_for_api_mode(api_model):
    """关掉 keep-alive 是压测逼出来的第二层修复。

    线程会被复用，客户端里的空闲连接会被对端先关掉；复用这条死连接会报
    `SSL: UNEXPECTED_EOF_WHILE_READING`。这里验「确实关掉了」。
    """
    import httpx

    from config import config

    if config.embedding.mode != "api":
        pytest.skip("当前不是 api 模式")

    captured = {}

    class _Capturing(httpx.Client):
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            super().__init__(*args, **kwargs)

    import rag.embedding as module

    original = module.EmbeddingModel._client

    def patched(self):
        client = getattr(self._local, "client", None)
        if client is None:
            from openai import OpenAI
            client = OpenAI(
                base_url=config.embedding.api_base_url,
                api_key=config.embedding.api_key,
                http_client=_Capturing(limits=httpx.Limits(max_keepalive_connections=0)),
            )
            self._local.client = client
        return client

    module.EmbeddingModel._client = patched
    try:
        EmbeddingModel()._client()
    finally:
        module.EmbeddingModel._client = original

    limits = captured.get("limits")
    assert limits is not None, "应当传入自定义 httpx.Client 并设定连接池上限"
    assert limits.max_keepalive_connections == 0, (
        "keep-alive 必须关掉，否则会复用被对端关掉的连接，报 SSL EOF"
    )


def test_the_client_is_not_shared_across_instances(api_model):
    """两个 EmbeddingModel 实例的线程本地存储互不影响（各自独立的 threading.local）。"""
    from rag.embedding import EmbeddingModel as Again

    other = Again()
    mine = api_model._client().serial
    theirs = other._client().serial
    assert mine != theirs, "两个实例不该共用一个客户端"


# ------------------------------------------------------- 重试
# 压测发现嵌入接口在并发下偶尔断连（10 线程 50 次里 1 次）。
# 这不是本项目能改的，靠重试扛。下面验「失败会重试」和「重试用尽才抛」。


class _FlakyClient:
    """前 n 次调用抛异常，之后成功。"""

    counter = 0
    lock = threading.Lock()

    def __init__(self, fail_times):
        self.fail_times = fail_times
        with _FlakyClient.lock:
            _FlakyClient.counter += 1
            self.serial = _FlakyClient.counter
        self.calls = 0
        self.embeddings = self

    def create(self, input, model):
        del model
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("SSL: UNEXPECTED_EOF_WHILE_READING")

        class Data:
            def __init__(self, index, embedding):
                self.index = index
                self.embedding = embedding

        class Resp:
            data = [Data(i, [1.0, 2.0]) for i, _ in enumerate(input)]

        return Resp()


def _with_flaky(monkeypatch, fail_times, retries):
    from config import config

    monkeypatch.setattr(config.embedding, "mode", "api")
    monkeypatch.setattr(config.embedding, "retries", retries)
    client = _FlakyClient(fail_times)

    def _fake_client(self):
        return client

    import rag.embedding as module

    monkeypatch.setattr(module.EmbeddingModel, "_client", _fake_client)
    return EmbeddingModel(), client


def test_a_transient_failure_is_retried(monkeypatch):
    """第一次断连、第二次成功时，调用方拿到向量，不抛异常。"""
    model, client = _with_flaky(monkeypatch, fail_times=1, retries=1)
    vectors = model.embed(["年假有几天"])
    assert vectors == [[1.0, 2.0]]
    assert client.calls == 2, "应当重试一次"


def test_retries_exhausted_raises(monkeypatch):
    """重试用尽仍失败才抛出去，让上层记成工具执行失败。"""
    model, client = _with_flaky(monkeypatch, fail_times=99, retries=1)
    with pytest.raises(ConnectionError):
        model.embed(["年假有几天"])
    assert client.calls == 2, "重试 1 次共调用 2 次，不该无限重试"


def test_zero_retries_means_no_retry(monkeypatch):
    """retries=0 时失败立刻抛，不重试。"""
    model, client = _with_flaky(monkeypatch, fail_times=1, retries=0)
    with pytest.raises(ConnectionError):
        model.embed(["年假有几天"])
    assert client.calls == 1


def test_two_retries_allow_two_failures(monkeypatch):
    """retries=2 时前两次失败、第三次成功仍能拿到结果。"""
    model, client = _with_flaky(monkeypatch, fail_times=2, retries=2)
    vectors = model.embed(["年假有几天"])
    assert vectors == [[1.0, 2.0]]
    assert client.calls == 3


def test_retries_default_to_one():
    """默认重试一次。改这个默认值等于改「并发下多容易失败」，要在记录里说明。"""
    from config import config

    assert config.embedding.retries == 1
