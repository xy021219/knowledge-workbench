"""数字 PDF 的新读取函数。有文字层时给出正文和表格，不调用识别。"""

from pathlib import Path

from config import config
from rag.bm25_store import BM25Store
from rag.document_loader import DocumentLoader
from rag.text_splitter import TextSplitter
from rag.tools import cite
from rag.vector_store import SearchResult

SAMPLE = Path(__file__).parent / "samples" / "phase12-digital.pdf"
CROSS = Path(__file__).parent / "samples" / "phase12-cross.pdf"


def test_digital_pdf_keeps_heading_text_and_coded_table(monkeypatch):
    """有文字层的手册若被识别、表格被揉进正文，或页码从 0 开始，这个用例会失败。"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    calls = []

    def recognize(page_no):
        calls.append(page_no)
        return "不应识别"

    document = DocumentLoader().load_digital_pdf(SAMPLE, recognize=recognize)
    assert calls == []
    texts = [block for block in document.blocks if block.get("content_type") == "text"]
    tables = [block for block in document.blocks if block.get("content_type") == "table"]
    assert len(tables) == 1
    assert tables[0]["page"] == 1
    assert tables[0]["content"] == "编码 | PHASE12CODE"
    assert "chapter" not in tables[0]
    assert any(
        "第3章 休假" in block["content"]
        and "3.1 年假" in block["content"]
        and "五天" in block["content"]
        and "PHASE12CODE" not in block["content"]
        and block["page"] == 1
        and "chapter" not in block
        for block in texts
    )
    chunks = TextSplitter(chunk_size=500, chunk_overlap=0).split(document)
    assert any(
        chunk.metadata.get("chapter") == "第3章 休假"
        and chunk.metadata.get("section") == "3.1 年假"
        for chunk in chunks
    )
    assert any(
        chunk.metadata.get("content_type") == "table"
        and chunk.content == "编码 | PHASE12CODE"
        and chunk.metadata.get("page") == 1
        for chunk in chunks
    )
    assert config.retrieve.top_k == 3
    assert config.recall.top_k == 20
    assert config.rerank.candidate_k == 10
    assert config.filter.min_score == 0.7
    assert config.filter.max_tokens == 1200


def test_cross_page_table_stays_one_block_from_the_first_page(monkeypatch):
    """跨页的同一张表若拆成两块、页码不是开始页，或公式单独成类，这个用例会失败。"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    document = DocumentLoader().load_digital_pdf(CROSS)
    assert [block["content_type"] for block in document.blocks] == ["text", "table"]
    text, table = document.blocks
    assert text["content"] == "第1章 参数\n年假天数 = 5"
    assert text["page"] == 1
    assert table["content"] == "编码 | PHASE12KEEP\n编码 | PHASE12NEXT"
    assert table["page"] == 1
    assert isinstance(table["page"], int)
    assert all(block["content_type"] in ("text", "table") for block in document.blocks)
    chunks = TextSplitter(chunk_size=500, chunk_overlap=0).split(document)
    tables = [chunk for chunk in chunks if chunk.metadata.get("content_type") == "table"]
    assert len(tables) == 1
    assert tables[0].content == "编码 | PHASE12KEEP\n编码 | PHASE12NEXT"
    assert tables[0].metadata.get("page") == 1
    store = BM25Store()
    documents = [
        SearchResult(chunk.content, {"id": str(index)}, 0.0)
        for index, chunk in enumerate(chunks)
    ]
    documents.append(SearchResult("食堂补贴见布告。", {"id": "other"}, 0.0))
    store.rebuild(documents)
    hits = store.search("PHASE12NEXT", top_k=3)
    assert hits
    assert "PHASE12KEEP" in hits[0].content
    assert "PHASE12NEXT" in hits[0].content
    assert cite({"source": "phase12-cross.pdf", "page": tables[0].metadata["page"]}) == "phase12-cross.pdf 第1页"


def test_product_pdf_entry_is_only_the_text_layer_reader(monkeypatch):
    """产品代码仍调用 pdfplumber，或上传入口丢了章节和编码，这个用例会失败。"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    product = "\n".join(
        path.read_text(encoding="utf-8") for path in Path("rag").rglob("*.py")
    )
    requirements = Path("requirements.txt").read_text(encoding="utf-8")
    assert "pdfplumber" not in product
    assert "pdfplumber" not in requirements.lower()

    import rag.ingest as ingest

    calls = []

    def recognize(page_no):
        calls.append(page_no)
        return "不应识别"

    previous = ingest.recognize_page
    ingest.recognize_page = recognize
    try:
        document = DocumentLoader().load(SAMPLE)
    finally:
        ingest.recognize_page = previous
    assert calls == []
    chunks = TextSplitter(chunk_size=500, chunk_overlap=0).split(document)
    holiday = next(
        chunk for chunk in chunks
        if chunk.metadata.get("chapter") == "第3章 休假" and "五天" in chunk.content
    )
    table = next(chunk for chunk in chunks if chunk.metadata.get("content_type") == "table")
    assert table.content == "编码 | PHASE12CODE"
    assert table.metadata.get("page") == 1
    assert cite({
        "source": "phase12-digital.pdf",
        "chapter": holiday.metadata.get("chapter"),
        "section": holiday.metadata.get("section"),
        "page": holiday.metadata.get("page"),
    }) == "phase12-digital.pdf 第3章 休假 3.1 年假 第1页"
    store = BM25Store()
    documents = [
        SearchResult(chunk.content, {"id": str(index)}, 0.0)
        for index, chunk in enumerate(chunks)
    ]
    documents.append(SearchResult("食堂补贴见布告。", {"id": "other"}, 0.0))
    store.rebuild(documents)
    hits = store.search("PHASE12CODE", top_k=3)
    assert hits and "PHASE12CODE" in hits[0].content
    assert (
        config.recall.top_k,
        config.rerank.candidate_k,
        config.filter.min_score,
        config.filter.max_tokens,
        config.retrieve.top_k,
    ) == (20, 10, 0.7, 1200, 3)


def test_table_continued_past_the_second_page_keeps_the_first_page():
    """同一张表延续到第三页时若被拆开，或页码改成中间页，这个用例会失败。"""
    merged = DocumentLoader._merge_continued_tables([
        {"content": "编码 | A", "content_type": "table", "page": 1},
        {"content": "编码 | B", "content_type": "table", "page": 2},
        {"content": "编码 | C", "content_type": "table", "page": 3},
    ])
    assert len(merged) == 1
    assert merged[0]["page"] == 1
    assert merged[0]["content"] == "编码 | A\n编码 | B\n编码 | C"
