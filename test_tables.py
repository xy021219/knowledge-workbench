"""表格块保留页码，普通文本不编造页码。"""

import zipfile
from pathlib import Path

from rag.document_loader import DocumentLoader
from rag.text_splitter import TextSplitter


def _docx(path: Path, cell: str = "DOCXCELL") -> None:
    document = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>第1章 参数</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>编码</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>{cell}</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p><w:r><w:br w:type="page"/></w:r></w:p>
    <w:p><w:r><w:lastRenderedPageBreak/><w:t>第二页说明</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>编码</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>AFTERCELL</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>
"""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>
"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("word/document.xml", document)


def _pdf(path: Path) -> None:
    stream = b"""BT
/F1 12 Tf
40 250 Td (1. Spec) Tj
0 -28 Td (plain note) Tj
ET
40 190 m 200 190 l S
40 170 m 200 170 l S
40 150 m 200 150 l S
40 190 m 40 150 l S
120 190 m 120 150 l S
200 190 m 200 150 l S
BT
/F1 12 Tf
50 175 Td (code) Tj
80 0 Td (PDFCELL) Tj
ET
"""
    objects = []
    objects.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
    objects.append(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n")
    objects.append(
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 300 320] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
    )
    objects.append(
        b"4 0 obj << /Length " + str(len(stream)).encode() + b" >> stream\n" + stream + b"endstream\nendobj\n"
    )
    objects.append(b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
    body = b"%PDF-1.4\n"
    offsets = [0]
    for item in objects:
        offsets.append(len(body))
        body += item
    xref = len(body)
    body += f"xref\n0 {len(offsets)}\n".encode()
    body += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        body += f"{offset:010d} 00000 n \n".encode()
    body += f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(body)


def test_docx_table_keeps_page_and_txt_does_not(tmp_path: Path):
    """DOCX 表格没有页码，或 TXT 被编出页码，这个用例会失败。"""
    docx_path = tmp_path / "sample.docx"
    _docx(docx_path)
    chunks = TextSplitter(chunk_size=200, chunk_overlap=0).split(DocumentLoader().load(docx_path))
    tables = [item for item in chunks if item.metadata.get("content_type") == "table"]
    assert tables
    assert any("DOCXCELL" in item.content for item in tables)
    assert tables[0].metadata.get("page") == 1
    assert "第1章" in (tables[0].metadata.get("chapter") or "")
    later = [item for item in chunks if "第二页" in item.content]
    assert later and later[0].metadata.get("page") == 2
    assert later[0].metadata.get("content_type") == "text"
    after = [item for item in chunks if "AFTERCELL" in item.content and item.metadata.get("content_type") == "table"]
    assert after and after[0].metadata.get("page") == 2

    text_path = tmp_path / "note.txt"
    text_path.write_text("第1章 说明\n普通正文 TXTONLY", encoding="utf-8")
    text_chunks = TextSplitter(chunk_size=200, chunk_overlap=0).split(DocumentLoader().load(text_path))
    assert any("TXTONLY" in item.content for item in text_chunks)
    assert all(item.metadata.get("page") in (None, "") for item in text_chunks)
    assert all(item.metadata.get("content_type", "text") == "text" for item in text_chunks)


def test_pdf_table_keeps_page(tmp_path: Path):
    """PDF 表格没有被标成表格或没有页码，这个用例会失败。"""
    pdf_path = tmp_path / "sample.pdf"
    _pdf(pdf_path)
    chunks = TextSplitter(chunk_size=200, chunk_overlap=0).split(DocumentLoader().load(pdf_path))
    tables = [item for item in chunks if item.metadata.get("content_type") == "table"]
    assert any(
        "PDFCELL" in item.content and item.metadata.get("page") == 1 and "1. Spec" in (item.metadata.get("chapter") or "")
        for item in tables
    )
    plain = [item for item in chunks if "plain note" in item.content]
    assert plain and plain[0].metadata.get("content_type") == "text"
    assert plain[0].metadata.get("page") == 1
