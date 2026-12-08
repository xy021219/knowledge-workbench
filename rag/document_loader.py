"""
文档加载模块

负责读取不同格式的文件，统一输出 Document 对象。
支持格式：PDF、DOCX、TXT、Markdown

这是 RAG 流程的第一步：把原始文件变成程序能处理的文本。
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class Document:
    """统一的文档数据结构

    content:  文本内容
    metadata: 元数据（文件名、页码等），会跟着文本块一起存入向量库，
              方便回答时标注"这段话来自哪个文件"
    """
    content: str
    metadata: dict = field(default_factory=dict)
    blocks: list = field(default_factory=list)


class DocumentLoader:
    """文档加载器

    根据文件后缀自动选择对应的解析方法。
    """

    # 后缀 -> 解析方法的映射
    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown"}

    def load(self, file_path: str | Path) -> Document:
        """加载单个文件，返回 Document 对象"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"不支持的文件格式: {ext}，仅支持 {self.SUPPORTED_EXTENSIONS}")

        if ext == ".pdf":
            content, blocks = self._load_pdf(path)
        elif ext == ".docx":
            content, blocks = self._load_docx(path)
        else:
            # TXT 和 Markdown 都是纯文本，直接读取。没有页码，不补。
            content, blocks = self._load_text(path), []

        return Document(
            content=content,
            metadata={"source": path.name, "file_path": str(path)},
            blocks=blocks,
        )

    def load_many(self, file_paths: List[str | Path]) -> List[Document]:
        """批量加载多个文件"""
        return [self.load(fp) for fp in file_paths]

    # 同一行里，左右格子空出这么多才算表格的两列。普通词距远小于它。
    _COLUMN_GAP = 36

    def load_digital_pdf(self, path: str | Path, recognize=None) -> Document:
        """读取 PDF 文字层。有文字的页不调用 recognize。没有文字层时识别失败会带上页码。"""
        path = Path(path)
        from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.document import InputDocument

        incoming = InputDocument(path, InputFormat.PDF, ThreadedDoclingParseDocumentBackend)
        backend = incoming._backend
        pages = []
        try:
            for page in backend.iter_pages():
                cells = [cell for cell in page.get_text_cells() if (cell.text or "").strip()]
                if cells:
                    pages.append((page.page_no, self._digital_blocks(cells, page.page_no)))
                    continue
                text = ""
                if recognize is not None:
                    try:
                        text = str(recognize(page.page_no) or "").strip()
                    except Exception:
                        text = ""
                if not text:
                    raise RuntimeError(f"第{page.page_no}页没有文字层，识别失败")
                pages.append((page.page_no, [{
                    "content": text,
                    "content_type": "text",
                    "page": page.page_no,
                }]))
        finally:
            if backend is not None:
                backend.unload()
        blocks = []
        for _, page_blocks in sorted(pages, key=lambda item: item[0]):
            blocks.extend(page_blocks)
        blocks = self._merge_continued_tables(blocks)
        return Document(
            content=self._join(blocks),
            metadata={"source": path.name, "file_path": str(path)},
            blocks=blocks,
        )

    def _digital_blocks(self, cells, page_no: int) -> list:
        placed = []
        for cell in cells:
            box = cell.rect.to_bounding_box()
            placed.append((box.t, box.b, box.l, box.r, cell.text.strip()))
        placed.sort(key=lambda item: (item[0], item[2]))
        lines = []
        for top, bottom, left, right, text in placed:
            if lines and top <= lines[-1]["bottom"] and bottom >= lines[-1]["top"]:
                lines[-1]["cells"].append((left, right, text))
                lines[-1]["top"] = min(lines[-1]["top"], top)
                lines[-1]["bottom"] = max(lines[-1]["bottom"], bottom)
            else:
                lines.append({"top": top, "bottom": bottom, "cells": [(left, right, text)]})
        blocks = []
        text_lines: list[str] = []
        table_rows: list[str] = []

        def flush_text() -> None:
            if text_lines:
                blocks.append({"content": "\n".join(text_lines), "content_type": "text", "page": page_no})
                text_lines.clear()

        def flush_table() -> None:
            if table_rows:
                blocks.append({"content": "\n".join(table_rows), "content_type": "table", "page": page_no})
                table_rows.clear()

        for line in lines:
            ordered = sorted(line["cells"], key=lambda item: item[0])
            groups = [[ordered[0]]]
            for left, right, text in ordered[1:]:
                if left - groups[-1][-1][1] > self._COLUMN_GAP:
                    groups.append([(left, right, text)])
                else:
                    groups[-1].append((left, right, text))
            pieces = [" ".join(item[2] for item in group) for group in groups]
            if len(pieces) > 1:
                flush_text()
                table_rows.append(" | ".join(pieces))
            else:
                flush_table()
                text_lines.append(pieces[0])
        flush_text()
        flush_table()
        return blocks

    @staticmethod
    def _merge_continued_tables(blocks: list) -> list:
        """上一页以表格结束、下一页以表格开始时，合成一块，页码留在开始页。"""
        merged = []
        last_page = None
        for block in blocks:
            if (
                last_page is not None
                and block["content_type"] == "table"
                and block["page"] == last_page + 1
            ):
                merged[-1]["content"] = merged[-1]["content"] + "\n" + block["content"]
                last_page = block["page"]
                continue
            merged.append(block)
            last_page = block["page"] if block["content_type"] == "table" else None
        return merged

    def _load_pdf(self, path: Path) -> tuple[str, list]:
        """PDF 只走文字层读取。有文字的页不识别。"""
        from rag.ingest import recognize_page

        document = self.load_digital_pdf(path, recognize=recognize_page)
        return document.content, document.blocks

    def _load_docx(self, path: Path) -> tuple[str, list]:
        """按正文顺序读 DOCX。只计显式分页符，读不到就不编。"""
        from docx import Document as DocxDocument
        from docx.oxml.ns import qn
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        document = DocxDocument(str(path))
        blocks = []
        page = 1
        for child in document.element.body.iterchildren():
            if child.tag == qn("w:p"):
                text = Paragraph(child, document).text.strip()
                if text:
                    blocks.append({"content": text, "content_type": "text", "page": page})
                page += self._page_breaks(child)
            elif child.tag == qn("w:tbl"):
                content = self._docx_table(Table(child, document))
                if content:
                    blocks.append({"content": content, "content_type": "table", "page": page})
                page += self._page_breaks(child)
        return self._join(blocks), blocks

    @staticmethod
    def _page_breaks(element) -> int:
        from docx.oxml.ns import qn

        count = 0
        for item in element.findall(".//" + qn("w:br")):
            if item.get(qn("w:type")) == "page":
                count += 1
        return count

    @staticmethod
    def _docx_table(table) -> str:
        lines = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
        return "\n".join(lines).strip()

    @staticmethod
    def _join(blocks) -> str:
        return "\n\n".join(block["content"] for block in blocks)

    def _load_text(self, path: Path) -> str:
        """读取纯文本文件（TXT / Markdown）

        使用 utf-8 编码，兼容部分文件用 gbk 编码的情况。
        """
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return path.read_text(encoding="gbk")
