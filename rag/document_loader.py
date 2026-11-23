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

    def _load_pdf(self, path: Path) -> tuple[str, list]:
        """用已有的 pdfplumber 按页抽出正文和表格。页码从 1 开始。"""
        import pdfplumber

        blocks = []
        with pdfplumber.open(path) as pdf:
            for index, page in enumerate(pdf.pages, start=1):
                blocks.extend(self._pdf_page_blocks(page, index))
        return self._join(blocks), blocks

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

    def _pdf_page_blocks(self, page, page_no: int) -> list:
        """表格和正文按从上到下的顺序输出，表格才能带上它上方的章节。"""
        tables = page.find_tables() or []
        if not tables:
            text = (page.extract_text() or "").strip()
            return [{"content": text, "content_type": "text", "page": page_no}] if text else []
        events = []
        for table in tables:
            content = self._table_lines(table.extract() or [])
            if content:
                events.append((table.bbox[1], 1, "table", content))
        words = [word for word in (page.extract_words() or []) if not self._inside_table(word, tables)]
        for top, line in self._word_lines(words):
            events.append((top, 0, "text", line))
        events.sort()
        blocks = []
        buffer: list[str] = []

        def flush() -> None:
            if buffer:
                blocks.append({"content": "\n".join(buffer), "content_type": "text", "page": page_no})
                buffer.clear()

        for _, _, kind, content in events:
            if kind == "text":
                buffer.append(content)
            else:
                flush()
                blocks.append({"content": content, "content_type": "table", "page": page_no})
        flush()
        return blocks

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
    def _table_lines(rows) -> str:
        lines = []
        for row in rows:
            cells = [str(cell or "").strip().replace("\n", " ") for cell in row]
            if any(cells):
                lines.append(" | ".join(cells))
        return "\n".join(lines).strip()

    @staticmethod
    def _inside_table(word, tables) -> bool:
        x0, top, x1, bottom = word["x0"], word["top"], word["x1"], word["bottom"]
        for table in tables:
            left, table_top, right, table_bottom = table.bbox
            if x0 >= left - 1 and x1 <= right + 1 and top >= table_top - 1 and bottom <= table_bottom + 1:
                return True
        return False

    @staticmethod
    def _word_lines(words) -> list[tuple[float, str]]:
        lines: dict[int, list] = {}
        for word in words:
            lines.setdefault(round(word["top"]), []).append(word)
        rows = []
        for top in sorted(lines):
            ordered = sorted(lines[top], key=lambda item: item["x0"])
            rows.append((float(top), " ".join(item["text"] for item in ordered)))
        return rows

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
