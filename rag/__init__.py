"""
RAG 核心模块包

模块职责：
    document_loader  —— 加载 PDF / TXT / Markdown 文档
    text_splitter    —— 将长文本切分为合适大小的块
    embedding        —— 将文本转化为向量
    vector_store     —— 向量的存储与检索（基于 ChromaDB）
    retriever        —— 根据问题检索相关文本块
    generator        —— 组装 Prompt，调用大模型生成回答
    agent            —— LangChain Agent，把 RAG 封装为 Tool 并注册
    tools            —— LangChain Tool 封装（含检索控制）
    sim_tools        —— 采购场景 Tool 集合
    integrations     —— 外部系统接口层（换真实系统只改这里）
    memory           —— 对话历史记忆（SQLite 默认，另有文件/Chroma 可换）
"""

from pathlib import Path

from dotenv import load_dotenv

# python -m rag.ingest_worker 会先执行本文件，再执行 worker。
# 配置在 import 时读取环境变量，所以必须先于下面的子模块加载 .env。
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)

from .document_loader import DocumentLoader
from .text_splitter import TextSplitter
from .embedding import EmbeddingModel
from .vector_store import VectorStore, SearchResult
from .retriever import Retriever
from .generator import Generator
from .agent import Agent
from .tools import create_retrieval_tool, RetrievalResult
from .sim_tools import SIM_TOOLS
from .memory import MemoryStore, SqliteMemoryStore, FileMemoryStore, ChromaMemoryStore, default_memory
from .bm25_store import BM25Store
from .fusion import fuse_results
from .reranker import LLMReranker
from .pipeline import Pipeline

__all__ = [
    "DocumentLoader",
    "TextSplitter",
    "EmbeddingModel",
    "VectorStore",
    "SearchResult",
    "Retriever",
    "Generator",
    "Agent",
    "create_retrieval_tool",
    "RetrievalResult",
    "SIM_TOOLS",
    "MemoryStore",
    "SqliteMemoryStore",
    "FileMemoryStore",
    "ChromaMemoryStore",
    "default_memory",
    "BM25Store",
    "fuse_results",
    "LLMReranker",
    "Pipeline",
]
