"""
RAG 知识库问答系统 - Web 界面（多会话记忆版）

使用 Gradio 构建，提供：
    1. 文档上传与管理（PDF / TXT / Markdown）
    2. 知识库状态查看（已入库文档、文本块数量）
    3. 智能问答对话（流式输出 + 引用来源展示）
    4. 多会话记忆：创建/切换/删除多个历史对话

运行方式：
    python app.py
    然后在浏览器打开 http://localhost:7860
"""

import os
from pathlib import Path

# 先加载 .env 中的配置（API Key、HF 镜像等），再 import config
# 用绝对路径加载，避免 Windows 下 cwd 不一致导致找不到 .env
# override=True 确保 .env 优先于会话中已存在的同名环境变量
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

import gradio as gr

from config import config
from rag import EmbeddingModel, Retriever, Agent
from rag.ingest import delete_document, list_jobs, retry_failed, submit_upload
from rag.product import open_product_storage

# ============================================================
# 初始化各模块
# ============================================================
config.ensure_dirs()

print("=" * 50)
print("RAG 知识库问答系统启动中...")
print("=" * 50)

# 从环境变量读取 API Key（优先级高于 config.py 中的默认值）
if os.getenv("LLM_API_KEY"):
    config.llm.api_key = os.getenv("LLM_API_KEY")
if os.getenv("LLM_BASE_URL"):
    config.llm.base_url = os.getenv("LLM_BASE_URL")
if os.getenv("LLM_MODEL"):
    config.llm.model = os.getenv("LLM_MODEL")

embedding_model = EmbeddingModel()
storage = open_product_storage(embedding_model)
vector_store = storage.vector
retriever = Retriever(embedding_model, vector_store, bm25_store=storage.lexical)
# LangChain Agent：RAG 检索封装为 Tool，top_k 限制 3-5 防止上下文过长
agent = Agent(retriever, max_top_k=5, min_score=0.0, max_content=500)
# 会话记忆走 PostgreSQL。SQLite 实现仍留在 rag.memory，产品路径不再写 memory.db
memory = storage.memory

# 当前会话 id 由界面状态保存。数据库里的会话 id 是 UUID，不能再用固定字符串 "default"。
# ============================================================
# 业务逻辑函数
# ============================================================

def upload_and_index(files):
    """保存文件并建立入库任务。切分和向量化由独立的 worker 完成。"""
    if not files:
        return "请选择文件上传", get_kb_status()

    results = []
    for file in files:
        try:
            src_path = Path(file.name) if hasattr(file, "name") else Path(file)
            job_id = submit_upload(
                storage.engine,
                storage.objects,
                storage.kb_id,
                storage.user_id,
                src_path.name,
                src_path.read_bytes(),
            )
            results.append(f"  {src_path.name}: 已排队 {job_id}")
        except Exception as e:
            results.append(f"  {src_path.name}: 失败 - {str(e)}")

    summary = "已提交入库，等待 worker 处理：\n" + "\n".join(results)
    return summary, get_kb_status()


def get_kb_status():
    """获取知识库状态和最近的入库任务。"""
    count = vector_store.count()
    sources = vector_store.get_all_sources()
    source_list = "\n".join(f"  - {s}" for s in sources) if sources else "  (空)"
    jobs = list_jobs(storage.engine, storage.kb_id)
    if jobs:
        job_list = "\n".join(
            f"  - {item['filename']} {item['status']}"
            + (f" {item['error']}" if item["error"] else "")
            + f" {item['id']}"
            for item in jobs
        )
    else:
        job_list = "  (无)"
    return f"知识库文本块数量: {count}\n文档:\n{source_list}\n入库任务:\n{job_list}"


def clear_kb():
    """清空知识库。每份文档标记删除并写审计。"""
    for source in vector_store.get_all_sources():
        delete_document(storage.engine, storage.kb_id, storage.user_id, source)
    return "知识库已清空", get_kb_status()


def retry_failed_jobs():
    """把本库失败的入库任务重新排队。"""
    count = retry_failed(storage.engine, storage.kb_id)
    return f"已重新排队 {count} 个失败任务", get_kb_status()


# ---------- 会话管理 ----------

def _normalize_sid(sid) -> str:
    """把 Gradio 回传的 sid 统一转成字符串

    Gradio 6 的 Dropdown/State 在某些情况下会把 value 回传成 list/dict 结构，
    这里做防御性归一化，避免 memory 层收到不可 hash 的类型。
    """
    if isinstance(sid, str):
        return sid
    if isinstance(sid, (list, tuple)):
        # 取第一个元素，可能是 ("label", "id") 或 ["id"]
        for item in sid:
            if isinstance(item, str):
                return item
            if isinstance(item, (list, tuple)) and item:
                last = item[-1]
                if isinstance(last, str):
                    return last
    if isinstance(sid, dict):
        # 可能是 {"value": "id"} 或 {"label": ..., "value": ...}
        v = sid.get("value") or sid.get("id") or sid.get("label")
        if isinstance(v, str):
            return v
    return str(sid) if sid else ""


def refresh_sessions():
    """刷新会话列表

    返回 gr.update：更新 Radio 的 choices（(显示名, id) 元组）和选中值。
    """
    sessions = memory.list_sessions()
    choices = []
    for s in sessions:
        label = f"{s['name']} ({s['count']})"
        choices.append((label, s["id"]))
    value = sessions[0]["id"] if sessions else None
    return gr.update(choices=choices, value=value)


def ensure_session(sid: str) -> str:
    """返回一个真实存在的会话 id。传入的 id 无效时新建会话。"""
    sid = _normalize_sid(sid)
    if sid and memory.get_session(sid) is not None:
        return sid
    return memory.create_session("新对话")


def session_label(sid: str) -> str:
    """根据会话 id 找显示名"""
    sid = _normalize_sid(sid)
    s = memory.get_session(sid)
    if not s:
        return "未命名"
    return f"{s['name']} ({s['count']})"


def load_session(sid: str):
    """切换会话：加载该会话的历史到聊天框

    返回 Gradio 6 Chatbot 格式：[{"role": "user"/"assistant", "content": "..."}, ...]
    """
    sid = _normalize_sid(sid)
    if not sid or memory.get_session(sid) is None:
        # 会话不存在时回退到第一个可用会话
        sessions = memory.list_sessions()
        if sessions:
            sid = sessions[0]["id"]
        else:
            return [], None
    msgs = memory.get_session_messages(sid, limit=100)
    chat_history = []
    for m in msgs:
        role = "assistant" if m["role"] == "assistant" else "user"
        chat_history.append({"role": role, "content": m["content"]})
    label = session_label(sid)
    return chat_history, label


def create_new_session():
    """新建会话"""
    sid = memory.create_session("新对话")
    return sid, [], "已创建新对话"


def delete_current_session(sid: str):
    """删除当前会话，切换到默认/最新的"""
    sid = _normalize_sid(sid)
    if not sid:
        return None, [], "没有可删除的会话"
    memory.delete_session(sid)
    sessions = memory.list_sessions()
    if sessions:
        new_sid = sessions[0]["id"]
    else:
        new_sid = memory.create_session("新对话")
    chat_history, _ = load_session(new_sid)
    return new_sid, chat_history, f"已删除会话，当前切换到: {session_label(new_sid)}"


def rename_current_session(sid: str, new_name: str):
    """重命名当前会话"""
    sid = _normalize_sid(sid)
    if not sid or not new_name.strip():
        return "会话名称不能为空"
    memory.rename_session(sid, new_name.strip())
    return f"已重命名为: {new_name.strip()}"


def clear_all_memory():
    """清空所有记忆，并留下一个新的空会话。"""
    memory.clear()
    sid = memory.create_session("新对话")
    return sid, "所有对话记忆已清空"


def toggle_pin(sid):
    """置顶/取消置顶当前会话"""
    sid = _normalize_sid(sid)
    if not sid:
        return "没有可操作的会话"
    s = memory.get_session(sid)
    if not s:
        return "会话不存在"
    new_pin = not s.get("pinned", False)
    memory.pin_session(sid, new_pin)
    return "已置顶" if new_pin else "已取消置顶"


# ---------- 对话 ----------

def _extract_text(content) -> str:
    """把 Gradio 消息 content 统一转成纯文本

    Gradio 6 的 Chatbot content 可能是 str，也可能是 [{"text": ..., "type": ...}] 结构，
    统一提取纯文本，避免记忆里存进嵌套结构。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                t = item.get("text", "")
                if t:
                    parts.append(t)
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content) if content else ""


def chat(query, history, sid, selected):
    """对话问答（流式输出）

    history: Gradio 6 Chatbot 格式 [{"role": ..., "content": ...}, ...]
    sid: 隐藏文本框里的会话 id。selected: 左侧当前选中的会话 id。
    两者都无效时才新建会话，并把最终 id 写回隐藏文本框。

    记忆与 RAG 的边界：
        - memory 按会话存"对话历史"，注入 Agent 理解上下文
        - 文档知识通过 rag_retrieve 工具检索，两者互不混淆
    """
    sid = _normalize_sid(sid) or _normalize_sid(selected)
    if not query.strip():
        yield history, "请输入问题", sid
        return

    if vector_store.count() == 0:
        yield history, "知识库为空，请先在左侧上传文档。", sid
        return

    sid = ensure_session(sid)

    # 读取该会话的上下文（摘要 + 最近 5 条原文，更早的由 trim_session 压缩成摘要）
    recent = memory.get_context_messages(sid, keep=5)

    # 记录用户提问到会话记忆
    memory.add_message(sid, role="user", content=query.strip())

    # 先把用户消息显示到界面（归一化历史消息的 content 为纯文本，避免嵌套）
    normalized_history = []
    for item in history or []:
        if isinstance(item, dict):
            normalized_history.append({
                "role": item.get("role", "user"),
                "content": _extract_text(item.get("content", "")),
            })
    new_history = normalized_history + [{"role": "user", "content": query.strip()}]

    answer_text = ""
    try:
        gen = agent.answer_stream(query, history=recent)
        try:
            while True:
                chunk = next(gen)
                answer_text += chunk
                # 实时更新聊天框（光标效果）
                display = list(new_history) + [{"role": "assistant", "content": answer_text + " ▌"}]
                yield display, "", sid
        except StopIteration as e:
            # 获取生成器返回的完整结果
            result = e.value or {}
            answer_text = result.get("answer", answer_text)
            sources = result.get("sources", [])

        # 追加来源信息
        if sources:
            source_str = "、".join(sources)
            answer_text += f"\n\n---\n**参考来源**: {source_str}"

        # 记录回答到会话记忆（保留最近 5 条原文，更早的压缩成摘要归档）
        memory.add_message(sid, role="assistant", content=answer_text)
        memory.trim_session(sid, keep=5)

        # 最终显示
        display = list(new_history) + [{"role": "assistant", "content": answer_text}]
        yield display, "", sid

    except Exception as e:
        error_msg = str(e)
        if "api_key" in error_msg.lower() or "401" in error_msg:
            yield new_history, f"LLM API 调用失败，请在 config.py 中配置正确的 api_key。\n\n错误: {error_msg}", sid
        else:
            yield new_history, f"生成回答时出错: {error_msg}", sid


# ============================================================
# Gradio 界面布局（多会话记忆版）
# ============================================================

with gr.Blocks(title="RAG 知识库问答系统") as app:
    gr.Markdown("# RAG 知识库问答系统")
    gr.Markdown("上传文档构建知识库，向 AI 提问。支持多会话记忆，可创建/切换/删除历史对话。")

    # 当前会话 id（用隐藏 Textbox 承载，API 层可正确传值，避免 Dropdown/State 校验问题）
    current_session = gr.Textbox(value="", visible=False)

    with gr.Tabs():
        # ================= 菜单 1：知识库管理 =================
        with gr.Tab("知识库管理"):
            gr.Markdown("### 文档上传与知识库状态")

            file_output = gr.Textbox(
                label="上传结果",
                lines=4,
                interactive=False,
            )

            upload_btn = gr.UploadButton(
                "上传文档 (PDF/TXT/MD)",
                file_types=[".pdf", ".txt", ".md", ".markdown"],
                file_count="multiple",
            )

            kb_status = gr.Textbox(
                label="知识库状态",
                value=get_kb_status(),
                lines=8,
                interactive=False,
            )

            clear_btn = gr.Button("清空知识库", variant="stop")
            retry_btn = gr.Button("重试失败任务")

        # ================= 菜单 2：智能对话 =================
        with gr.Tab("智能对话"):
            with gr.Row():
                # ---------- 左列：历史会话 ----------
                with gr.Column(scale=1):
                    gr.Markdown("### 历史会话")

                    session_radio = gr.Radio(
                        label="点击切换会话",
                        choices=[],
                        value=None,
                        interactive=True,
                    )

                    with gr.Row():
                        new_session_btn = gr.Button("新建会话", variant="primary")
                        delete_session_btn = gr.Button("删除", variant="stop")
                        pin_session_btn = gr.Button("置顶", variant="secondary")

                    with gr.Row():
                        rename_input = gr.Textbox(label="重命名", placeholder="输入新名称", scale=3)
                        rename_btn = gr.Button("重命名", scale=1)

                    clear_memory_btn = gr.Button("清空所有记忆", variant="secondary")

                    session_status = gr.Textbox(label="会话状态", lines=2, interactive=False)

                # ---------- 右列：当前会话聊天 ----------
                with gr.Column(scale=3):
                    gr.Markdown("### 当前会话")

                    chatbot = gr.Chatbot(
                        label="对话",
                        height=520,
                    )

                    with gr.Row():
                        msg_input = gr.Textbox(
                            label="输入问题",
                            placeholder="输入问题，Enter 发送",
                            scale=4,
                        )
                        send_btn = gr.Button("发送", variant="primary", scale=1)

    # ---------- 事件绑定 ----------

    # 页面加载：刷新会话列表 + 加载第一个会话
    def init_page():
        """初始化页面：没有会话时先建一个，再加载它。"""
        if not memory.list_sessions():
            memory.create_session("新对话")
        radio_update = refresh_sessions()
        # 从 update 对象取 value
        value = radio_update.get("value") if isinstance(radio_update, dict) else None
        if not value:
            sessions = memory.list_sessions()
            value = sessions[0]["id"] if sessions else None
        chat_history, label = load_session(value) if value else ([], None)
        return radio_update, value, chat_history, label

    app.load(
        init_page,
        outputs=[session_radio, current_session, chatbot, session_status],
    )

    # 切换会话（Radio 点击即触发，value 是纯字符串 id）
    session_radio.change(
        load_session,
        inputs=[session_radio],
        outputs=[chatbot, session_status],
    ).then(
        lambda sid: _normalize_sid(sid),
        inputs=[session_radio],
        outputs=[current_session],
    )

    # 新建会话
    new_session_btn.click(
        create_new_session,
        outputs=[current_session, chatbot, session_status],
    ).then(
        refresh_sessions,
        outputs=[session_radio],
    )

    # 删除会话
    delete_session_btn.click(
        delete_current_session,
        inputs=[current_session],
        outputs=[current_session, chatbot, session_status],
    ).then(
        refresh_sessions,
        outputs=[session_radio],
    )

    # 置顶/取消置顶会话
    pin_session_btn.click(
        toggle_pin,
        inputs=[current_session],
        outputs=[session_status],
    ).then(
        refresh_sessions,
        outputs=[session_radio],
    )

    # 重命名会话
    rename_btn.click(
        rename_current_session,
        inputs=[current_session, rename_input],
        outputs=[session_status],
    ).then(
        refresh_sessions,
        outputs=[session_radio],
    ).then(
        lambda: None,
        outputs=[rename_input],
    )

    # 清空所有记忆
    clear_memory_btn.click(
        clear_all_memory,
        outputs=[current_session, session_status],
    ).then(
        refresh_sessions,
        outputs=[session_radio],
    ).then(
        load_session,
        inputs=[current_session],
        outputs=[chatbot, session_status],
    )

    # 发送消息
    send_btn.click(
        chat,
        inputs=[msg_input, chatbot, current_session, session_radio],
        outputs=[chatbot, session_status, current_session],
    ).then(
        lambda: None,
        outputs=[msg_input],
    )
    msg_input.submit(
        chat,
        inputs=[msg_input, chatbot, current_session, session_radio],
        outputs=[chatbot, session_status, current_session],
    ).then(
        lambda: None,
        outputs=[msg_input],
    )

    # 上传文档
    upload_btn.upload(
        upload_and_index,
        inputs=[upload_btn],
        outputs=[file_output, kb_status],
    )

    # 清空知识库
    clear_btn.click(
        clear_kb,
        outputs=[file_output, kb_status],
    )
    retry_btn.click(
        retry_failed_jobs,
        outputs=[file_output, kb_status],
    )


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(),
    )
