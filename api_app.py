"""知识库问答 HTTP 服务。

和 worker、前端一起作为当前入口：

    .venv/Scripts/python.exe api_app.py

浏览器打开前端 http://127.0.0.1:5173 。本进程只提供接口。
入库仍由单独的 worker 进程执行，不在这个进程里切分或向量化。
Gradio 的 app.py 保留，不再是主入口。
"""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=True)

import os

import uvicorn

from rag.api import create_app
from rag.embedding import EmbeddingModel
from rag.product import open_product_storage


def main() -> None:
    if not os.getenv("AUTH_SECRET"):
        raise SystemExit("请在 .env 设置 AUTH_SECRET")
    model = EmbeddingModel()
    storage = open_product_storage(model)
    app = create_app(storage.engine, storage.user_id, model, objects=storage.objects)
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
