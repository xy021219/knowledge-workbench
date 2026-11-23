"""单独进程领取入库任务。

启动：
    .venv/Scripts/python.exe -m rag.ingest_worker
"""

import time

from rag.embedding import EmbeddingModel
from rag.ingest import process_next
from rag.product import open_product_storage


def main() -> None:
    model = EmbeddingModel()
    storage = open_product_storage(model)
    print("入库 worker 已启动，正在领取排队任务")
    while True:
        worked = False
        try:
            worked = process_next(storage.engine, storage.objects, model)
        except Exception as exc:
            print(f"领取任务失败: {exc}")
        if not worked:
            time.sleep(1)


if __name__ == "__main__":
    main()
