"""将启用的保险产品条款写入 RAG 知识库。"""

import asyncio
import sys
from contextlib import AsyncExitStack
from pathlib import Path

from dotenv import load_dotenv

# 支持直接运行脚本时从项目根目录导入 app。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import APP_ROOT, settings
from app.core.logging import configure_logging, get_logger
from app.infra.database import AsyncSessionFactory, close_database
from app.modules.product.service import ProductService
from app.rag import create_vector_store
from app.rag.pipeline import RAGPipeline

logger = get_logger(__name__)


async def main() -> None:
    load_dotenv(APP_ROOT / ".env")
    configure_logging(settings.logging.level)

    async with AsyncExitStack() as cleanup:
        cleanup.push_async_callback(close_database)

        vector_store = create_vector_store()
        cleanup.callback(vector_store.client.close)

        pipeline = RAGPipeline(vector_store)
        cleanup.callback(pipeline.close)

        async with AsyncSessionFactory() as session:
            products = await ProductService(session).list_products()

        total = len(products)
        logger.info("开始构建 RAG 知识库", total=total)
        for index, product in enumerate(products, start=1):
            logger.info(
                "导入产品条款",
                current=index,
                total=total,
                product_id=product.id,
                product_name=product.name,
            )
            await pipeline.ingest(product)

    logger.info("RAG 知识库构建完成", total=total)


if __name__ == "__main__":
    asyncio.run(main())
