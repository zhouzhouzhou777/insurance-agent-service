"""在已创建的 PostgreSQL 数据库中补建缺少的业务表，不清空已有表。"""

import asyncio

from app.common.models import Base
from app.infra.database import close_database, engine
from app.modules.chat_thread.models import ChatThread
from app.modules.product.models import Product
from app.rag.models import ParentChunk


async def main() -> None:
    try:
        tables = [model.__table__ for model in (Product, ChatThread, ParentChunk)]
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all, tables=tables)
    finally:
        await close_database()


if __name__ == "__main__":
    asyncio.run(main())
