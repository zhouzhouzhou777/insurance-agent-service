import os
from contextlib import asynccontextmanager

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.config import APP_ROOT, settings
from app.core.exceptions import ApplicationError
from app.core.logging import configure_logging, get_logger
from app.modules.chat.router import router as chat_router
from app.modules.chat_thread.router import router as chat_thread_router
from app.modules.product.router import router as product_router

load_dotenv(APP_ROOT / ".env")

configure_logging(settings.logging.level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"【{settings.app.name}】应用启动中...")
    from app.agents.orchestrator import init_insurance_orchestrator
    from app.infra.checkpointer import close_checkpointer, init_checkpointer
    from app.infra.database import check_database, close_database
    from app.infra.redis import close_redis, init_redis
    from app.rag import close_rag

    try:
        # 检查业务数据库连接
        await check_database()

        await init_redis()

        # 初始化Checkpointer，存储全局快照
        checkpointer = await init_checkpointer()

        app.state.agent = init_insurance_orchestrator(checkpointer)

        yield
    finally:
        logger.info("应用关闭中... ")
        if os.getenv("LANGFUSE_TRACING_ENABLED", "").lower() == "true":
            from langfuse import get_client

            get_client().flush()
        # 关闭RAG资源
        close_rag()

        # 关闭Checkpointer连接池
        await close_checkpointer()

        await close_redis()

        # 关闭SQLAlchemy连接池
        await close_database()


app = FastAPI(
    title=settings.app.name,
    debug=settings.app.debug,
    lifespan=lifespan,
)

app.include_router(chat_thread_router)
app.include_router(product_router)
app.include_router(chat_router)


@app.get("/health", summary="健康检测接口")
async def health_check() -> dict[str, str]:
    logger.info("执行健康检查")
    return {"status": "ok"}


@app.exception_handler(ApplicationError)
async def handle_application_error(
    request: Request,
    exc: ApplicationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": exc.code,
            "message": exc.message,
        },
    )


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app", host=settings.app.host, port=settings.app.port, reload=False
    )
