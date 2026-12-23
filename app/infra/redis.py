from redis.asyncio import Redis

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_redis_client: Redis | None = None


async def init_redis() -> Redis | None:
    """初始化异步 Redis 客户端（连接失败时降级，不阻塞主服务启动）"""
    global _redis_client
    client = None
    try:
        client = Redis.from_url(
            settings.redis.url,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        await client.ping()
        _redis_client = client
        logger.info("Redis连接池初始化成功", url=settings.redis.url)
    except Exception as e:
        if client is not None:
            await client.aclose()
        _redis_client = None
        logger.warning("Redis连接失败，将降级为无缓存模式", error=str(e))
    return _redis_client


def get_redis() -> Redis | None:
    return _redis_client


async def close_redis() -> None:
    global _redis_client
    if _redis_client is not None:
        await _redis_client.aclose()
        _redis_client = None
        logger.info("Redis连接池已关闭")


async def is_rate_limited(key: str, limit: int, window_seconds: int) -> bool:
    """
    固定窗口限流：在 window_seconds 秒内最多允许 limit 次请求。
    返回 True 表示被限流，False 表示放行。
    """
    client = get_redis()
    if client is None:
        return False  # Redis 不可用时放行（降级）

    try:
        # 计数和首次设置 TTL 在同一事务提交，后续请求不刷新窗口。
        async with client.pipeline(transaction=True) as pipe:
            pipe.incr(key)
            pipe.expire(key, window_seconds, nx=True)
            count, _ = await pipe.execute()
        return count > limit
    except Exception as e:
        logger.warning("Redis限流检查失败，降级放行", key=key, error=str(e))
        return False
