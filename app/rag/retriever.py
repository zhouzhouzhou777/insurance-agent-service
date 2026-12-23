import hashlib
import json
import random
from uuid import UUID

from langchain_milvus import Milvus
from pymilvus import Function, FunctionType

from app.core.config import settings
from app.core.logging import get_logger
from app.infra.database import AsyncSessionFactory
from app.infra.redis import get_redis
from app.rag.models import ParentChunk
from app.rag.repository import ParentChunkRepository

logger = get_logger(__name__)


def create_reranker(query: str) -> Function:
    """milvus的reranker function，这里采用ali的重排模型"""
    return Function(
        name="dashscope_semantic_ranker",
        input_field_names=["text"],
        function_type=FunctionType.RERANK,
        params={
            "reranker": "model",
            "provider": "ali",
            "model_name": "gte-rerank-v2",
            "queries": [query],
            "max_client_batch_size": 5,
        },
    )


def _build_cache_key(product_id: int, k: int, query: str) -> str:
    """1. 把查询条件拼成唯一的 Redis Key"""
    normalized = " ".join(query.strip().lower().split())
    query_hash = hashlib.md5(normalized.encode("utf-8")).hexdigest()
    return f"rag:clause:v1:{product_id}:{k}:{query_hash}"


def _serialize_chunks(chunks: list[ParentChunk]) -> str:
    """2. 存进 Redis 前：把 ParentChunk 对象列表转成 JSON 字符串"""
    return json.dumps(
        [
            {
                "id": str(c.id),
                "product_id": c.product_id,
                "clause_name": c.clause_name,
                "section_path": c.section_path,
                "content": c.content,
            }
            for c in chunks
        ],
        ensure_ascii=False,
    )


def _deserialize_chunks(raw: str) -> list[ParentChunk]:
    """3. 从 Redis 取出后：把 JSON 字符串还原回 ParentChunk 对象列表"""
    items = json.loads(raw)
    return [
        ParentChunk(
            id=UUID(item["id"]),
            product_id=item["product_id"],
            clause_name=item["clause_name"],
            section_path=item["section_path"],
            content=item["content"],
        )
        for item in items
    ]


class ParentChunkRetriever:
    def __init__(self, vector_store: Milvus):
        self.vector_store = vector_store
        logger.info("RAG Retriever 初始化完成")

    async def retrieve(self, query: str, k: int, product_id: int) -> list[ParentChunk]:
        redis_client = get_redis()
        cache_key = _build_cache_key(product_id, k, query)

        # 优先读取相同产品和查询的缓存。
        if redis_client is not None:
            try:
                cached = await redis_client.get(cache_key)
                if cached is not None:
                    logger.info("RAG检索命中Redis缓存", key=cache_key)
                    return _deserialize_chunks(cached)
            except Exception as e:
                logger.warning("读取Redis缓存失败，降级直查Milvus", error=str(e))

        # 在指定产品内混合检索并重排，得到子块
        child_chunks = await self.vector_store.asimilarity_search(
            query=query,
            k=k,
            fetch_k=10,
            expr=f"product_id == {product_id}",
            reranker=create_reranker(query),
        )

        # 提取 parent_id，并按照召回顺序去重
        parent_ids = list(
            dict.fromkeys(child.metadata["parent_id"] for child in child_chunks)
        )
        if not parent_ids:
            result: list[ParentChunk] = []
        else:
            # 根据 parent_id 批量查询父块
            async with AsyncSessionFactory() as session:
                repository = ParentChunkRepository(session)
                parent_chunks = await repository.list_by_ids(parent_ids)

            # 按照子块召回顺序组装父文档
            parent_chunk_map = {str(parent.id): parent for parent in parent_chunks}
            result = [
                parent_chunk_map[parent_id]
                for parent_id in parent_ids
                if parent_id in parent_chunk_map
                and parent_chunk_map[parent_id].product_id == product_id
            ]

        # 回写缓存。
        if redis_client is not None:
            try:
                # 没查到结果只缓存 60 秒（防缓存穿透）；查到了缓存 1 小时+随机抖动（防缓存雪崩）
                ttl = (
                    60
                    if not result
                    else settings.redis.rag_cache_ttl + random.randint(0, 300)
                )
                await redis_client.set(cache_key, _serialize_chunks(result), ex=ttl)
            except Exception as e:
                logger.warning("写入Redis缓存失败", error=str(e))

        return result
