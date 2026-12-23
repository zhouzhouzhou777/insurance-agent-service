"""延迟创建在线检索器，离线评测和导入模型时不连接向量库。"""

from functools import lru_cache

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_milvus import BM25BuiltInFunction, Milvus

from app.core.config import settings
from app.rag.retriever import ParentChunkRetriever


def create_vector_store() -> Milvus:
    return Milvus(
        embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
        collection_name="insurance_collection",
        builtin_function=BM25BuiltInFunction(analyzer_params={"type": "chinese"}),
        vector_field=["dense", "sparse"],
        connection_args={"uri": settings.rag.milvus_url},
        auto_id=True,
    )


@lru_cache(maxsize=1)
def get_retriever() -> ParentChunkRetriever:
    return ParentChunkRetriever(create_vector_store())


def close_rag() -> None:
    if get_retriever.cache_info().currsize:
        get_retriever().vector_store.client.close()
        get_retriever.cache_clear()
