"""RAG 检索消融评测脚本：从父块生成口语问题并对比 4 种检索策略的 Hit@K / MRR / 延迟。"""

import asyncio
import json
import random
import sys
import time
from pathlib import Path
from uuid import UUID

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_milvus import Milvus
from sqlalchemy import select

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import APP_ROOT, settings
from app.infra.database import AsyncSessionFactory, close_database
from app.rag import create_vector_store
from app.rag.models import ParentChunk
from app.rag.retriever import create_reranker

DATASET_PATH = APP_ROOT / "data" / "eval_rag_local.json"
SAMPLE_SIZE = 40  # 测试题数量（可按需调成 30~50）

QUESTION_GEN_PROMPT = """
你是一名准备买保险的普通消费者。请根据下面这段保险条款，提出 1 个真实、自然的问题，使得这段条款正好能回答你的问题。
要求：
1. 尽量用日常口语或同义词提问（比如把“保险期间”说成“保多久”，把“责任免除”说成“哪些情况不赔”），不要整句照抄条款原文或章节标题。
2. 问题要具体明确，长度 10~30 个字。
3. 只输出这一句问题本身，不要任何前后缀或解释。
""".strip()


async def build_or_load_dataset() -> list[dict]:
    """第 1 阶段：如果本地已有测试集就直接加载；否则从 PG 抽样父块让 LLM 逆向生成测试集"""
    if DATASET_PATH.exists():
        data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        print(f"✅ 已加载现有测试集：{DATASET_PATH}（共 {len(data)} 条）")
        return data

    print(
        f"📝 未发现测试集，正在从 PostgreSQL 抽样 {SAMPLE_SIZE} 条父块生成测试问题..."
    )
    async with AsyncSessionFactory() as session:
        rows = (await session.scalars(select(ParentChunk))).all()

    # 过滤掉太短的无意义目录/空段落（长度至少 80 字）
    valid_chunks = [c for c in rows if len(c.content.strip()) >= 80]
    if not valid_chunks:
        raise ValueError("没有足够长的父块，请先导入条款。")
    sampled = random.Random(42).sample(
        valid_chunks, min(SAMPLE_SIZE, len(valid_chunks))
    )

    model = init_chat_model(
        model=settings.llm.chat_model,
        model_provider="deepseek",
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )

    dataset: list[dict] = []
    for idx, chunk in enumerate(sampled, start=1):
        section_str = " > ".join(chunk.section_path)
        prompt_input = f"章节：{section_str}\n条款内容：\n{chunk.content[:800]}"
        resp = await model.ainvoke(
            [
                {"role": "system", "content": QUESTION_GEN_PROMPT},
                {"role": "user", "content": prompt_input},
            ]
        )
        question = resp.text.strip().strip('"“”')
        dataset.append(
            {
                "id": idx,
                "product_id": chunk.product_id,
                "expected_parent_id": str(chunk.id),
                "section_path": section_str,
                "question": question,
            }
        )
        print(f"  [{idx}/{len(sampled)}] 产品{chunk.product_id} | Q: {question}")

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_PATH.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"✅ 测试集已保存至：{DATASET_PATH}")
    return dataset


async def search_parent_ids(
    vector_store: Milvus,
    mode: str,
    query: str,
    product_id: int,
) -> list[str]:
    """按指定策略检索，返回去重保序后的 Top-5 parent_id 列表"""
    expr = f"product_id == {product_id}"

    # 取稍多子块（k=8），防止同一父块的多个子块占满名额导致凑不够 5 个不同父块
    if mode == "1_pure_dense":
        docs = await vector_store.asimilarity_search(
            query=query,
            k=8,
            expr=expr,
            ranker_type="weighted",
            ranker_params={"weights": [1.0, 0.0]},
        )
    elif mode == "2_pure_bm25":
        docs = await vector_store.asimilarity_search(
            query=query,
            k=8,
            expr=expr,
            ranker_type="weighted",
            ranker_params={"weights": [0.0, 1.0]},
        )
    elif mode == "3_hybrid_rrf":
        docs = await vector_store.asimilarity_search(
            query=query,
            k=8,
            expr=expr,
            ranker_type="rrf",
            ranker_params={"k": 60},
        )
    elif mode == "4_hybrid_rerank":
        docs = await vector_store.asimilarity_search(
            query=query,
            k=8,
            fetch_k=15,
            expr=expr,
            reranker=create_reranker(query),
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    parent_ids = list(dict.fromkeys(d.metadata["parent_id"] for d in docs))
    return parent_ids[:5]


async def evaluate_mode(
    vector_store: Milvus, mode: str, label: str, dataset: list[dict]
) -> dict:
    """跑完整个测试集，计算 Hit@1 / Hit@3 / Hit@5 / MRR@5 / 平均延迟"""
    hit1 = hit3 = hit5 = 0
    mrr_sum = 0.0
    latencies_ms: list[float] = []
    misses: list[dict] = []

    for item in dataset:
        t0 = time.perf_counter()
        pred_ids = await search_parent_ids(
            vector_store, mode, item["question"], item["product_id"]
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        target = item["expected_parent_id"]
        if target in pred_ids:
            rank = pred_ids.index(target) + 1  # 1-based 排名
            if rank <= 1:
                hit1 += 1
            if rank <= 3:
                hit3 += 1
            if rank <= 5:
                hit5 += 1
            mrr_sum += 1.0 / rank
        else:
            misses.append(item)

    n = len(dataset)
    return {
        "label": label,
        "hit@1": hit1 / n,
        "hit@3": hit3 / n,
        "hit@5": hit5 / n,
        "mrr@5": mrr_sum / n,
        "avg_ms": sum(latencies_ms) / n,
        "misses": misses,
    }


async def main() -> None:
    load_dotenv(APP_ROOT / ".env")
    try:
        await run_evaluation()
    finally:
        await close_database()


async def run_evaluation() -> None:
    dataset = await build_or_load_dataset()

    if not dataset:
        raise ValueError("没有可用的评测题，请先导入条款。")
    ids = [UUID(item["expected_parent_id"]) for item in dataset]
    async with AsyncSessionFactory() as session:
        current = set(
            (
                await session.scalars(
                    select(ParentChunk.id).where(ParentChunk.id.in_(ids))
                )
            ).all()
        )
    if any(UUID(row["expected_parent_id"]) not in current for row in dataset):
        raise ValueError(
            "评测集与当前父块不匹配，请备份并移走 data/eval_rag_local.json 后重新生成。"
        )
    vector_store = create_vector_store()

    modes = [
        ("1_pure_dense", "① 纯向量检索 (Dense)"),
        ("2_pure_bm25", "② 纯关键词检索 (BM25)"),
        ("3_hybrid_rrf", "③ 混合检索 (Dense+BM25 RRF)"),
        ("4_hybrid_rerank", "④ 混合检索 + 阿里 Rerank"),
    ]

    results = []
    try:
        for mode_key, label in modes:
            print(f"\n🚀 正在评测：{label} ...")
            res = await evaluate_mode(vector_store, mode_key, label, dataset)
            results.append(res)
    finally:
        vector_store.client.close()

    # 打印对比汇总表
    print("\n" + "=" * 78)
    print(
        f"{'检索策略':<28} | {'Hit@1':>7} | {'Hit@3':>7} | {'Hit@5':>7} | {'MRR@5':>7} | {'平均耗时':>8}"
    )
    print("-" * 78)
    for r in results:
        print(
            f"{r['label']:<28} | "
            f"{r['hit@1'] * 100:>6.1f}% | "
            f"{r['hit@3'] * 100:>6.1f}% | "
            f"{r['hit@5'] * 100:>6.1f}% | "
            f"{r['mrr@5']:>7.3f} | "
            f"{r['avg_ms']:>6.0f}ms"
        )
    print("=" * 78)

    # 打印线上方案仍未命中的前 3 个 Badcase，供你做误差分析！
    rerank_misses = results[-1]["misses"]
    if rerank_misses:
        print(
            f"\n🔍 混合+Rerank 仍未命中的 Badcase（共 {len(rerank_misses)} 条，展示前 3 条）："
        )
        for m in rerank_misses[:3]:
            print(
                f"  - [产品{m['product_id']}] 问题：{m['question']}  (目标章节：{m['section_path']})"
            )


if __name__ == "__main__":
    asyncio.run(main())
