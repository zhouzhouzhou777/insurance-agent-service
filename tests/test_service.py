"""离线测试。只在测试进程中配置虚拟凭据，禁用外部追踪。"""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

os.environ.update(
    APP_NAME="offline",
    DB_PASSWORD="test-only",
    DEEPSEEK_API_KEY="test-only",
    LANGFUSE_TRACING_ENABLED="false",
    LANGSMITH_TRACING="false",
    REDIS_RAG_CACHE_TTL="3600",
    LOGGING_LEVEL="ERROR",
)

from fastapi.testclient import TestClient
from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agents import claim, insurance_advisor
from app.agents.intent_router import intent_router
from app.agents.orchestrator import init_insurance_orchestrator
from app.infra.redis import is_rate_limited
from app.main import app
from app.modules.chat_thread.repository import ChatThreadRepository
from app.rag.models import ParentChunk
from app.rag.retriever import ParentChunkRetriever, _build_cache_key
from scripts.eval_rag import evaluate_mode


class ChatTests(TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        app.state.agent = init_insurance_orchestrator(InMemorySaver())
        self.body = {"message": "你好！", "thread_id": str(uuid4())}
        self.headers = {"x-user-id": "42"}

    def post(self):
        return self.client.post("/api/v1/chat", json=self.body, headers=self.headers)

    def test_greeting_sse_without_model(self):
        with (
            patch.object(ChatThreadRepository, "find_owned", return_value=object()),
            patch.object(intent_router, "model") as model,
        ):
            response = self.post()
            model.ainvoke.assert_not_called()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            response.headers["content-type"].startswith("text/event-stream")
        )
        data = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        self.assertIn("您好", data[0])
        self.assertEqual(data[-1], "[DONE]")
        self.assertIn("event: done", response.text)
        self.assertIn("[DONE]", response.text)

    def test_not_owned_returns_json_before_stream(self):
        with patch.object(ChatThreadRepository, "find_owned", return_value=None):
            response = self.post()
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "CHAT_THREAD_NOT_FOUND")

    def test_rate_limited_before_sse(self):
        with (
            patch(
                "app.modules.chat.router.is_rate_limited", return_value=True
            ) as limited,
            patch.object(ChatThreadRepository, "find_owned") as lookup,
        ):
            response = self.post()
            limited.assert_awaited_once_with(
                "ratelimit:chat:user:42", limit=5, window_seconds=60
            )
            lookup.assert_not_awaited()
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json()["code"], "RATE_LIMIT_EXCEEDED")


class ContextTests(TestCase):
    def test_only_old_outputs_fold_in_model_input(self):
        for module, init in [
            (insurance_advisor, insurance_advisor.init_insurance_advisor),
            (claim, claim.init_claim_agent),
        ]:
            with (
                self.subTest(agent=module.__name__),
                patch.object(module, "create_agent") as factory,
            ):
                init()
                options = factory.call_args.kwargs
                middleware = options["middleware"][0]
                messages = [HumanMessage("要哪些材料？")]
                for call_id, text in [("a", "旧条款" * 1200), ("b", "最新条款")]:
                    messages.extend(
                        [
                            AIMessage(
                                "",
                                tool_calls=[
                                    {
                                        "id": call_id,
                                        "name": "query_product_clause",
                                        "args": {},
                                    }
                                ],
                            ),
                            ToolMessage(text, tool_call_id=call_id),
                        ]
                    )
                request = ModelRequest(model=options["model"], messages=messages)
                handler = MagicMock()
                middleware.wrap_model_call(request, handler)
                edited = handler.call_args.args[0].messages
                self.assertIn("折叠", edited[2].content)
                self.assertEqual(edited[2].tool_call_id, "a")
                self.assertEqual(edited[-1].content, "最新条款")
                self.assertEqual(request.messages[2].content, "旧条款" * 1200)

    def test_sample_set(self):
        rows = json.loads(
            (Path(__file__).parents[1] / "data/eval_rag_dataset.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({row["question"] for row in rows}), len(rows))
        self.assertEqual(len({row["expected_parent_id"] for row in rows}), len(rows))


def child(parent_id):
    return SimpleNamespace(metadata={"parent_id": str(parent_id)})


class RetrievalTests(IsolatedAsyncioTestCase):
    async def test_rate_limit_window(self):
        client = MagicMock()
        pipe = MagicMock()
        client.pipeline.return_value.__aenter__.return_value = pipe
        pipe.execute = AsyncMock(side_effect=[[5, False], [6, False]])
        with patch("app.infra.redis.get_redis", return_value=client):
            self.assertFalse(await is_rate_limited("user", 5, 60))
            self.assertTrue(await is_rate_limited("user", 5, 60))
            client.pipeline.assert_called_with(transaction=True)
            pipe.expire.assert_called_with("user", 60, nx=True)
        with patch("app.infra.redis.get_redis", return_value=None):
            self.assertFalse(await is_rate_limited("user", 5, 60))

    async def test_cache_miss_order_and_hit(self):
        a, b = [
            ParentChunk(
                id=uuid4(),
                product_id=7,
                clause_name="demo",
                section_path=[s],
                content=s,
            )
            for s in ["甲", "乙"]
        ]
        store, cache = AsyncMock(), AsyncMock()
        store.asimilarity_search.return_value = [child(b.id), child(a.id), child(b.id)]
        cache.get.return_value = None
        retriever = ParentChunkRetriever(store)
        with (
            patch("app.rag.retriever.get_redis", return_value=cache),
            patch("app.rag.retriever.AsyncSessionFactory"),
            patch(
                "app.rag.retriever.ParentChunkRepository.list_by_ids",
                return_value=[a, b],
            ) as query,
        ):
            rows = await retriever.retrieve("材料", 3, 7)
            query.assert_awaited_once_with([str(b.id), str(a.id)])
            self.assertEqual([row.content for row in rows], ["乙", "甲"])
            self.assertEqual(
                store.asimilarity_search.call_args.kwargs["expr"], "product_id == 7"
            )
            self.assertTrue(3600 <= cache.set.call_args.kwargs["ex"] <= 3900)
            cache.get.return_value = cache.set.call_args.args[1]
            cached = await retriever.retrieve("材料", 3, 7)
            self.assertEqual([row.id for row in cached], [b.id, a.id])
            store.asimilarity_search.assert_awaited_once()

    async def test_cache_key_scope(self):
        self.assertEqual(
            _build_cache_key(1, 3, " A  B "), _build_cache_key(1, 3, "a b")
        )
        self.assertNotEqual(_build_cache_key(1, 3, "a"), _build_cache_key(2, 3, "a"))
        self.assertNotEqual(_build_cache_key(1, 3, "a"), _build_cache_key(1, 5, "a"))

    async def test_redis_error_and_empty_ttl(self):
        store, cache = AsyncMock(), AsyncMock()
        cache.get.side_effect = TimeoutError()
        store.asimilarity_search.return_value = []
        with patch("app.rag.retriever.get_redis", return_value=cache):
            self.assertEqual(
                await ParentChunkRetriever(store).retrieve("材料", 3, 7), []
            )
        store.asimilarity_search.assert_awaited_once()
        self.assertEqual(cache.set.call_args.kwargs["ex"], 60)

    async def test_parent_metrics_after_deduplication(self):
        store = AsyncMock()
        store.asimilarity_search.return_value = [child("B"), child("B"), child("A")]
        dataset = [
            {"question": q, "expected_parent_id": q, "product_id": 7}
            for q in ["A", "B", "C"]
        ]
        for mode in ["1_pure_dense", "2_pure_bm25", "3_hybrid_rrf", "4_hybrid_rerank"]:
            metrics = await evaluate_mode(store, mode, mode, dataset)
            self.assertAlmostEqual(metrics["hit@1"], 1 / 3)
            self.assertAlmostEqual(metrics["hit@5"], 2 / 3)
            self.assertAlmostEqual(metrics["mrr@5"], 0.5)
            self.assertEqual(metrics["misses"], dataset[-1:])
