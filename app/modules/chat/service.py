import os
from collections.abc import AsyncIterator

from fastapi.sse import ServerSentEvent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.chat.schemas import ChatRequest
from app.modules.chat_thread.exceptions import ChatThreadNotFoundError
from app.modules.chat_thread.repository import ChatThreadRepository


class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.repository = ChatThreadRepository(session)
        self.agent = agent

    async def require_owner(self, user_id: int, request: ChatRequest) -> None:
        # 校验会话是否属于当前用户
        thread = await self.repository.find_owned(
            request.thread_id,
            user_id,
        )
        if thread is None:
            raise ChatThreadNotFoundError

    async def chat_stream(
        self,
        user_id: int,
        request: ChatRequest,
    ) -> AsyncIterator[ServerSentEvent]:
        _input = {"messages": [HumanMessage(content=request.message)]}
        config = {"configurable": {"thread_id": str(request.thread_id)}}
        if os.getenv("LANGFUSE_TRACING_ENABLED", "").lower() == "true":
            from langfuse.langchain import CallbackHandler

            config.update(
                {
                    "callbacks": [CallbackHandler()],
                    "metadata": {
                        "langfuse_session_id": str(request.thread_id),
                        "langfuse_user_id": str(user_id),
                        "langfuse_tags": ["insurance-agent-service"],
                    },
                }
            )

        # 使用v3协议获取异步事件流
        stream = await self.agent.astream_events(
            _input,
            config,
            version="v3",
        )

        # 只读取消息中的文本增量
        async for event in stream:
            method = event["method"]
            if method == "messages":
                data = event["params"]["data"][0]
                if isinstance(data, AIMessage):
                    yield ServerSentEvent(data=data.text, event="message")
                elif (
                    isinstance(data, dict)
                    and data.get("delta")
                    and data["delta"].get("text")
                ):
                    yield ServerSentEvent(
                        data=data["delta"].get("text"), event="message"
                    )

        # 返回结束标识
        yield ServerSentEvent(data="[DONE]", event="done")
