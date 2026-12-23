from typing import Annotated

from fastapi import APIRouter, Depends, Header, Request
from fastapi.sse import EventSourceResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import RateLimitExceededError
from app.infra.database import get_session
from app.infra.redis import is_rate_limited

from .schemas import ChatRequest
from .service import ChatService

router = APIRouter(prefix="/api/v1/chat", tags=["与AI对话接口"])


def get_chat_service(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    agent = request.app.state.agent
    return ChatService(session, agent)


async def check_chat_rate_limit(
    user_id: Annotated[int, Header(alias="x-user-id")],
) -> None:
    if await is_rate_limited(
        f"ratelimit:chat:user:{user_id}", limit=5, window_seconds=60
    ):
        raise RateLimitExceededError()


async def get_owned_chat(
    request: ChatRequest,
    user_id: Annotated[int, Header(alias="x-user-id")],
    service: ChatService = Depends(get_chat_service),
) -> ChatService:
    # 在 SSE 写入响应头之前完成归属校验，保留正常的 HTTP 错误码。
    await service.require_owner(user_id, request)
    return service


@router.post(
    "",
    response_class=EventSourceResponse,
    dependencies=[Depends(check_chat_rate_limit)],
)
async def chat(
    request: ChatRequest,
    user_id: Annotated[int, Header(alias="x-user-id")],
    service: ChatService = Depends(get_owned_chat),
):

    async for sse in service.chat_stream(user_id, request):
        yield sse
