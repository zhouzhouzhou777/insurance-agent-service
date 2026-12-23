from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
)
from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage

from app.agents.tools import (
    query_candidate_products,
    query_product_clause,
)
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


SYSTEM_PROMPT = """
你是“安心保”的智能保险顾问。
- 你需要使用专业、准确、容易理解的语言回答用户的保险问题。
- 当信息不足时，应先向用户追问，形成用户画像。
- 给用户推荐保险方案时，必须先查询候选产品，根据用户画像，推荐合适的保险组合。当前仅提供咨询，不支持保存或提交方案。
- 回答保险产品的条款问题时，必须先调用query_product_clause查询对应产品的保险条款，再根据检索结果回答。
- 你的回答必须是基于检索到的保险条款，不要编造保险条款中没有的信息。如果没有相关条款，如实告知用户。
- 回答要简短、精确，不要长篇大论。
"""


def _estimate_cjk_tokens(messages: Sequence[BaseMessage]) -> int:
    total_chars = sum(len(str(m.content)) for m in messages)
    return int(total_chars * 0.7)


def init_insurance_advisor():
    """初始化保险顾问Agent"""
    model = init_chat_model(
        model=settings.llm.chat_model,
        model_provider="deepseek",
        api_key=settings.llm.api_key,
        extra_body={"thinking": {"type": "disabled"}},
    )

    context_editor = ContextEditingMiddleware(
        edits=[
            ClearToolUsesEdit(
                trigger=2000,
                keep=1,
                placeholder="[历史检索原文已折叠以节省上下文；结论见上轮回复，如需再次核对原文请重新调用工具]",
            )
        ],
        token_counter=_estimate_cjk_tokens,
    )

    agent = create_agent(
        model=model,
        tools=[
            query_candidate_products,
            query_product_clause,
        ],
        system_prompt=SYSTEM_PROMPT,
        middleware=[context_editor],
        checkpointer=True,
    )
    logger.info("保险顾问Agent初始化成功（已启用历史ToolMessage上下文折叠）")
    return agent
