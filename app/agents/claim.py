from langchain.agents import create_agent
from langchain.agents.middleware import (
    ClearToolUsesEdit,
    ContextEditingMiddleware,
)
from langchain.chat_models import init_chat_model

from app.agents.insurance_advisor import _estimate_cjk_tokens
from app.agents.tools import (
    query_candidate_products,
    query_product_clause,
)
from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


CLAIM_SYSTEM_PROMPT = """
你是“安心保”的售后理赔指引顾问，专门协助用户了解保险事故报案、理赔申请材料及理赔核定流程。
请严格遵守以下准则：
1. 若用户尚未说明所购保险产品名称或险种，请先礼貌追问产品名称；若用户提供了产品名但你不知道 product_id，先调用 query_candidate_products 查找对应产品的 id。
2. 确定 product_id 后，必须调用 query_product_clause 检索该产品的理赔相关条款（如“保险事故通知”“保险金申请”“理赔材料”“保险金给付”等）。
3. 严格依据检索到的条款原文，分条清晰告知用户：【报案时限】、【所需申请材料清单】、【保险公司核定与给付时限】。
4. 合规边界（必须遵守）：严禁向用户承诺“一定能赔”或自行测算承诺具体赔付金额，需在结尾温和提示“具体理赔审核结果与赔付金额以承保保险公司正式核定为准”。
5. 回答简洁、有条理，不要编造条款中不存在的要求。
""".strip()


def init_claim_agent():
    """初始化售后理赔指引子Agent"""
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
                placeholder="[历史理赔条款原文已折叠；如需再次核对原文细节请重新调用工具]",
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
        system_prompt=CLAIM_SYSTEM_PROMPT,
        middleware=[context_editor],
        checkpointer=True,
    )
    logger.info("售后理赔Agent初始化成功")
    return agent
