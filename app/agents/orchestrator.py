from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agents.chitchat import init_chitchat_agent
from app.agents.claim import init_claim_agent
from app.agents.insurance_advisor import init_insurance_advisor
from app.agents.schemas import InsuranceAgentState, Intent

from .intent_router import intent_router

# 一、定义节点


# 路由节点
async def route_node(
    state: InsuranceAgentState,
) -> Command[Intent]:
    """结合上轮工作流和最近一条可见回复判断用户意图。"""
    # 获取active_workflow，也就是上一轮会话的工作流
    previous_workflow = state.get("active_workflow", "")
    # 获取上轮AI消息
    previous_ai_message = find_previous_ai_message(state["messages"])
    # 拼接上下文
    context = (
        f"上轮对话工作流:{previous_workflow}\n上轮对话AI回复:{previous_ai_message}"
    )
    # 意图识别
    result = await intent_router.route(state["messages"][-1].content, context)

    # 返回str，说明是寒暄，直接返回固定回复，跳至END
    if isinstance(result, str):
        return Command(
            update={
                "messages": [AIMessage(content=result)],
                "previous_workflow": previous_workflow,
                "active_workflow": "chitchat",
            },
            goto=END,
        )

    # 返回RouteResult，记录上轮工作流、本轮工作流
    return Command(
        update={
            "previous_workflow": previous_workflow,
            "active_workflow": result.intent,
        },
        goto=result.intent,
    )


def find_previous_ai_message(messages: list[BaseMessage]) -> str:
    """查找本轮用户消息之前最近一条可展示的AI回复"""

    for message in reversed(messages[:-1]):
        # 跳过非AIMessage
        if not isinstance(message, AIMessage):
            continue
        # 跳过工具消息
        if message.tool_calls:
            continue
        # 如果是正常AIMessage，直接返回
        if message.text:
            return message.text
    # 如果是空消息
    return ""


# 人工节点
def human_handoff_node(state: InsuranceAgentState) -> dict:
    return {
        "messages": [
            AIMessage("当前服务暂不支持转接，请通过保险公司的人工客服渠道咨询。")
        ]
    }


# fallback节点
def fallback_node(state: InsuranceAgentState) -> dict:
    return {
        "messages": [
            AIMessage(
                "我还不能确定你的需求，请说明是想咨询保险、推荐方案还是办理理赔。"
            )
        ]
    }


# 二、定义主Graph
def init_insurance_orchestrator(
    checkpointer: AsyncPostgresSaver,
):
    """初始化保险顾问主Graph"""

    builder = StateGraph(
        InsuranceAgentState,
    )
    builder.add_node("route", route_node)
    builder.add_node("chitchat", init_chitchat_agent())
    builder.add_node("recommendation_plan", init_insurance_advisor())
    builder.add_node("claim", init_claim_agent())
    builder.add_node("human_handoff", human_handoff_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "route")
    builder.add_edge("chitchat", END)
    builder.add_edge("recommendation_plan", END)
    builder.add_edge("claim", END)
    builder.add_edge("human_handoff", END)
    builder.add_edge("fallback", END)

    return builder.compile(checkpointer=checkpointer)
