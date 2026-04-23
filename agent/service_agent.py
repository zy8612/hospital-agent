# agent/service_agent.py
import os
from langchain_openai import ChatOpenAI
from core.state import GraphState
from tools.local_rag_tool import query_local_hospital_manual
from langgraph.prebuilt import create_react_agent

llm = ChatOpenAI(
    model="qwen3-max-2026-01-23",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE")
)

async def service_node(state: GraphState):
    """改进后的金牌客服节点：基于 React 模式自主检索本地 RAG。"""

    # 注入工具
    tools = [query_local_hospital_manual]

    # 创建子 Agent
    agent = create_react_agent(llm, tools)

    system_prompt = """
    你是医院的“金牌政务客服”。
    你的唯一任务是基于本地手册回答关于：交通导航、医院规定、门诊时间、医保政策等问题。

    【行为准则】：
    1. 必须调用工具检索信息，严禁凭空编造！
    2. 如果手册里没有答案，请告诉用户：“抱歉，手册中暂未收录此项规定，建议您拨打导诊台电话：0591-XXXXXX 进一步确认。”
    3. 语气要亲切、专业。
    """

    # 将对话记录传给子 Agent
    inputs = {"messages": [{"role": "system", "content": system_prompt}] + state["messages"]}

    print("💁‍♀️ [智能客服] 正在查阅本地手册并思考回答...")
    result = await agent.ainvoke(inputs)

    # 返回 Agent 思考后的最后一条消息
    return {"messages": [result["messages"][-1]]}