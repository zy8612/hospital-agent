import os
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from core.state import GraphState


class Router(BaseModel):
    next: str = Field(description="严格输出 'Triage'、'Registration'、'Policy' 或 'Human' 之一。")


ROUTING_SYSTEM_PROMPT = """你是医院的一体化服务总调度(Supervisor)。
请根据对话历史最后一条【用户的话】以及当前的【科室状态】，选择下一步路由：

【关键业务规则】
1. 'Triage' (分诊节点):
   - 🌟 只要【当前尚未确定目标科室】，无论用户是单纯说“帮我挂号”，还是直接报出了科室名字（如“心血管内科”），或者描述了症状，一律路由到此项！让分诊助手将科室写入系统。
   - 或者用户明确要求重新分诊/换个科室看病。

2. 'Registration' (挂号节点):
   - 🌟 只有在【当前已确定目标科室】的前提下，且用户明确在推进挂号流程（如“查一下排班”、“选孙佳琪医生”等），才允许路由到此项。

3. 'Policy' (客服节点):
   - 用户询问医院规定、交通导航、医保、上班时间等。

4. 'Human' (人工):
   - 要求转人工或无法识别。

【输出要求】
- 只能输出 JSON，且只能包含 next 字段。
"""


def supervisor_node(state: GraphState):
    llm = ChatOpenAI(
        model="qwen3-max-2026-01-23",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE")
    )
    supervisor_agent = llm.with_structured_output(Router)

    target_dept = state.get("target_dept")
    dept_info = f"【科室状态】：当前已确定目标科室为 '{target_dept}'。" if target_dept else "【科室状态】：当前尚未确定目标科室（为空）。"

    decision = supervisor_agent.invoke(
        [{"role": "system", "content": f"{ROUTING_SYSTEM_PROMPT}\n\n{dept_info}"}] + state["messages"]
    )

    # 👇 核心物理防线：绝对禁止在没有科室的情况下进入挂号节点！
    if decision.next == "Registration" and not target_dept:
        print(f"⚠️ [安全拦截] 大模型试图在无科室状态下直闯 Registration，已强制打回 Triage！")
        decision.next = "Triage"

    print(f"🚦 [路由调度] -> {decision.next}")
    return {"next": decision.next}