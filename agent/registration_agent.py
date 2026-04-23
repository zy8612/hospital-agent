import os
import json
import datetime
from langchain_openai import ChatOpenAI
from core.state import GraphState
from tools.java_api import (
    get_doctor_schedule_tool,
    get_specific_slots_tool,
    create_appointment_tool,
    get_default_patient_info_tool
)
from langgraph.prebuilt import create_react_agent

llm = ChatOpenAI(
    model="qwen3-max-2026-01-23",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE")
)

async def registration_node(state: GraphState):
    target_dept = state.get("target_dept")
    auth_token = state.get("auth_token")

    if not target_dept:
        return {"messages": [{"role": "assistant", "content": "抱歉，请先告诉我您的症状或想挂哪个科室，我好为您查询排班。"}]}

    current_year = datetime.datetime.now().year

    try:
        all_tools = [
            get_doctor_schedule_tool,
            get_specific_slots_tool,
            get_default_patient_info_tool,
            create_appointment_tool
        ]

        agent = create_react_agent(llm, all_tools)

        system_prompt = f"""
                你是医院高级挂号专员。请根据用户的【最新回复】，判断当前阶段并执行。

                目标科室: 【{target_dept}】
                当前年份: {current_year}年
                Token: {auth_token}

                阶段1. 查排班：
                - 调用 get_doctor_schedule_tool 查排班，展示给用户 -> 停止执行！

                阶段2. 查具体号源：
                - 提取信息并调用 get_specific_slots_tool，将查到的时段展示给用户 -> 停止执行！

                阶段3. 确认与下单：
                - 🌟如果用户选定了具体时间段：
                  1. 先调用 get_default_patient_info_tool 获取患者姓名。
                  2. 汇总信息向用户确认：“已为您准备好预约... 确定下单吗？”
                  3. ⚠️【必须指令】：必须在你回复的最末尾附带特殊标记：[UI:ConfirmOrder] -> 然后停止执行！（绝不准擅自调用下单工具！）

                - 🌟如果用户明确回复确认下单/好的/同意：
                  1. 提取对应时间段的 `slotId`。
                  2. 调用 create_appointment_tool 完成下单。
                  3. 将成功结果反馈给用户 -> 停止执行！
                """

        inputs = {"messages": [{"role": "system", "content": system_prompt}] + state["messages"]}
        result = await agent.ainvoke(inputs)

        # 拦截大模型的输出，将真实的 ID 写入 State 购物车！
        state_updates = {"messages": [result["messages"][-1]]}

        for msg in result["messages"]:
            if msg.type == "tool":
                try:
                    data = json.loads(msg.content)
                    if data.get("ok"):
                        if data.get("departmentId"):
                            state_updates["target_dept_id"] = data["departmentId"]
                        if data.get("doctorId"):
                            state_updates["doctor_id"] = data["doctorId"]
                            state_updates["doctor_name"] = data["doctorName"]
                except:
                    pass

        return state_updates

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"messages": [{"role": "assistant", "content": f"系统连接异常: {str(e)}"}]}