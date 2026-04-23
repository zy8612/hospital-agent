import os
import re
from langchain_openai import ChatOpenAI
from core.state import GraphState
from tools.java_api import get_default_patient_info_tool
from tools.milvus_rag import search_medical_department
from langgraph.prebuilt import create_react_agent

llm = ChatOpenAI(
    model="qwen3-max-2026-01-23",
    temperature=0,  # 分诊需要严谨，不需要太发散
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE")
)


# 注意：这里改成了 async，因为我们要使用 ainvoke
async def triage_node(state: GraphState):
    auth_token = state.get("auth_token")
    patient_name = state.get("patient_name")
    patient_id = state.get("patient_id")
    last_msg = state["messages"][-1].content

    if not patient_name and auth_token:
        try:
            info = get_default_patient_info_tool.invoke({"auth_token": auth_token})
            name_match = re.search(r"姓名【(.*?)】", info)
            id_match = re.search(r"ID【(.*?)】", info)
            if name_match and id_match:
                patient_name = name_match.group(1)
                patient_id = id_match.group(1)
        except:
            pass

    patient_name = patient_name or "咨询者"

    # 🌟 核心升级：给分诊专员配备工具箱
    tools = [search_medical_department]
    agent = create_react_agent(llm, tools)

    user_memory = state.get("user_memory", "无历史记忆")

    system_prompt = f"""
        你是医院的专业导诊助手。你的核心目标是快速帮患者确定要挂的科室，【严禁长篇大论做医学科普】！

        【患者长期记忆档案】：
        {user_memory}

        【执行规则】：
        1. 如果用户仅仅表达了挂号意图（如“我要挂号”、“老毛病又犯了”），但本次没有明确说出症状或科室：
           - 🌟 情况 A（有记忆）：如果【记忆档案】中记录了患者常看的科室或近期病史，请直接利用记忆为其敲定科室！并贴心地提及偏好。例如：“您好，看记录您的老毛病是胸闷，已为您锁定【心血管内科】，还需要按照您的习惯为您查下午的号源吗？” （此时必须在最后一行输出 <target_dept> 标签）。
           - 🌟 情况 B（无记忆）：如果记忆档案没有线索，绝不调用工具，直接回复：“好的，请问您哪里不舒服？或者您想直接挂哪个科室？”

        2. 如果用户直接说出了【明确的科室名称】（如“心血管内科”、“皮肤科”）：
           - 【绝不调用工具】！直接确认该科室。如果记忆中有该科室的医生偏好或时间偏好，可以顺便提及。

        3. 如果用户描述了【具体的病症】（如“肚子疼”）：
           - 【必须调用】 search_medical_department 工具，根据知识库的返回结果推荐 1 个最合适的科室。

        【确定科室后的格式要求（非常重要）】：
        只要你通过任何方式（记忆盲猜、用户指定、工具检索）明确了科室名称：
        - 必须在回复的最后一行，原封不动地输出标记：<target_dept>科室名称</target_dept> (例如：<target_dept>心血管内科</target_dept>)。
        - 必须主动引导下一步（如询问是否查排班）。
        """

    inputs = {"messages": [{"role": "system", "content": system_prompt}] + state["messages"]}

    print(f"🩺 [智能分诊] 正在思考如何处理: '{last_msg}'")
    result = await agent.ainvoke(inputs)

    # 👇 加入抓包日志，让你亲眼看到大模型的思考过程
    print("\n🕵️‍♂️ ======== 分诊 Agent 执行内幕 (抓包) ========")
    for msg in result["messages"]:
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            for tool_call in msg.tool_calls:
                print(f"🛠️ [AI 决定调用工具]: '{tool_call['name']}' 参数: {tool_call['args']}")
        elif msg.type == "tool":
            print(f"📦 [Milvus RAG 返回值]: {msg.content[:300]}... (截断)")
    print("====================================================\n")

    # 提取最后一条消息
    final_message = result["messages"][-1]
    reply_text = final_message.content

    # 提取科室并隐藏标签
    target_dept = state.get("target_dept")
    match = re.search(r"<target_dept>(.*?)</target_dept>", reply_text)
    if match:
        target_dept = match.group(1)
        reply_text = reply_text.replace(match.group(0), "").strip()

    final_message.content = reply_text

    return {
        "messages": [final_message],
        "patient_name": patient_name,
        "patient_id": patient_id,
        "target_dept": target_dept
    }