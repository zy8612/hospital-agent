import os
from langchain_openai import ChatOpenAI
from memory.ltm_manager import save_user_fact

llm = ChatOpenAI(
    model="qwen3-max-2026-01-23",
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE")
)


def extract_and_save_memory(patient_id: str, user_input: str, ai_response: str):
    """在后台异步执行：分析医患对话并提取事实"""
    if not patient_id:
        return

    prompt = f"""
    你是一个记忆提取专家。请分析以下医患对话，提取需要长期记住的患者关键信息。
    【重点关注】：
    1. 患者的过敏史、慢性病史（如高血压、糖尿病）。
    2. 患者看病的偏好（如偏好上午/下午，喜欢特定医生）。
    3. 本次确认挂号的科室记录（如“挂了心血管内科”）。

    用户说：{user_input}
    AI回复：{ai_response}

    【输出要求】：
    如果没有值得记录的信息，请严格输出单字 "无"。
    如果有，请用一句话简短总结（例如："偏好下午看诊" 或 "近期有胸闷症状挂了心血管内科"）。
    """
    try:
        fact = llm.invoke(prompt).content.strip()
        if fact and "无" not in fact:
            save_user_fact(patient_id, fact)
    except Exception as e:
        print(f"记忆提取失败: {e}")