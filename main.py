import uuid
import json
import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from core.workflow import hospital_app
from langchain_core.messages import HumanMessage

from memory.ltm_manager import retrieve_user_memory
from agent.memory_extractor import extract_and_save_memory

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/chat")
@app.post("/api/app/ai/chat")
async def chat_endpoint(request: Request, body: dict):
    print("\n" + "=" * 50)
    print("📡 [FastAPI] 接收到流式请求！")

    auth_token = request.headers.get("Authorization", "")
    user_input = body.get("user_input") or body.get("content") or ""
    patient_id = body.get("patientId") or "test_user_001"

    session_id = body.get("sessionId")
    if not session_id or session_id == "null":
        session_id = f"session_{uuid.uuid4().hex[:6]}"

    config = {"configurable": {"thread_id": str(session_id)}}

    # 1. 拉取长期记忆
    user_memory_str = retrieve_user_memory(patient_id)

    # 2. 构建初始输入
    input_data = {
        "messages": [HumanMessage(content=user_input)],
        "auth_token": auth_token,
        "patient_id": patient_id,
        "user_memory": user_memory_str
    }

    # 状态恢复：从前端传来的历史消息中找回科室记忆
    history_msgs = body.get("messages", [])
    target_dept = None
    for msg in reversed(history_msgs):
        content = msg.get("content", "")
        if "<target_dept>" in content:
            target_dept = content.split("<target_dept>")[1].split("</target_dept>")[0]
            break
    if target_dept:
        input_data["target_dept"] = target_dept

    # 🌟 3. 定义流式事件生成器
    async def event_generator():
        final_reply = ""

        async for event in hospital_app.astream_events(input_data, config=config, version="v2"):
            node_name = event.get("metadata", {}).get("langgraph_node", "")

            # 把管家静音
            if node_name == "Supervisor":
                continue

            if event["event"] == "on_chat_model_stream":
                chunk = event["data"]["chunk"].content
                if isinstance(chunk, str) and chunk:
                    # 过滤掉内部标签，不让它闪烁在屏幕上
                    if "<target_dept>" in chunk or "</target_dept>" in chunk:
                        continue
                    if "[UI:ConfirmOrder]" in chunk:
                        continue

                    final_reply += chunk
                    yield f"data: {json.dumps({'type': 'text', 'content': chunk}, ensure_ascii=False)}\n\n"

            # 动态工具动画
            elif event["event"] == "on_tool_start":
                tool_name = event["name"]
                if tool_name == "create_appointment_tool":
                    yield f"data: {json.dumps({'type': 'status', 'content': '正在为您锁定号源并提交订单...'}, ensure_ascii=False)}\n\n"
                else:
                    yield f"data: {json.dumps({'type': 'status', 'content': '正在检索医院系统...'}, ensure_ascii=False)}\n\n"

        # 🌟 4. 核心逻辑：AI 完成思考后，如果发现有下单标记，向前端弹送真实的物理确认拦截按钮！
        if "[UI:ConfirmOrder]" in final_reply:
            yield f"data: {json.dumps({'type': 'interrupt', 'content': '⚠ 系统已为您锁定具体号源，请点击下方按钮确认下单。'}, ensure_ascii=False)}\n\n"

        # 5. 后台提取长期记忆
        if final_reply:
            asyncio.create_task(
                asyncio.to_thread(extract_and_save_memory, patient_id, user_input, final_reply)
            )

        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")