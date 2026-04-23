import asyncio
import os
from dotenv import load_dotenv
from mcp.client.sse import sse_client
from mcp.client.session import ClientSession
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI

# 加载 .env 里的 DASHSCOPE_API_KEY
load_dotenv()


async def main():
    # 1. 填入你浏览器里成功访问的那个 URL
    mcp_url = "http://localhost:9898/api/mcp/sse"
    print(f"🔄 正在连接 Java MCP Server: {mcp_url} ...")

    try:
        # 2. 建立 SSE 长连接
        async with sse_client(mcp_url) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                print("✅ MCP 底层握手成功！")

                # 3. 🌟 见证奇迹：自动发现工具！
                mcp_tools = await load_mcp_tools(session)
                print(f"🎉 成功发现 {len(mcp_tools)} 个工具！")
                for tool in mcp_tools:
                    print(f"   🔧 工具名称: {tool.name}")
                    print(f"   📄 工具描述: {tool.description}")

                # 4. 初始化大模型 (这里用通义千问做演示，确保你配了 DASHSCOPE_API_KEY)
                print("\n🧠 正在初始化大模型，准备绑定工具...")
                llm = ChatOpenAI(
                    model="qwen-max",
                    api_key=os.getenv("DASHSCOPE_API_KEY"),
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
                )

                # 将 Java 传过来的工具绑定给大模型
                llm_with_tools = llm.bind_tools(mcp_tools)

                # 5. 模拟用户提问，触发工具调用
                query = "你好，请帮我查一下滨海医院（医院ID是2034807497677307906）有哪些子科室？"
                print(f"\n👤 提问: {query}")

                # 调用模型
                print("⏳ 大模型正在思考并尝试调用 Java 接口...")
                response = await llm_with_tools.ainvoke(query)

                # 打印结果
                if response.tool_calls:
                    print("\n🤖 AI 决定调用工具 (MCP 路由成功):")
                    for tool_call in response.tool_calls:
                        print(f"   🎯 目标工具: {tool_call['name']}")
                        print(f"   📦 提取参数: {tool_call['args']}")
                else:
                    print("\n🤖 AI 回复:", response.content)

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")


if __name__ == "__main__":
    asyncio.run(main())