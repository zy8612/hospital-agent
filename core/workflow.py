from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from core.state import GraphState

from agent.supervisor import supervisor_node
from agent.triage_agent import triage_node
from agent.registration_agent import registration_node
from agent.service_agent import service_node

def human_node(state: GraphState):
    return {"messages": [{"role": "assistant", "content": "由于您的问题较为复杂或涉及人工服务，已为您切换至人工坐席，请稍候。"}]}

workflow = StateGraph(GraphState)

workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Triage", triage_node)
workflow.add_node("Registration", registration_node)
workflow.add_node("Policy", service_node)
workflow.add_node("Human", human_node)

workflow.add_edge(START, "Supervisor")
workflow.add_conditional_edges(
    "Supervisor",
    lambda state: state["next"],
    {"Triage": "Triage", "Registration": "Registration", "Policy": "Policy", "Human": "Human"}
)

workflow.add_edge("Triage", END)
workflow.add_edge("Registration", END)
workflow.add_edge("Policy", END)
workflow.add_edge("Human", END)

memory = MemorySaver()

# 🌟 恢复这里的代码：去掉之前的 interrupt_before 拦截！
hospital_app = workflow.compile(checkpointer=memory)