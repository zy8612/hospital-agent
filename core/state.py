from typing import Annotated, TypedDict, Optional
from langgraph.graph.message import add_messages

class GraphState(TypedDict):
    messages: Annotated[list, add_messages]
    next: str

    auth_token: Optional[str]
    patient_name: Optional[str]
    patient_id: Optional[str]

    target_dept: Optional[str]
    target_dept_id: Optional[str]
    doctor_name: Optional[str]
    doctor_id: Optional[str]

    # 🌟 新增：用户专属长期记忆
    user_memory: Optional[str]