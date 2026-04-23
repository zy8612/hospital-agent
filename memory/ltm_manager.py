import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document

# 本地记忆库的存放路径
MEMORY_DIR = "vector_store/user_memory"

def get_embeddings():
    return DashScopeEmbeddings(
        model="text-embedding-v4",
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
    )

def save_user_fact(patient_id: str, fact: str):
    """保存用户记忆到本地 FAISS"""
    if not patient_id or not fact or fact == "无":
        return

    embeddings = get_embeddings()
    # 🌟 关键点：给这条记忆打上患者的专属 ID 标签
    doc = Document(page_content=fact, metadata={"patient_id": str(patient_id)})

    if os.path.exists(MEMORY_DIR):
        db = FAISS.load_local(MEMORY_DIR, embeddings, allow_dangerous_deserialization=True)
        db.add_documents([doc])
    else:
        db = FAISS.from_documents([doc], embeddings)

    db.save_local(MEMORY_DIR)
    print(f"🧠 [长期记忆写入] 已为患者 {patient_id} 保存新记忆: {fact}")

def retrieve_user_memory(patient_id: str) -> str:
    """检索特定患者的历史记忆"""
    if not patient_id or not os.path.exists(MEMORY_DIR):
        return "无历史记忆"

    embeddings = get_embeddings()
    try:
        db = FAISS.load_local(MEMORY_DIR, embeddings, allow_dangerous_deserialization=True)
        # 🌟 关键点：利用 filter 过滤出只属于该患者的记忆
        docs = db.similarity_search(
            "用户的病史、看病偏好、挂号记录、习惯",
            k=5,
            filter={"patient_id": str(patient_id)}
        )
        if not docs:
            return "无历史记忆"
        return "\n".join([f"- {doc.page_content}" for doc in docs])
    except Exception as e:
        print(f"读取记忆异常: {e}")
        return "无历史记忆"