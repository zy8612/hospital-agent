# tools/local_rag_tool.py
import os
from langchain_core.tools import tool
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings

_db = None


def get_db():
    global _db
    if _db is None:
        embeddings = DashScopeEmbeddings(
            model="text-embedding-v4",
            dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
        )

        # 🌟 动态获取绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        db_path = os.path.join(project_root, "vector_store")

        # 加载本地保存的索引文件
        _db = FAISS.load_local(
            db_path,
            embeddings,
            allow_dangerous_deserialization=True
        )
    return _db


@tool
def query_local_hospital_manual(query: str) -> str:
    """当用户咨询医院的地址、交通、医保政策、门诊时间等规定时，调用此工具查询本地手册。"""
    db = get_db()
    docs = db.similarity_search(query, k=3)
    context = "\n".join([d.page_content for d in docs])
    return f"【本地手册内容】:\n{context}"