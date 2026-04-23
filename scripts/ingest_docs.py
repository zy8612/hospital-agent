# scripts/ingest_docs.py
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings
from dotenv import load_dotenv

load_dotenv()


def run_ingestion():
    # 🌟 核心修复：动态获取项目根目录的绝对路径
    # 当前脚本所在的目录 (scripts/)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 获取上一级目录，也就是项目根目录 (hospital-agent/)
    project_root = os.path.dirname(script_dir)

    # 动态拼接文件的绝对路径
    file_path = os.path.join(project_root, "data", "hospital_manual.md")
    save_path = os.path.join(project_root, "vector_store")

    print(f"📂 正在读取文件: {file_path}")

    # 1. 加载本地文件
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()

    # 2. 切分文档 (Chunking)
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # 3. 生成向量并存入本地磁盘
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v4",
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
    )

    vector_db = FAISS.from_documents(chunks, embeddings)

    # 4. 保存到绝对路径
    vector_db.save_local(save_path)
    print(f"✅ 本地手册索引已成功建立！保存在: {save_path}")


if __name__ == "__main__":
    run_ingestion()