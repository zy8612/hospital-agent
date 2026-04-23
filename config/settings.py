import os
from pathlib import Path
from dotenv import load_dotenv

# 获取项目根目录并加载 .env
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    # LLM & Embedding 配置
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    # Zilliz 配置
    ZILLIZ_URI = os.getenv("ZILLIZ_URI", "")
    ZILLIZ_TOKEN = os.getenv("ZILLIZ_TOKEN", "")

    # Java 后端配置
    JAVA_BACKEND_URL = os.getenv("JAVA_BACKEND_URL", "http://localhost:9898")

    APP_ENV = os.getenv("APP_ENV", "dev")


settings = Settings()