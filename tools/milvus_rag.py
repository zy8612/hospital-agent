import os
import re
from dotenv import load_dotenv

# 必须在导入其他模块前加载环境变量
load_dotenv()

from pymilvus import MilvusClient
from langchain_core.tools import tool
from langchain_community.embeddings import DashScopeEmbeddings

# 获取配置
uri = os.getenv("ZILLIZ_URI", "")
token = os.getenv("ZILLIZ_TOKEN", "")

# 获取阿里 Key（兼容写在 OPENAI_API_KEY 的情况）
dashscope_key = os.getenv("DASHSCOPE_API_KEY", os.getenv("OPENAI_API_KEY", ""))

zilliz_client = MilvusClient(uri=uri, token=token)
embeddings = DashScopeEmbeddings(model="text-embedding-v4", dashscope_api_key=dashscope_key)


def _search_collection(collection_name: str, query: str, output_fields: list[str], limit: int = 3):
    query_vector = embeddings.embed_query(query)
    return zilliz_client.search(
        collection_name=collection_name,
        data=[query_vector],
        limit=limit,
        output_fields=output_fields,
    )


@tool
def search_medical_department(symptoms: str) -> str:
    """当患者描述症状时，调用此工具在医疗规则库中检索最匹配的科室。"""
    try:
        results = _search_collection(
            collection_name="hospital_department_rules",
            query=symptoms,
            output_fields=["dept_name", "rule_name", "symptom"],
            limit=3,
        )

        if not results or not results[0]:
            return "未找到匹配的科室规则，请进一步询问患者细节。"

        context_str = "根据知识库建议：\n"
        for hit in results[0]:
            entity = hit.get("entity", {})
            dept = entity.get("dept_name", "未知")
            rule = entity.get("rule_name", "未知")
            symptom = entity.get("symptom", "")
            context_str += f"- 建议科室:【{dept}】, 依据: {rule}, 关联症状: {symptom}\n"

        return context_str

    except Exception as e:
        return f"检索医疗知识库时发生异常: {str(e)}"


@tool
def search_hospital_service(query: str) -> str:
    """当用户咨询院务导航或FAQ（医保、门诊时间、停车等）时，调用此工具检索医院服务知识库。"""
    try:
        results = _search_collection(
            collection_name="hospital_service_knowledge",
            query=query,
            output_fields=["title", "content", "category"],
            limit=4,
        )

        if not results or not results[0]:
            return "未检索到相关院务信息。"

        lines = ["根据院务知识库检索到以下信息："]
        for i, hit in enumerate(results[0], 1):
            entity = hit.get("entity", {})
            title = entity.get("title", f"结果{i}")
            content = entity.get("content", "")
            category = entity.get("category", "未分类")
            lines.append(f"{i}. [{category}] {title}: {content}")

        return "\n".join(lines)

    except Exception as e:
        return f"检索院务知识库时发生异常: {str(e)}"


LOCAL_MANUAL_SECTIONS = [
    (
        "门诊就诊时间",
        "滨海院区门诊时间：工作日 8:00-12:00，14:30-17:30；周末部分专科开诊，请以当日号源为准。",
    ),
    (
        "挂号与退号规则",
        "线上挂号支持提前7天预约。开诊前一天23:00前可线上退号，逾期需到窗口处理。",
    ),
    (
        "医保与报销",
        "支持省市医保实时结算；异地医保请先完成异地备案，具体报销比例按医保政策执行。",
    ),
    (
        "院区交通与停车",
        "可乘地铁/公交至滨海医院站；院内停车位紧张，建议提前30分钟到院。",
    ),
]


@tool
def search_local_hospital_manual(query: str) -> str:
    """当用户咨询医院规定相关问题时，检索本地手册知识。"""
    terms = [w for w in re.split(r"[，。！？、\s]+", query) if w]

    def score(text: str) -> int:
        s = 0
        for t in terms:
            if t in text:
                s += 1
        return s

    ranked = sorted(LOCAL_MANUAL_SECTIONS, key=lambda x: score(f"{x[0]}{x[1]}"), reverse=True)
    top = [it for it in ranked[:3] if score(f"{it[0]}{it[1]}") > 0]

    if not top:
        return "手册中未找到相关规定。"

    lines = ["根据院务本地手册："]
    for i, (title, content) in enumerate(top, 1):
        lines.append(f"{i}. {title}：{content}")
    return "\n".join(lines)
