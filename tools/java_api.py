import json
import requests
from langchain_core.tools import tool
from config.settings import settings

# 🌟 核心：固定医院 ID
HOSPITAL_ID = "2034807497677307906"
HOSPITAL_NAME = "福建医科大学附属第一医院（滨海院区）"


def get_auth_headers(token: str) -> dict:
    clean_token = token.replace("Bearer ", "") if token else ""
    return {"Authorization": f"{clean_token}", "Content-Type": "application/json"}


def _safe_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False)


def _request_get(url: str, params: dict, auth_token: str, timeout: int = 8) -> dict:
    response = requests.get(url, params=params, headers=get_auth_headers(auth_token), timeout=timeout)
    return response.json()


# 👇 =============== 内部辅助函数（彻底对大模型隐藏 19 位 ID） =============== 👇

def _get_dept_id(dept_name: str, auth_token: str) -> str:
    """内部函数：把科室中文名翻译成 19 位 ID"""
    url = f"{settings.JAVA_BACKEND_URL}/api/admin/department/listDeptChildren/{HOSPITAL_ID}"
    try:
        res = _request_get(url, params={}, auth_token=auth_token)
        for d in (res.get("data", []) or []):
            name = d.get("departmentName") or d.get("name") or ""
            if dept_name in name or name in dept_name:
                return str(d.get("id", ""))
    except:
        pass
    return ""


def _get_doctor_id(dept_id: str, doctor_name: str, auth_token: str) -> str:
    """内部函数：把医生中文名翻译成 19 位 ID"""
    url = f"{settings.JAVA_BACKEND_URL}/api/app/doctor/departmentDoctors"
    params = {"page": 1, "limit": 50, "hospitalId": HOSPITAL_ID, "departmentId": dept_id}
    try:
        res = _request_get(url, params=params, auth_token=auth_token)
        data = res.get("data")
        records = data if isinstance(data, list) else (data.get("records", []) if isinstance(data, dict) else [])
        for doc in records:
            if doctor_name in doc.get("doctorName", ""):
                return str(doc.get("doctorId", ""))
    except:
        pass
    return ""


def _get_patient_info(auth_token: str) -> tuple[str, str]:
    """内部函数：获取默认患者 ID 和 姓名"""
    url = f"{settings.JAVA_BACKEND_URL}/api/app/patient/detailInfo"
    try:
        res = _request_get(url, params={}, auth_token=auth_token)
        for p in (res.get("data", []) or []):
            if p.get("isDefault") is True:
                return str(p.get("id", "")), str(p.get("patientName", ""))
    except:
        pass
    return "", ""


# 👇 =============== 暴露给大模型的纯语义工具 =============== 👇

@tool
def get_department_tool(keyword: str, auth_token: str) -> str:
    """根据用户描述查询科室列表，返回候选科室（含 departmentId/departmentName）。"""
    url = f"{settings.JAVA_BACKEND_URL}/api/admin/department/listDeptChildren/{HOSPITAL_ID}"
    try:
        res = _request_get(url, params={}, auth_token=auth_token)
        if res.get("code") != 200:
            return _safe_json({"ok": False, "message": f"查询科室失败: {res.get('message', '未知错误')}"})

        records = res.get("data", []) or []
        departments = []
        for d in records:
            dept_name = d.get("departmentName") or d.get("name") or ""
            if not keyword or keyword in dept_name:
                departments.append({"departmentId": str(d.get("id", "")), "departmentName": dept_name})

        if not departments:
            return _safe_json({"ok": False, "message": f"医院没有名称包含 '{keyword}' 的科室，请换个简称。"})
        return _safe_json({"ok": True, "departments": departments})
    except Exception as e:
        return _safe_json({"ok": False, "message": f"查询科室异常: {str(e)}"})


@tool
def get_doctor_schedule_tool(dept_name: str, auth_token: str) -> str:
    """查询排班。只需传科室中文名 dept_name (如 '心血管内科')，严禁传数字ID！"""
    dept_id = _get_dept_id(dept_name, auth_token)
    if not dept_id: return _safe_json({"ok": False, "message": f"医院中未找到 '{dept_name}' 科室。"})

    url = f"{settings.JAVA_BACKEND_URL}/api/app/doctor/departmentDoctors"
    params = {"page": 1, "limit": 20, "hospitalId": HOSPITAL_ID, "departmentId": dept_id}
    try:
        res = _request_get(url, params=params, auth_token=auth_token)
        data = res.get("data")
        records = data if isinstance(data, list) else (data.get("records", []) if isinstance(data, dict) else [])

        doctors = []
        for doc in records:
            dates = [s.get("slotDate") for s in (doc.get("doctorScheduleList", []) or []) if
                     s.get("hasSlot") in (1, True, "1", "true") or s.get("hasSlot") is None]
            if dates: doctors.append({"doctorName": doc.get("doctorName", ""), "availableDates": dates})

        if not doctors: return _safe_json({"ok": True, "message": f"【{dept_name}】目前没有医生排班", "doctors": []})

        return _safe_json({"ok": True, "departmentId": dept_id, "departmentName": dept_name, "doctors": doctors})
    except Exception as e:
        return _safe_json({"ok": False, "message": f"排班查询异常: {str(e)}"})


@tool
def get_specific_slots_tool(dept_name: str, doctor_name: str, slot_date: str, time_period: int, auth_token: str) -> str:
    """获取具体号源。只需传中文 dept_name, 中文 doctor_name, 和日期 slot_date(YYYY-MM-DD)。严禁传数字ID！"""
    dept_id = _get_dept_id(dept_name, auth_token)
    doctor_id = _get_doctor_id(dept_id, doctor_name, auth_token)

    if not dept_id: return _safe_json({"ok": False, "message": f"未找到科室 '{dept_name}'"})
    if not doctor_id: return _safe_json({"ok": False, "message": f"在 {dept_name} 未找到医生 '{doctor_name}'"})

    url = f"{settings.JAVA_BACKEND_URL}/api/app/doctorSlot/listDoctorSlots"
    params = {"doctorId": doctor_id, "slotDate": slot_date, "timePeriod": time_period}
    try:
        res = _request_get(url, params=params, auth_token=auth_token)
        slots = (res.get("data") or {}).get("doctorSlots", [])
        if not slots: return _safe_json({"ok": True, "message": "该时段已无号源", "slots": []})

        normalized = [{"slotId": str(s.get("id", "")), "timeSlices": s.get("timeSlices", "")} for s in slots]

        return _safe_json({"ok": True, "doctorId": doctor_id, "doctorName": doctor_name, "slots": normalized})
    except Exception as e:
        return _safe_json({"ok": False, "message": f"号源查询异常: {str(e)}"})


@tool
def create_appointment_tool(dept_name: str, doctor_name: str, slot_id: str, auth_token: str) -> str:
    """提交挂号下单。只需传科室中文名、医生中文名和号源slot_id。绝对不要传医生ID！"""

    # 🌟 拦截 1：防止大模型把 "2026-04-20T08:00" 当作 ID 传进来，导致 Java 抛错
    if not str(slot_id).isdigit():
        return _safe_json({
            "ok": False,
            "message": f"严重错误：你传入的 slot_id '{slot_id}' 格式不对！它必须是一串长数字。请仔细查看 get_specific_slots_tool 返回的 JSON 数据，提取出准确的 `slotId` 字段！"
        })

    dept_id = _get_dept_id(dept_name, auth_token)
    doctor_id = _get_doctor_id(dept_id, doctor_name, auth_token)
    patient_id, patient_name = _get_patient_info(auth_token)

    if not dept_id: return _safe_json({"ok": False, "message": "下单失败：底层科室映射错误"})
    if not doctor_id: return _safe_json({"ok": False, "message": "下单失败：底层医生映射错误"})
    if not patient_id: return _safe_json({"ok": False, "message": "下单失败：未找到您的就诊人信息，请先去添加。"})

    url = f"{settings.JAVA_BACKEND_URL}/api/app/appointment/createAppointment"
    payload = {
        "hospitalId": HOSPITAL_ID, "hospitalName": HOSPITAL_NAME,
        "departmentId": dept_id, "departmentName": dept_name,
        "doctorName": doctor_name, "patientName": patient_name,
        "posterId": patient_id, "recipientId": doctor_id,
        "slotId": slot_id, "type": 0, "sender": 0, "relatedId": None,
    }
    try:
        response = requests.post(url, json=payload, headers=get_auth_headers(auth_token), timeout=8)
        res_data = response.json()
        if res_data.get("code") == 200:
            return _safe_json({"ok": True, "message": "🎉 预约下单成功！",
                               "appointment": {"patient": patient_name, "doctor": doctor_name}})
        return _safe_json({"ok": False, "message": f"预约失败: {res_data.get('message')}"})
    except Exception as e:
        return _safe_json({"ok": False, "message": f"提交异常: {str(e)}"})


@tool
def get_default_patient_info_tool(auth_token: str) -> str:
    """获取当前账户默认就诊人的信息（仅姓名）。在向用户发起最终预约确认前调用。"""

    # 🌟 拦截 2：如果大模型瞎编了一个极短的字符串冒充 JWT token，直接骂回去保护 Java 后端
    if not auth_token or len(auth_token) < 20:
        return _safe_json({"ok": False,
                           "message": "未接收到合法的 auth_token，调用工具时请务必从系统提示词里原封不动复制 Token 传入！"})

    patient_id, patient_name = _get_patient_info(auth_token)

    if not patient_id:
        return _safe_json({"ok": False, "message": "未找到默认就诊人，请提示用户先去个人中心添加就诊人。"})

    return _safe_json({"ok": True, "patientName": patient_name})