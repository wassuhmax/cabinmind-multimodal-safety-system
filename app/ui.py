from pathlib import Path
import json
import os
import uuid

import requests
import streamlit as st

#拿到后端地址
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
#设置网页外观
st.set_page_config(page_title="CabinMind", page_icon="🚘", layout="wide")
st.title("🚘 CabinMind 座舱多模态安全 Agent")
st.caption("图片 + 指令 + 模拟车辆状态 + RAG → 结构化判断与模拟工具调用")
if "cabinmind_session_id" not in st.session_state:
    st.session_state.cabinmind_session_id = uuid.uuid4().hex[:16]

#侧边栏
with st.sidebar:
    st.header("系统状态")

    #核心：探活，健康检查
    try:
        health_response = requests.get(f"{API_URL}/health", timeout=3)
        health_response.raise_for_status()
        health = health_response.json()
        st.success("FastAPI 后端已连接")
        st.write(f"模型模式：`{health['model_mode']}`")
        st.write(f"检索模式：`{health['retriever_mode']}`")
        reviewer_config = health.get("reviewer", {})
        st.write(f"多模态复核子 Agent：{'开启' if reviewer_config.get('multimodal_enabled') else '关闭'}")
        if health["model_mode"] == "mock":
            st.warning("当前是工程演示模式，结果不能作为模型成绩。")
        if health["model_mode"] == "api" and not health["api_configured"]:
            st.error("API 模式尚未配置 API Key。")
    except requests.RequestException:
        st.error("后端未启动")
        st.code("python -m uvicorn app.api:app --host 127.0.0.1 --port 8000")
    #页面布局，输入区
    st.divider()
    st.caption("本项目不控制真实车辆；所有工具调用均为模拟执行。")

left, right = st.columns([1, 1])
with left:#所有控件放左侧
    image = st.file_uploader("上传舱内图片", type=["jpg", "jpeg", "png", "webp"])
    instruction = st.text_area("用户指令", "判断驾驶员状态和当前风险，并给出安全建议")
    speed = st.slider("车速 km/h", 0, 160, 80)
    gear = st.selectbox("挡位", ["D", "P", "R", "N"])
    seatbelt = st.checkbox("已系安全带", True)
    temperature = st.slider("舱内温度 ℃", 16, 40, 26)
    battery = st.slider("电量 %", 0, 100, 70)
    passenger_count = st.slider("乘员数量", 0, 8, 1)

    run = st.button("开始分析", type="primary", use_container_width=True)

with right:#上传图片后，放右边预览
    if image is not None:
        st.image(image, caption=image.name, use_container_width=True)
#点击开始分析之后
if run:
    if image is None:
        st.warning("请先上传图片")
    else:
        state = {#把刚才选出来的输入信息打包成字典
            "speed_kmh": speed,
            "gear": gear,
            "seatbelt_fastened": seatbelt,
            "cabin_temperature_c": temperature,
            "battery_percent": battery,
            "passenger_count": passenger_count,
        }
        files = {"image": (image.name, image.getvalue(), image.type or "image/jpeg")}
        data = {
            "instruction": instruction,
            "vehicle_state_json": json.dumps(state, ensure_ascii=False),
            "session_id": st.session_state.cabinmind_session_id,
        }
        try:#调用fastapi后端接口/v1/analyze
            with st.spinner("正在调用 FastAPI，检索资料并分析图像……"):
                response = requests.post(f"{API_URL}/v1/analyze", files=files, data=data, timeout=600)
            response.raise_for_status()
            result = response.json()
            #先拆decisions，之后三栏卡片展示核心指标
            decision = result["decision"]
            c1, c2, c3 = st.columns(3)
            c1.metric("驾驶状态", decision["driver_state"])
            c2.metric("风险等级", decision["risk_level"])
            c3.metric("耗时", f"{result['latency_ms']:.0f} ms")
            usage = result.get("model_usage") or {}
            if usage:
                st.caption(
                    "Token用量：输入 "
                    f"{usage.get('prompt_tokens', usage.get('input_tokens', '?'))}，输出 "
                    f"{usage.get('completion_tokens', usage.get('output_tokens', '?'))}，总计 "
                    f"{usage.get('total_tokens', '?')}"
                )
            #一步一步展示后端返回的内容
            st.subheader("判断与建议")
            st.write(f"**场景：** {decision['scene']}")
            st.write(f"**用户意图：** {decision['intent']}")
            st.write(decision["reason"])
            st.success(decision["suggested_action"])
            st.subheader("模拟工具调用")
            st.json({"tool_call": decision["tool_call"], "result": result["tool_result"]})
            st.subheader("Agent 执行记录")
            st.json({"metrics": result.get("agent_metrics", {}), "trace": result.get("agent_trace", [])})
            review = result.get("review")
            if review:
                if review.get("passed"):
                    st.success("独立复核通过：证据编号与风险一致性检查已完成")
                else:
                    st.warning("独立复核未通过，系统已降级为人工复核")
                st.json(review)
            pending = (result.get("tool_result") or {}).get("pending_action")
            if pending:
                st.warning(f"待确认模拟动作：{pending['name']}。确认后会再次检查当前车速等状态。")
                if st.button("确认执行模拟动作", key=f"confirm_{result['request_id']}"):
                    try:
                        confirmed = requests.post(
                            f"{API_URL}/v1/confirm",
                            json={"request_id": result["request_id"], "current_vehicle_state": state},
                            timeout=10,
                        )
                        confirmed.raise_for_status()
                        st.success("模拟动作已确认")
                        st.json(confirmed.json())
                    except requests.RequestException as exc:
                        st.error(f"确认失败：{exc}")
            st.subheader("检索依据")
            for source in result["sources"]:
                with st.expander(f"{source['title']} | score={source['score']:.3f}"):
                    st.write(source["text"])
            with st.expander("完整响应（排错用）"):
                st.json(result)
        #异常捕获
        except requests.RequestException as exc:
            detail = ""
            if getattr(exc, "response", None) is not None:
                detail = f"\n服务端响应：{exc.response.text[:800]}"
            st.error(
                f"无法调用后端：{exc}{detail}\n"
                "请先运行 uvicorn，并检查 http://127.0.0.1:8000/health"
            )

