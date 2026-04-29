import gradio as gr
import requests
import pandas as pd

FASTAPI_URL = "http://localhost:8000"


# 拉取RAG相关的历史数据（复用FastAPI的sqlite/list接口）
def load_rag_data():
    try:
        res = requests.get(f"{FASTAPI_URL}/sqlite/list")
        if res.status_code == 200:
            return pd.DataFrame(res.json())
        else:
            return pd.DataFrame([], columns=["id", "title", "content"])
    except Exception as e:
        return pd.DataFrame([], columns=["id", "title", "content"])


# 向量检索（调用Milvus接口）
def rag_search(vector):
    try:
        # 模拟128维向量（真实场景可替换为文本向量化逻辑）
        if len(vector.split(",")) != 128:
            return "⚠️ 请输入128维向量（用逗号分隔）", pd.DataFrame([])

        vec_list = [float(x.strip()) for x in vector.split(",")]
        res = requests.post(
            f"{FASTAPI_URL}/milvus/search",
            json={"vector": vec_list},
            params={"topk": 5}
        )
        if res.status_code == 200:
            return "✅ 检索完成", pd.DataFrame(res.json()[0])
        else:
            return f"⚠️ {res.json()['detail']}", pd.DataFrame([])
    except Exception as e:
        return f"⚠️ 检索失败：{str(e)}", pd.DataFrame([])


def create_rag_tab():
    gr.Markdown("""
    ### 📚 RAG 管理
    管理知识库数据，支持向量检索和数据增删。
    """)

    with gr.Row():
        with gr.Column():
            gr.Markdown("#### 知识库数据")
            rag_table = gr.DataFrame(value=load_rag_data(), label="历史数据", interactive=False)
            refresh_btn = gr.Button("刷新数据")

        with gr.Column():
            gr.Markdown("#### 向量检索")
            vector_input = gr.Textbox(label="128维向量（逗号分隔）", placeholder="例如：0.1,0.2,...0.128")
            search_btn = gr.Button("检索", variant="primary")
            search_status = gr.Textbox(label="检索状态", interactive=False)
            search_result = gr.DataFrame(label="检索结果", interactive=False)

    # 绑定事件
    refresh_btn.click(load_rag_data, outputs=[rag_table])
    search_btn.click(rag_search, inputs=[vector_input], outputs=[search_status, search_result])