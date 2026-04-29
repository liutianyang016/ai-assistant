import gradio as gr
import requests
import pandas as pd

FASTAPI_URL = "http://localhost:8000"

# 模拟Skill配置存储（复用SQLite接口）
def add_skill(name, desc):
    try:
        res = requests.post(
            f"{FASTAPI_URL}/sqlite/add",
            params={"title": f"Skill-{name}", "content": desc}
        )
        if res.status_code == 200:
            return f"✅ 已添加Skill：{name}", "", "", load_skill_data()
        else:
            return f"⚠️ {res.json()['detail']}", name, desc, load_skill_data()
    except Exception as e:
        return f"⚠️ 添加失败：{str(e)}", name, desc, load_skill_data()

# 加载Skill配置
def load_skill_data():
    try:
        res = requests.get(f"{FASTAPI_URL}/sqlite/list")
        if res.status_code == 200:
            # 过滤出Skill相关数据
            df = pd.DataFrame(res.json())
            df = df[df["title"].str.startswith("Skill-")]
            df["技能名称"] = df["title"].str.replace("Skill-", "")
            df.rename(columns={"content": "技能描述"}, inplace=True)
            return df[["id", "技能名称", "技能描述"]]
        else:
            return pd.DataFrame([], columns=["id", "技能名称", "技能描述"])
    except Exception as e:
        return pd.DataFrame([], columns=["id", "技能名称", "技能描述"])

def create_skill_tab():
    gr.Markdown("""
    ### 🛠️ Skill 配置
    配置AI技能，支持技能的新增、编辑和删除。
    """)

    with gr.Row():
        with gr.Column():
            skill_name = gr.Textbox(label="技能名称", placeholder="例如：天气查询")
            skill_desc = gr.Textbox(label="技能描述", placeholder="描述技能的功能和调用方式...")
            add_btn = gr.Button("添加技能", variant="primary")
            status_msg = gr.Textbox(label="操作状态", interactive=False)

        with gr.Column():
            skill_table = gr.DataFrame(
                value=load_skill_data(),
                label="已配置技能",
                interactive=False
            )
            refresh_btn = gr.Button("刷新技能列表")

    # 绑定事件
    add_btn.click(add_skill, inputs=[skill_name, skill_desc], outputs=[status_msg, skill_name, skill_desc, skill_table])
    refresh_btn.click(load_skill_data, outputs=[skill_table])