import gradio as gr

from ui.chat_tab import create_chat_tab
from ui.rag_tab import create_rag_tab
from ui.mcp_tab import create_mcp_tab
from ui.skill_tab import create_skill_tab


def create_app():
    with gr.Blocks(title="AI 私人助手", fill_height=True, theme=gr.themes.Soft()) as demo:
        gr.Markdown("### 🤖 AI 私人助手 - 你的智能个人助理")

        with gr.Tab('私人助手'):
            create_chat_tab()
        with gr.Tab('RAG管理'):
            create_rag_tab()
        with gr.Tab('MCP配置'):
            create_mcp_tab()
        with gr.Tab('Skill配置'):
            create_skill_tab()

    return demo


if __name__ == "__main__":
    demo = create_app()
    demo.launch(
        server_name="0.0.0.0",
        server_port=8888
    )