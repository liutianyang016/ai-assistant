import base64
import gradio as gr
import mimetypes
import traceback
from pathlib import Path
import time

from core.agent import create_chat_agent, agent_chat_stream
from core.my_asr import Asr
from core.my_tts import tts
from core.chat_history_manager import (
    create_session, save_session, delete_session,
    get_session, get_session_list
)

# 尝试导入文本提取库，如果缺失则给提示
try:
    from PyPDF2 import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document as DocxDocument
except ImportError:
    DocxDocument = None

# 多轮对话历史（全局）
lc_message = []
# 当前会话 ID
current_session_id = None

async def agent_ui_flush(history, system_prompt, max_token, temperature):
    """流式输出 + 刷新UI，直接从全局 lc_message 获取对话历史传给 Agent"""
    global lc_message
    async for event in agent_chat_stream(lc_message, system_prompt, max_token, temperature):
        if event.get("type") == "tool_call":
            history.append({
                "role": "assistant",
                "content": "",
                "metadata": {
                    "title": f"tools: {event.get('name')}",
                    "status": "pending",
                    "id": event.get("id"),
                    "args": event.get("args"),
                },
            })
            yield history
        elif event.get("type") == "tools_result":
            for msg in reversed(history):
                if msg.get("metadata") and msg["metadata"].get("id") == event.get("id"):
                    msg["content"] += f"{event.get('name')} {msg['metadata'].get('args')}\n\n--- 返回结果 ---\n{event.get('content')}"
                    msg["metadata"]["status"] = "done"
                    yield history
                    break
        elif event.get("type") == "token":
            if not history or history[-1].get("role") != "assistant" or history[-1].get("metadata"):
                history.append({"role": "assistant", "content": ""})
            history[-1]["content"] += event.get("content", "")
            yield history

async def chat(message, history, system_prompt, max_token, temperature):
    max_token = int(max_token)
    temperature = float(temperature)
    global lc_message, current_session_id

    yield history, {"text": "", "files": []}

    user_text = message.get("text")
    files = message.get("files", []) or []

    if not user_text and not files:
        yield history, {"text": "", "files": []}
        return

    # ---- 构建 LangChain 多模态消息 ----
    lc_content = []
    if files:
        for file in files:
            ext = Path(file).suffix.lower()

            # 图片
            if ext in ('.png', '.jpg', '.jpeg', '.gif', '.bmp'):
                mime_type = mimetypes.guess_type(file)[0] or "image/png"
                with open(file, "rb") as img_file:
                    img_base = base64.b64encode(img_file.read()).decode("utf-8")
                    lc_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{img_base}"}
                    })

            # 音频
            elif ext == '.wav':
                text = Asr(file)
                lc_content.append({"type": "text", "text": f"[语音识别] {text}"})

            # PDF
            elif ext == '.pdf':
                if PdfReader is None:
                    lc_content.append({"type": "text", "text": "[PDF 提取失败：请安装 PyPDF2 库]"})
                else:
                    try:
                        reader = PdfReader(file)
                        pdf_text = "\n".join([page.extract_text() or "" for page in reader.pages])
                        lc_content.append({"type": "text", "text": f"[PDF 文件内容]\n{pdf_text[:8000]}"})
                    except Exception as e:
                        lc_content.append({"type": "text", "text": f"[PDF 读取错误: {e}]"})

            # Word
            elif ext == '.docx':
                if DocxDocument is None:
                    lc_content.append({"type": "text", "text": "[Word 提取失败：请安装 python-docx 库]"})
                else:
                    try:
                        doc = DocxDocument(file)
                        doc_text = "\n".join([para.text for para in doc.paragraphs])
                        lc_content.append({"type": "text", "text": f"[Word 文件内容]\n{doc_text[:8000]}"})
                    except Exception as e:
                        lc_content.append({"type": "text", "text": f"[Word 读取错误: {e}]"})

            # 纯文本 / Markdown 等
            elif ext in ('.txt', '.md', '.log', '.csv'):
                try:
                    with open(file, 'r', encoding='utf-8') as f:
                        txt = f.read()
                    lc_content.append({"type": "text", "text": f"[文件内容]\n{txt[:8000]}"})
                except Exception as e:
                    lc_content.append({"type": "text", "text": f"[文本文件读取错误: {e}]"})

            # 其他未支持的类型
            else:
                lc_content.append({"type": "text", "text": f"[暂不支持处理 {ext} 类型的文件]"})

    if not user_text:
        user_text = "请分析上传的文件"
    lc_content.append({"type": "text", "text": user_text})
    lc_message.append({"role": "user", "content": lc_content})

    # 更新 UI 聊天记录
    display_content = user_text
    if files:
        display_files = ", ".join([Path(f).name for f in files])
        display_content = f"[📎 {display_files}] {user_text}"
    history.append({"role": "user", "content": display_content})
    yield history, {"text": "", "files": []}

    try:
        async for updated_history in agent_ui_flush(history, system_prompt, max_token, temperature):
            yield updated_history, {"text": "", "files": []}
    except Exception as e:
        error_msg = f"❌ 处理请求时出错：{str(e)}"
        print(f"[Chat] 异常: {traceback.format_exc()}")
        history.append({"role": "assistant", "content": error_msg})
        yield history, {"text": "", "files": []}

    # ---- 自动保存当前会话 ----
    if current_session_id:
        first_user_msg = ""
        for msg in history:
            if msg.get("role") == "user":
                first_user_msg = msg.get("content", "")
                if isinstance(first_user_msg, list):
                    first_user_msg = " ".join(str(c) for c in first_user_msg)
                break
        if first_user_msg.startswith("[📎"):
            first_user_msg = first_user_msg.split("] ", 1)[-1] if "] " in first_user_msg else first_user_msg
        title = first_user_msg[:30] if first_user_msg else "新对话"
        save_session(current_session_id, title, history, lc_message)

def new_chat():
    """点击新建对话按钮"""
    global lc_message, current_session_id
    current_session_id = create_session()
    lc_message = []
    return [], {"text": "", "files": []}, gr.update(choices=get_session_list())

def load_session(session_choice):
    """加载选中的历史会话（session_choice 可能是 dict 或 str）"""
    global lc_message, current_session_id
    if isinstance(session_choice, dict):
        session_id = session_choice.get("value")
    else:
        session_id = session_choice
    if not session_id:
        return gr.update(), gr.update()
    data = get_session(session_id)
    if not data:
        return gr.update(), gr.update()
    current_session_id = session_id
    lc_message = data["lc_message"]
    return data["history"], gr.update(choices=get_session_list())

def delete_current_session(session_choice):
    """删除选中的会话并新建一个"""
    global lc_message, current_session_id
    if isinstance(session_choice, dict):
        session_id = session_choice.get("value")
    else:
        session_id = session_choice
    if session_id:
        delete_session(session_id)
    current_session_id = create_session()
    lc_message = []
    return [], {"text": "", "files": []}, gr.update(choices=get_session_list())

def create_chat_tab():
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 历史会话")
            session_dropdown = gr.Dropdown(
                choices=get_session_list(),
                value=None,
                label="选择会话",
                interactive=True
            )
            with gr.Row():
                load_btn = gr.Button("📂 加载")
                delete_btn = gr.Button("🗑️ 删除")
            new_btn = gr.Button("🆕 新建对话", variant="primary")

        with gr.Column(scale=5):
            chatbot = gr.Chatbot(
                label='智能Agent',
                avatar_images=("./assert/user.png", "./assert/bot.png"),
                min_height=600
            )
            chat_input = gr.MultimodalTextbox(
                file_types=["image", "video", "audio", ".pdf", ".docx", ".txt", ".md"],
                file_count="multiple",
                placeholder="请输入消息或上传文件...",
                show_label=False,
                sources=["microphone", "upload"]
            )

        with gr.Column(scale=2):
            system_prompt = gr.TextArea(
                label="系统提示词",
                lines=6,
                value="""你是一个有用的助手，可以调用相应工具帮用户解决问题。自己做决定，用户只需要最后的结果。一定要减少用户参与的频率。
# 工作过程:
1、理解用户的问题
2、自主判断是否需要调用工具，不需要则直接回答
3、在调用工具的过程中，好好研读任务对应的skill，根据skill严格执行
4、获取工具的返回结果与用户的问题进行对比，如果结果与问题一致，则直接返回结果，否则回到步骤2"""
            )
            max_token = gr.Number(label="max_token", value=8192, interactive=True)
            temperature = gr.Number(label="temperature", value=0.5, interactive=True)

    # 事件绑定
    chat_input.submit(
        fn=chat,
        inputs=[chat_input, chatbot, system_prompt, max_token, temperature],
        outputs=[chatbot, chat_input]
    )

    new_btn.click(
        fn=new_chat,
        outputs=[chatbot, chat_input, session_dropdown]
    )

    load_btn.click(
        fn=load_session,
        inputs=[session_dropdown],
        outputs=[chatbot, session_dropdown]
    )

    delete_btn.click(
        fn=delete_current_session,
        inputs=[session_dropdown],
        outputs=[chatbot, chat_input, session_dropdown]
    )

    # 启动时自动创建新会话
    new_chat()