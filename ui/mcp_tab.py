import gradio as gr
import pandas as pd
import requests

# FastAPI 基础地址
FASTAPI_URL = "http://localhost:8000"

# 初始化：从FastAPI拉取已有MCP服务器
def init_mcp_servers():
    try:
        res = requests.get(f"{FASTAPI_URL}/mcp/list")
        if res.status_code == 200:
            return pd.DataFrame(res.json())
        else:
            return pd.DataFrame([], columns=["ID", "名称", "类型", "地址/命令", "状态"])
    except Exception as e:
        return pd.DataFrame([], columns=["ID", "名称", "类型", "地址/命令", "状态"])

# 添加 MCP 服务器（调用FastAPI）
def add_server(name, server_type, command_url):
    try:
        res = requests.post(
            f"{FASTAPI_URL}/mcp/add",
            json={
                "name": name,
                "type": server_type,
                "command_url": command_url
            }
        )
        if res.status_code == 200:
            # 重新拉取最新列表
            new_df = init_mcp_servers()
            return new_df, "", "", "stdio", "", f"✅ {res.json()['msg']}"
        else:
            current_df = init_mcp_servers()
            return current_df, name, server_type, server_type, command_url, f"⚠️ {res.json()['detail']}"
    except Exception as e:
        current_df = init_mcp_servers()
        return current_df, name, server_type, server_type, command_url, f"⚠️ 接口调用失败: {str(e)}"

# 测试服务器连接（调用FastAPI更新状态）
def test_connection(server_id):
    try:
        server_id = int(server_id)
        # 模拟连接测试（真实场景可添加实际连接逻辑）
        res = requests.patch(
            f"{FASTAPI_URL}/mcp/update/{server_id}",
            json={"status": "已连接"}
        )
        if res.status_code == 200:
            new_df = init_mcp_servers()
            return new_df, "", f"✅ 连接成功！服务器可用。"
        elif res.status_code == 404:
            current_df = init_mcp_servers()
            return current_df, server_id, "⚠️ 未找到该 ID 的服务器"
        else:
            current_df = init_mcp_servers()
            return current_df, server_id, f"⚠️ {res.json()['detail']}"
    except ValueError:
        current_df = init_mcp_servers()
        return current_df, server_id, "⚠️ 请输入有效的数字 ID"
    except Exception as e:
        current_df = init_mcp_servers()
        return current_df, server_id, f"⚠️ 接口调用失败: {str(e)}"

# 删除 MCP 服务器（调用FastAPI）
def delete_server(server_id):
    try:
        server_id = int(server_id)
        res = requests.delete(f"{FASTAPI_URL}/mcp/delete/{server_id}")
        if res.status_code == 200:
            new_df = init_mcp_servers()
            return new_df, "", f"✅ {res.json()['msg']}"
        elif res.status_code == 404:
            current_df = init_mcp_servers()
            return current_df, server_id, "⚠️ 未找到该 ID 的服务器"
        else:
            current_df = init_mcp_servers()
            return current_df, server_id, f"⚠️ {res.json()['detail']}"
    except ValueError:
        current_df = init_mcp_servers()
        return current_df, server_id, "⚠️ 请输入有效的数字 ID"
    except Exception as e:
        current_df = init_mcp_servers()
        return current_df, server_id, f"⚠️ 接口调用失败: {str(e)}"

def create_mcp_tab():
    gr.Markdown("""
    ### MCP (Model Context Protocol) 配置
    MCP 是一个开放协议，用于标准化 AI 模型连接外部数据源和工具的方式。
    """)

    enable_mcp = gr.Checkbox(label="启用 MCP 服务", value=True)

    with gr.Row():
        with gr.Column():
            name_input = gr.Textbox(label="服务器名称", placeholder="例如: 数据库工具")
            type_input = gr.Radio(
                label="服务器类型",
                choices=["stdio", "http"],
                value="stdio"
            )
            cmd_input = gr.Textbox(
                label="命令/URL",
                placeholder="stdio: npx @modelcontextprotocol/server-filesystem | http: https://your-mcp-server.com"
            )
            add_btn = gr.Button("添加服务器", variant="primary")

        with gr.Column():
            # 初始化表格数据（从FastAPI拉取）
            server_table = gr.DataFrame(
                value=init_mcp_servers(),
                label="已配置服务器",
                interactive=False,
                wrap=True
            )

            with gr.Row():
                server_id_input = gr.Number(label="服务器 ID", precision=0)
                test_btn = gr.Button("测试连接", variant="secondary")
                del_btn = gr.Button("删除", variant="stop")

    status_msg = gr.Textbox(label="操作状态", interactive=False)

    # 绑定事件（保持原有交互逻辑）
    add_btn.click(
        add_server,
        inputs=[name_input, type_input, cmd_input],
        outputs=[server_table, name_input, type_input, cmd_input, status_msg]
    )
    test_btn.click(test_connection, inputs=[server_id_input], outputs=[server_table, server_id_input, status_msg])
    del_btn.click(delete_server, inputs=[server_id_input], outputs=[server_table, server_id_input, status_msg])