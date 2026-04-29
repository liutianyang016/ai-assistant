# -*- coding: utf-8 -*-
import os
from typing import AsyncGenerator, Dict, Any, List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware
from langchain_core.messages import HumanMessage

from core.tools import fetch_url, bash, tavily_search, rag_search
from core.mcp_manager import get_all_mcp_tools

load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

GLM_API_BASE = os.getenv("GLM_API_BASE")
GLM_API_KEY = os.getenv("GLM_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")  # 默认模型
VISION_MODEL_NAME = os.getenv("VISION_MODEL_NAME")  # 视觉模型


def _has_image_content(messages: List[dict]) -> bool:
    """检查消息列表中是否包含图片数据"""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "image_url" or item.get("type") == "image":
                    return True
    return False


async def create_chat_agent(system_prompt: str, max_token: int, temperature: float, model_name: str = None):
    """创建 Agent，允许指定模型名称，否则使用环境变量"""
    tools = [fetch_url, bash, tavily_search, rag_search]

    try:
        mcp_tools = await get_all_mcp_tools()
        for t in mcp_tools:
            if t.name not in [tool.name for tool in tools]:
                tools.append(t)
    except ImportError:
        pass

    llm = ChatOpenAI(
        model=model_name or MODEL_NAME,
        openai_api_base=GLM_API_BASE,
        openai_api_key=GLM_API_KEY,
        temperature=temperature,
        max_tokens=max_token
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
        middleware=[ToolRetryMiddleware(max_retries=2)],
    )
    return agent


async def agent_chat_stream(messages: list, system_prompt: str, max_token: int, temperature: float) -> AsyncGenerator[Dict[str, Any], None]:
    """
    流式回复函数，自动根据消息内容切换模型
    """
    # 如果消息中包含图片，强制使用视觉模型
    selected_model = None
    if _has_image_content(messages):
        selected_model = VISION_MODEL_NAME
        print(f"[Agent] 检测到图片输入，自动切换模型为: {selected_model}")

    agent = await create_chat_agent(system_prompt, max_token, temperature, model_name=selected_model)

    try:
        async for event in agent.astream_events(
            {"messages": messages},
            stream=True
        ):
            kind = event["event"]

            if kind == "on_tool_start":
                yield {
                    "type": "tool_call",
                    "id": event["run_id"],
                    "name": event["name"],
                    "args": event["data"].get("input", {}),
                    "is_parallel": False,
                }
            elif kind == "on_tool_end":
                yield {
                    "type": "tools_result",
                    "id": event["run_id"],
                    "name": event["name"],
                    "content": event["data"].get("output", ""),
                }
            elif kind == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                content = chunk.content
                if content:
                    yield {"type": "token", "content": content}
    except Exception as e:
        print(f"[Agent] 流式处理异常: {type(e).__name__}: {e}")
        print(f"[Agent] 当前消息体: {messages}")
        raise