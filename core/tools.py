import os
os.environ["TAVILY_API_KEY"] = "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"
import subprocess

import httpx
from bs4 import BeautifulSoup
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

from core.mcp_manager import get_all_mcp_tools

# 加载 .env 文件中的环境变量
load_dotenv()

from typing import Optional
from langchain_core.tools import tool
from RAG.document.milvus_db import MilvusVectorSave  # 注意路径，根据实际位置调整

# 全局单例，延迟初始化
_milvus_instance: Optional[MilvusVectorSave] = None
S
def get_milvus() -> MilvusVectorSave:
    global _milvus_instance
    if _milvus_instance is None:
        _milvus_instance = MilvusVectorSave()
    return _milvus_instance

@tool
def rag_search(query: str, top_k: int = 5, score_threshold: float = 0.3) -> str:
    """
    从本地知识库（Milvus 向量数据库）中检索与用户问题相关的文档片段。
    参数：
    - query: 要检索的问题或文本
    - top_k: 返回的最大文档片段数量，默认 5
    - score_threshold: 相关性分数阈值，低于此分数的片段将被过滤，默认 0.3
    返回：多个相关片段的拼接文本，片段之间用换行分隔。
    """
    mv = get_milvus()
    try:
        # 生成查询向量（稠密 + 稀疏）
        query_embeddings = mv.doc_to_embed([query])
        # 混合检索
        hybird_results = mv.hybird_search(
            query_embeddings['dense'][0],
            query_embeddings['sparse'][[0]],
            sparse_weight=0.3,
            dense_weight=0.7,
            limit=top_k * 2  # 多召回一些供重排序
        )
        if not hybird_results:
            return "未找到相关文档。"

        # 重排序 + 过滤
        ranked_docs = mv.reRank_model(
            query=query,
            docs=hybird_results,
            top_k=top_k,
            score_thres=score_threshold
        )
        if not ranked_docs:
            return "未找到足够相关的内容。"

        return "\n\n---\n\n".join(ranked_docs)
    except Exception as e:
        return f"知识库检索出错: {str(e)}"


@tool
def fetch_url(url: str) -> str:
    """抓取指定 URL 网页内容并返回纯文本。用于获取在线文档、文章、博客等网页内容。

    Args:
        url: 要抓取的网页 URL 地址
    """
    try:
        resp = httpx.get(

            url,
            timeout=30,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            },
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # 移除无关标签
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        # 清理多余空行
        lines = [line for line in text.splitlines() if line.strip()]
        text = "\n".join(lines)
        return text[:8000]
    except Exception as e:
        return f"抓取失败: {str(e)}"


# ========== bash shell 执行工具 ==========

import locale
import subprocess
def _decode_output(data: bytes) -> str:
    if not data:
        return ""
    for enc in ("utf-8", locale.getpreferredencoding(False), "gbk", "cp936"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8", errors="replace")
@tool
def bash(command: str) -> str:
    """执行 winodws powershell 命令并返回输出。输入必须兼容powershell语法,可运行任意命令。

    Args:
        command: 要执行的 shell 命令
    """
    try:
        ps_command = (
            "[Console]::InputEncoding = [Text.UTF8Encoding]::UTF8; "
            "[Console]::OutputEncoding = [Text.UTF8Encoding]::UTF8; "
            "$OutputEncoding = [Text.UTF8Encoding]::UTF8; "
            f"{command}"
        )
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy", "Bypass",
                "-Command",
                ps_command,
            ],
            capture_output=True,
            text=False,
            timeout=120,
        )
        stdout = _decode_output(result.stdout)
        stderr = _decode_output(result.stderr)
        output = stdout
        if result.returncode != 0 and stderr:
            output += f"\n[stderr]\n{stderr}"
        if not output.strip():
            output = f"(命令已执行，退出码: {result.returncode})"
        return output[:8000]
    except subprocess.TimeoutExpired:
        return "执行超时（120秒限制）"
    except Exception as e:
        return f"执行错误: {e}"

tavily_search = TavilySearch(max_results=5,api_key=os.getenv("tavily_api_key"))

all_tools = [fetch_url,tavily_search,bash]

async def get_all_tools() -> list:
    tools = list(all_tools)
    mcp_tools =  await get_all_mcp_tools()
    tools.extend(mcp_tools)
    return tools

if __name__ == "__main__":
    # print(fetch_url.run("https://docs.langchain.com/oss/python/langchain/streaming"))
    print(tavily_search.run("gradio的官网网址是什么"))
