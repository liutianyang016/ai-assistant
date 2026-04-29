import json
import os
import time
from typing import List, Dict, Optional

HISTORY_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "chat_sessions.json")

def ensure_dir():
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)

def load_sessions() -> Dict[str, dict]:
    ensure_dir()
    if not os.path.exists(HISTORY_FILE):
        return {}
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            content = f.read()
            if not content.strip():
                return {}
            return json.loads(content)
    except (json.JSONDecodeError, FileNotFoundError):
        # 文件损坏或为空，重置为初始状态
        print(f"[警告] 会话文件损坏，已重置 {HISTORY_FILE}")
        save_sessions({})
        return {}

def save_sessions(sessions: dict):
    ensure_dir()
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=2)

def create_session(title: str = "") -> str:
    sessions = load_sessions()
    session_id = f"session_{int(time.time() * 1000)}"
    # 确保 title 是字符串
    if not isinstance(title, str):
        title = str(title) if title else "新对话"
    sessions[session_id] = {
        "title": title[:50] if title else "新对话",
        "history": [],
        "lc_message": [],
        "timestamp": time.time()
    }
    save_sessions(sessions)
    return session_id

def save_session(session_id: str, title: str, history: list, lc_message: list):
    sessions = load_sessions()
    # 强制将 title 转换为字符串，防止意外保存了复杂对象
    if isinstance(title, list):
        if title:
            title = " ".join(str(t) for t in title[:2])
        else:
            title = "未命名对话"
    elif not isinstance(title, str):
        title = str(title) if title else "未命名对话"
    sessions[session_id] = {
        "title": title[:50] if title else "未命名对话",
        "history": history,
        "lc_message": lc_message,
        "timestamp": time.time()
    }
    save_sessions(sessions)

def delete_session(session_id: str):
    sessions = load_sessions()
    if session_id in sessions:
        del sessions[session_id]
        save_sessions(sessions)

def get_session(session_id: str) -> Optional[dict]:
    sessions = load_sessions()
    data = sessions.get(session_id)
    if data:
        if not isinstance(data.get("title"), str):
            data["title"] = str(data.get("title", "未命名"))
    return data

def get_session_list() -> List[Dict[str, str]]:
    """返回用于下拉框的列表：{label: title, value: session_id}，按时间倒序"""
    sessions = load_sessions()
    items = []
    for sid, data in sorted(sessions.items(), key=lambda x: x[1]["timestamp"], reverse=True):
        title = data.get("title", "未命名")
        if not isinstance(title, str):
            title = str(title)
        label = f"{title[:30]} ({time.strftime('%m-%d %H:%M', time.localtime(data['timestamp']))})"
        items.append({"label": label, "value": sid})
    return items