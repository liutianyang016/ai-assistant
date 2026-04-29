import requests
import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))

ALIYUN_API_KEY = os.getenv("ALIYUN_API_KEY")  # 注意这里我改了变量名


def Asr(File_Path):
    # 阿里云 语音识别（ASR）HTTP 接口（支持文件上传）
    url = "https://dashscope.aliyuncs.com/api/v1/services/audio/asr/transcription"

    headers = {
        "Authorization": f"Bearer {ALIYUN_API_KEY}"
    }

    files = {
        "model": (None, "qwen-asr"),  # 官方推荐模型，稳定可用
        "file": open(File_Path, "rb")  # 音频文件
    }

    try:
        # 发送请求
        response = requests.post(url, headers=headers, files=files)
        result = response.json()

        # 正确提取识别出的文字（阿里云返回格式）
        if result.get("code") == "200" or result.get("status_code") == 200:
            return result["output"]["transcripts"][0]["text"]
        else:
            return f"语音识别失败：{result.get('message', '未知错误')}"

    except Exception as e:
        return f"语音识别出错：{str(e)}"