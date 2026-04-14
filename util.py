import os
from dataclasses import dataclass
from typing import Optional

import dotenv
import openai
from pydantic import BaseModel


dotenv.load_dotenv()
llm_client = openai.Client(
    api_key=os.getenv("API_KEY", "ollama"),
    base_url=os.getenv("API_URL", "http://localhost:11434/v1"),
)


@dataclass
class LLMMessage:
    content: str
    parsed: Optional[BaseModel] = None


def llm_call(prompt: str, resp_format: type[BaseModel] | None = None) -> LLMMessage:
    model = os.getenv("API_MODEL", "qwen3:1.7B")
    assert model is not None, "API_MODEL must be set"
    args = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    if resp_format is not None:
        # DeepSeek's OpenAI-compatible API supports JSON object mode.
        args["response_format"] = {"type": "json_object"}

    resp = llm_client.chat.completions.create(**args)
    content = resp.choices[0].message.content or ""
    parsed = resp_format.model_validate_json(content) if resp_format is not None else None
    return LLMMessage(content=content, parsed=parsed)


def analyze_author(context: str) -> str:
    prompt = (
        "你需要根据小说片段判断诗的吟诗人。"
        "只返回人物名；如果无法确定，返回空字符串。\n\n"
        f"{context}"
    )
    try:
        return llm_call(prompt).content or ""
    except Exception:
        return ""


class BoolResult(BaseModel):
    result: bool


def validate_poem(poem: str) -> bool:
    prompt = (
        "判断下面文本是否是一首中文古体诗或近似诗歌，而不是小说叙事、口语排比或普通散文。"
        "像“怀疑者有之，忌惮者有之，惊恐者有之，愤怒者有之”、"
        "“有的像马驹，有的似虎豹，有的类鹰鸽，有的如蛇蛟”、"
        "“方源点点头，没有再说话，催动定仙游，消失在原地”这类内容应判为 false。"
        '只返回 JSON，例如 {"result": true} 或 {"result": false}，不要解释。\n\n'
        f"{poem}"
    )
    result = llm_call(prompt, BoolResult)
    return result.parsed.result


if __name__ == "__main__":
    print(llm_call("114+2 = 110?", BoolResult).parsed.result)
    print(llm_call("1+2 = 3?", BoolResult).parsed.result)
