import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


THINK_BLOCK_PATTERN = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)


def strip_think_tags(text: str) -> str:
    without_blocks = THINK_BLOCK_PATTERN.sub("", text)
    return re.sub(r"</?think>", "", without_blocks, flags=re.IGNORECASE).strip()


@dataclass(frozen=True)
class OllamaReply:
    content: str
    prompt_eval_tokens: int
    completion_eval_tokens: int
    thinking_chars_discarded: int


class OllamaChatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        num_ctx: int = 16384,
        num_predict: int = 2048,
        timeout: float = 600.0,
    ) -> None:
        parsed = urlsplit(base_url.rstrip("/"))
        path = parsed.path[:-3] if parsed.path.endswith("/v1") else parsed.path
        self.endpoint = urlunsplit((parsed.scheme, parsed.netloc, path.rstrip("/") + "/api/chat", "", ""))
        self.model = model
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.timeout = timeout
        self.usage: List[OllamaReply] = []

    def chat(
        self,
        messages: List[Dict[str, str]],
        output_format: Optional[str] = None,
    ) -> OllamaReply:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "temperature": 0.1,
            },
        }
        if output_format:
            payload["format"] = output_format

        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise RuntimeError(f"Ollama 返回 HTTP {error.code}。") from error
        except URLError as error:
            raise RuntimeError(f"连接本机 Ollama 失败：{error.reason}") from error
        except json.JSONDecodeError as error:
            raise RuntimeError("Ollama 返回了无效 JSON。") from error

        if not isinstance(body, dict):
            raise RuntimeError("Ollama 响应必须是 JSON 对象。")
        if body.get("error"):
            raise RuntimeError(f"Ollama 调用失败：{body['error']}")
        message = body.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("Ollama 响应缺少有效的 message 字段。")

        raw_content = message.get("content", "")
        thinking = message.get("thinking", "")
        if not isinstance(raw_content, str) or not isinstance(thinking, str):
            raise RuntimeError("Ollama 响应中的 content 和 thinking 必须是字符串。")
        content = strip_think_tags(raw_content)
        if not content:
            raise RuntimeError("Ollama 没有返回可用的回答内容。")

        reply = OllamaReply(
            content=content,
            prompt_eval_tokens=int(body.get("prompt_eval_count") or 0),
            completion_eval_tokens=int(body.get("eval_count") or 0),
            thinking_chars_discarded=len(thinking) + len(raw_content) - len(content),
        )
        self.usage.append(reply)
        return reply

    def usage_summary(self) -> Dict[str, int]:
        return {
            "calls": len(self.usage),
            "prompt_eval_tokens": sum(item.prompt_eval_tokens for item in self.usage),
            "completion_eval_tokens": sum(item.completion_eval_tokens for item in self.usage),
            "thinking_chars_discarded": sum(
                item.thinking_chars_discarded for item in self.usage
            ),
        }
