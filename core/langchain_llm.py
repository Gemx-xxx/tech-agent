"""
LangChain / LangGraph LLM 协议适配工厂

解决 DeepSeek Anthropic 兼容协议（ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic）
与 OpenAI 协议（https://api.deepseek.com/v1）在 bind_tools + streaming 场景下的无缝切换：
  - LANGGRAPH_LLM_PROVIDER=anthropic（默认）：使用 langchain-anthropic 的 ChatAnthropic
  - LANGGRAPH_LLM_PROVIDER=openai：使用 langchain-openai 的 ChatOpenAI
  - LANGGRAPH_LLM_PROVIDER=auto：按显式配置与 base_url 形态自动判断
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LangGraphLLMConfig:
    """LangGraph 编排层 LLM 连接配置。"""

    provider: str  # "anthropic" | "openai"
    api_key: str
    model: str
    base_url: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 1024
    timeout: float = 60.0
    streaming: bool = True


def normalize_deepseek_openai_base_url(base_url: Optional[str]) -> Optional[str]:
    """将 DeepSeek Anthropic 兼容地址自动映射为 OpenAI 兼容 /v1 地址。"""
    if not base_url:
        return None
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/anthropic"):
        return cleaned[: -len("/anthropic")] + "/v1"
    return cleaned


def resolve_llm_config(
    api_key: str,
    model: str,
    base_url: Optional[str] = None,
    provider: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: float = 60.0,
    streaming: bool = True,
) -> LangGraphLLMConfig:
    """解析环境变量与调用方参数，得到标准化的 LangGraphLLMConfig。"""
    raw_provider = (provider or os.getenv("LANGGRAPH_LLM_PROVIDER", "auto")).strip().lower()
    if raw_provider not in {"auto", "anthropic", "openai"}:
        logger.warning("忽略未知 LANGGRAPH_LLM_PROVIDER=%r，回退为 auto", raw_provider)
        raw_provider = "auto"

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    openai_base = os.getenv("OPENAI_BASE_URL", "").strip()
    openai_model = os.getenv("OPENAI_MODEL", "").strip()

    if raw_provider == "auto":
        parsed_path = urlparse(base_url).path.rstrip("/").lower() if base_url else ""
        if openai_key and os.getenv("LANGGRAPH_PREFER_OPENAI", "").strip().lower() in {"1", "true", "yes"}:
            resolved_provider = "openai"
        elif parsed_path.endswith("/v1") and "/anthropic" not in parsed_path:
            resolved_provider = "openai"
        else:
            resolved_provider = "anthropic"
    else:
        resolved_provider = raw_provider

    if resolved_provider == "openai":
        eff_key = openai_key or api_key
        eff_base = openai_base or normalize_deepseek_openai_base_url(base_url)
        eff_model = openai_model or model
        return LangGraphLLMConfig(
            provider="openai",
            api_key=eff_key,
            model=eff_model,
            base_url=eff_base,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            streaming=streaming,
        )

    return LangGraphLLMConfig(
        provider="anthropic",
        api_key=api_key,
        model=model,
        base_url=base_url.strip() if base_url else None,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        streaming=streaming,
    )


def build_chat_model(config: LangGraphLLMConfig) -> Any:
    """
    构建支持 bind_tools 与流式输出的 LangChain BaseChatModel。

    当运行环境未安装可选 provider 包时抛出清晰 ImportError，方便调用方降级或提示安装。
    """
    if config.provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs: Dict[str, Any] = {
            "api_key": config.api_key,
            "model": config.model,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "timeout": config.timeout,
            "streaming": config.streaming,
        }
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOpenAI(**kwargs)

    from langchain_anthropic import ChatAnthropic

    kwargs = {
        "anthropic_api_key": config.api_key,
        "model": config.model,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "timeout": config.timeout,
        "streaming": config.streaming,
    }
    if config.base_url:
        kwargs["anthropic_api_url"] = config.base_url
    return ChatAnthropic(**kwargs)


def extract_langchain_text(content: Any) -> str:
    """
    从 LangChain AIMessage.content 中提取纯文本。

    兼容：
      - OpenAI 协议返回的 str
      - Anthropic / DeepSeek 协议返回的 [{"type": "text", "text": "..."}, {"type": "thinking", ...}]
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in (None, "text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            else:
                block_type = getattr(item, "type", None)
                text = getattr(item, "text", None)
                if block_type in (None, "text") and isinstance(text, str):
                    parts.append(text)
        return "\n".join(p for p in parts if p)
    return str(content)
