"""LLM response helpers shared by Anthropic-compatible providers."""
from typing import Any, Iterable, List, Union


def extract_text_content(content: Union[str, Iterable[Any], None]) -> str:
    """Return text blocks from Anthropic-style response content or plain strings."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    texts: List[str] = []
    for block in content:
        if isinstance(block, str):
            texts.append(block)
            continue

        block_type = getattr(block, "type", None)
        text = getattr(block, "text", None)
        if isinstance(block, dict):
            block_type = block.get("type", block_type)
            text = block.get("text", text)

        if isinstance(text, str) and (block_type in (None, "text")):
            texts.append(text)

    return "\n".join(t for t in texts if t)
