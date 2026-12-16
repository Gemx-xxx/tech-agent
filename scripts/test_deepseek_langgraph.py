"""
最小兼容性验证脚本：测试 DeepSeek Anthropic / OpenAI 协议在 LangGraph 下的
  1. ChatAnthropic / ChatOpenAI 的 bind_tools(...) 工具调用
  2. 流式输出（astream）
  3. 最小 StateGraph + ToolNode 闭环

用法：
  # 默认按 .env 的 ANTHROPIC_* 配置验证 ChatAnthropic 协议
  python scripts/test_deepseek_langgraph.py

  # 显式验证 OpenAI 兼容协议（会自动把 /anthropic 转为 /v1，或读取 OPENAI_*）
  python scripts/test_deepseek_langgraph.py --provider openai

  # 同时对比两种协议
  python scripts/test_deepseek_langgraph.py --provider both
"""
from __future__ import annotations

import argparse
import asyncio
import os
import pathlib
import sys
from typing import Annotated, List, TypedDict

from dotenv import load_dotenv

_ROOT = str(pathlib.Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from core.langchain_llm import build_chat_model, extract_langchain_text, resolve_llm_config


@tool
def lookup_concept_demo(concept: str) -> dict:
    """查询数学概念速查卡（最小兼容验证工具）。"""
    return {
        "concept": concept,
        "definition": f"{concept} 的几何意义是曲线在该点处切线的斜率。",
        "pitfall": "可导必连续，但连续不一定可导。",
    }


class DemoState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


async def verify_provider(provider: str) -> bool:
    api_key = os.getenv("ANTHROPIC_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("ANTHROPIC_BASE_URL", "")
    model = os.getenv("ANTHROPIC_MODEL", "deepseek-chat")

    if not api_key or api_key == "your_api_key_here":
        print(f"[{provider}] 未检测到有效 API Key，跳过在线连通性验证。")
        return False

    cfg = resolve_llm_config(
        api_key=api_key,
        model=model,
        base_url=base_url,
        provider=provider,
        temperature=0.1,
        max_tokens=512,
    )
    print(f"\n=== 验证协议: {cfg.provider} | model={cfg.model} | base_url={cfg.base_url} ===")

    llm = build_chat_model(cfg)
    llm_with_tools = llm.bind_tools([lookup_concept_demo])
    tool_node = ToolNode([lookup_concept_demo])

    async def call_model(state: DemoState):
        resp = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [resp]}

    graph_builder = StateGraph(DemoState)
    graph_builder.add_node("agent", call_model)
    graph_builder.add_node("tools", tool_node)
    graph_builder.add_edge(START, "agent")
    graph_builder.add_conditional_edges("agent", tools_condition)
    graph_builder.add_edge("tools", "agent")
    graph = graph_builder.compile()

    inputs = {
        "messages": [
            SystemMessage(content="你是数学答疑助教。请先调用 lookup_concept_demo 查询概念，再用两句话解答。"),
            HumanMessage(content="请查一下导数的几何意义并简短解释。"),
        ]
    }

    try:
        print("1) 验证 bind_tools + ToolNode 闭环...")
        final_state = await graph.ainvoke(inputs)
        msgs = final_state["messages"]
        tool_called = any(getattr(m, "tool_calls", None) for m in msgs)
        answer = extract_langchain_text(msgs[-1].content)
        print(f"   tool_called={tool_called}")
        print(f"   final_answer={answer[:160]}")

        print("2) 验证流式输出 astream...")
        chunks = 0
        async for chunk in llm.astream([HumanMessage(content="用一句话概括什么是导数。")]):
            text = extract_langchain_text(chunk.content)
            if text:
                chunks += 1
        print(f"   stream_chunks={chunks}")
        print(f"[{cfg.provider}] 验证通过！")
        return True
    except Exception as ex:
        print(f"[{cfg.provider}] 验证失败: {type(ex).__name__}: {ex}")
        return False


async def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="DeepSeek + LangGraph 工具调用与流式兼容测试")
    parser.add_argument("--provider", choices=["anthropic", "openai", "both"], default="anthropic")
    args = parser.parse_args()

    providers = ["anthropic", "openai"] if args.provider == "both" else [args.provider]
    results = {}
    for p in providers:
        results[p] = await verify_provider(p)
    print("\n验证汇总:", results)


if __name__ == "__main__":
    asyncio.run(main())
