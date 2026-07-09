"""
Wires the inventory tools into a LangChain agent using `create_agent`
(the current recommended agent-construction API as of LangChain 1.0,
which supersedes the older AgentExecutor and langgraph.prebuilt.create_react_agent
patterns).

Requires an Anthropic API key (ANTHROPIC_API_KEY) in the environment, or
swap MODEL below for another provider LangChain supports (e.g. "openai:gpt-4o").
"""

import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool
from langchain.agents import create_agent

from agent.tools import (
    get_sales_history,
    get_current_stock,
    forecast_demand,
    check_restock_needed,
    list_items_needing_restock,
    flag_demand_anomalies,
)

MODEL = os.environ.get("AGENT_MODEL", "anthropic:claude-sonnet-4-5")

SYSTEM_PROMPT = """You are an inventory management assistant for a restaurant.

You have access to tools that can look up sales history, check current stock
levels, forecast future demand using a trained model, and recommend restocking.
Use these tools to answer questions accurately rather than guessing. When a
recommendation involves a specific quantity or dollar figure, base it on the
tool output, not your own estimate.

Keep answers concise and actionable, the way a good ops manager would want
a status update: lead with the answer, then the supporting numbers."""


@tool
def sales_history_tool(item: str, days: int = 30) -> dict:
    """Get recent sales history and trend summary for a specific inventory item."""
    return get_sales_history(item, days)


@tool
def current_stock_tool(item: str) -> dict:
    """Get the current stock level and reorder threshold for a specific item."""
    return get_current_stock(item)


@tool
def forecast_demand_tool(item: str, days_ahead: int = 7) -> dict:
    """Forecast demand for a specific item over the next N days using the trained model."""
    return forecast_demand(item, days_ahead)


@tool
def check_restock_tool(item: str) -> dict:
    """Check whether a specific item needs restocking, and how much to order."""
    return check_restock_needed(item)


@tool
def list_restock_needed_tool() -> list:
    """List every item across the whole inventory that currently needs restocking."""
    return list_items_needing_restock()


@tool
def flag_anomalies_tool() -> list:
    """Flag items whose recent demand has spiked or dropped unusually compared to baseline."""
    return flag_demand_anomalies()


TOOLS = [
    sales_history_tool,
    current_stock_tool,
    forecast_demand_tool,
    check_restock_tool,
    list_restock_needed_tool,
    flag_anomalies_tool,
]


def build_agent():
    _check_api_key()
    return create_agent(model=MODEL, tools=TOOLS, system_prompt=SYSTEM_PROMPT)


def _check_api_key():
    """Fail early with a clear message rather than a buried stack trace."""
    provider = MODEL.split(":")[0] if ":" in MODEL else "anthropic"
    key_env_var = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(provider)
    if key_env_var and not os.environ.get(key_env_var):
        raise RuntimeError(
            f"\n\n{key_env_var} is not set.\n"
            f"Copy .env.example to .env and add your key, or export it directly:\n"
            f"  export {key_env_var}=your-key-here\n"
        )


if __name__ == "__main__":
    agent = build_agent()
    print(f"Agent ready (model: {MODEL}). Type a question, or 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
        final_message = result["messages"][-1]
        print(f"\nAgent: {final_message.content}\n")
