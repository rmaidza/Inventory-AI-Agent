"""
Streamlit demo interface for the inventory/restock agent.

Run with: streamlit run app.py
Requires ANTHROPIC_API_KEY set in the environment (or a .env file, loaded below).
"""

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agent.agent import build_agent

st.set_page_config(page_title="Inventory Restock Agent", page_icon="\U0001F4E6")
st.title("Restaurant Inventory Assistant")
st.caption(
    "Ask about stock levels, sales trends, demand forecasts, or what needs "
    "restocking. The agent calls a trained Random Forest demand model as one "
    "of its tools rather than guessing."
)

if "agent" not in st.session_state:
    st.session_state.agent = build_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

example_prompts = [
    "What items need restocking right now?",
    "Are there any unusual demand spikes I should know about?",
    "Forecast demand for Coffee Beans over the next 2 weeks",
    "What's the sales trend for Ice Cream been like?",
]
cols = st.columns(len(example_prompts))
clicked_prompt = None
for col, prompt_text in zip(cols, example_prompts):
    if col.button(prompt_text):
        clicked_prompt = prompt_text

user_input = st.chat_input("Ask about inventory, sales, or forecasts...") or clicked_prompt

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Checking tools..."):
            result = st.session_state.agent.invoke(
                {"messages": [{"role": "user", "content": user_input}]}
            )
            response = result["messages"][-1].content
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
