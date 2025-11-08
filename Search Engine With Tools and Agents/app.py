import streamlit as st
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_community.tools import WikipediaQueryRun, ArxivQueryRun, DuckDuckGoSearchRun
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
load_dotenv()

api_wrapper_wiki = WikipediaAPIWrapper(top_k_results=4, doc_content_chars_max=200)
tool_wiki = WikipediaQueryRun(api_wrapper=api_wrapper_wiki, return_direct=True)

api_wrapper_arxiv = ArxivAPIWrapper(top_k_results=4, doc_content_chars_max=200)
tool_arxiv = ArxivQueryRun(api_wrapper=api_wrapper_arxiv, return_direct=True)

search = DuckDuckGoSearchRun(name="Search")

st.title("🔎 Search Engine with Tools and Agents")

st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your Groq API Key", type="password")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi, I'm a chatbot who can search the web, Wikipedia, and Arxiv for you. How can I help?"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).markdown(msg["content"])

if prompt := st.chat_input("Type your question here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").markdown(prompt)

    # Initialize LLM (Groq)
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="meta-llama/llama-4-scout-17b-16e-instruct",
        streaming=False,  # use synchronous calls to avoid callback dependency
    )

    tools = [search, tool_wiki, tool_arxiv]

    # Helper to call a tool robustly and return string output (or None)
    def run_tool(tool, query):
        try:
            if hasattr(tool, "run"):
                out = tool.run(query)
            elif callable(tool):
                out = tool(query)
            else:
                out = None
        except Exception:
            out = None
        # normalize result to string
        if out is None:
            return None
        if isinstance(out, str):
            return out
        try:
            return str(out)
        except Exception:
            return None

    # Run all tools sequentially and aggregate outputs into context
    def gather_context(query, tools_list):
        parts = []
        for t in tools_list:
            try:
                out = run_tool(t, query)
                if out:
                    parts.append(f"--- {getattr(t, 'name', t.__class__.__name__)} result ---\n{out}")
            except Exception:
                continue
        return "\n\n".join(parts).strip()

    # Build context and ask LLM
    context = gather_context(prompt, tools)
    if not context:
        context = "No tool results available."

    system_prompt = (
        "You are an intelligent research assistant. Answer the question strictly based on the provided context. "
        "Be concise and accurate.\n\n"
        f"Context:\n{context}\n\nQuestion: {prompt}\n\nAnswer:"
    )

    # Call LLM with a few fallbacks
    try:
        response = llm.invoke(system_prompt)
    except Exception:
        try:
            response = llm(system_prompt)
        except Exception:
            try:
                gen = llm.generate([system_prompt])
                response = gen.generations[0][0].text
            except Exception as e:
                response = f"LLM call failed: {e}"

    with st.chat_message("assistant"):
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.markdown(response)