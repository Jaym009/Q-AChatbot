import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

# Set up LangChain environment
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT_NAME"] = os.getenv("LANGCHAIN_PROJECT_NAME")

# Fetch your Groq API key
API_KEY = os.getenv("GROQ_API_KEY")

# Streamlit App Title
st.title("💬 Groq + LangChain Q&A Chatbot")

# === Sidebar ===
st.sidebar.title("⚙️ Model Settings")

# Model selection (in sidebar)
model_options = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
]
selected_model = st.sidebar.selectbox("🧠 Choose Groq Model", model_options, index=0)

# Temperature slider (in sidebar)
temperature = st.sidebar.slider("🔥 Choose creativity (temperature)", 0.0, 1.5, 0.7, 0.1)

# Max tokens input (in sidebar)
max_tokens = st.sidebar.number_input(
    "🧩 Max tokens to generate",
    min_value=50,
    max_value=4096,
    value=512,
    step=50
)

# === Main Content ===
st.markdown("### 💭 Ask your question below:")
question = st.text_area(
    "Your question:",
    placeholder="e.g., Explain quantum computing in simple terms..."
)

# Define the prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Please answer as clearly and accurately as possible."),
    ("user", "Question: {question}")
])

# Function to generate response
def generate_response(question, api_key, model_name, temperature, max_tokens):
    llm = ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens
    )
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    return chain.invoke({"question": question})

# When user clicks "Generate Answer"
if st.button("🚀 Generate Answer"):
    if not question.strip():
        st.warning("⚠️ Please enter a question first.")
    else:
        with st.spinner("Thinking... 💭"):
            try:
                answer = generate_response(question, API_KEY, selected_model, temperature, max_tokens)
                st.success("✅ Answer generated successfully!")
                st.markdown(f"### 🧾 Response:\n{answer}")
            except Exception as e:
                st.error(f"❌ Error: {e}")
